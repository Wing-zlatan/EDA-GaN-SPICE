from __future__ import annotations

import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree


def _single_script_line(template: str) -> str:
    # 官方 ScriptField 逐行解释 BeanShell，复合语句必须完整放在同一行。
    header, rest = template.split("script\n", 1)
    script, footer = rest.rsplit("\nend\n", 1)
    return header + "script\n" + " ".join(script.splitlines()) + "\nend\n" + footer


def capture_template(path: str, key: str, arm: bool) -> str:
    prefix = ("Filter\ntype op\nname dc-native-capture\nscript\n"
              f"capturePath = {json.dumps(path)};\ncaptureKey = {json.dumps(key)};\n"
              f"stopPath = {json.dumps(path + '.stop')};\n"
              'optimizerLogger = java.util.logging.Logger.getLogger("com.platformda.optimize.Optimizer");\n'
              "statusDisplayer = org.openide.awt.StatusDisplayer.getDefault();\n"
              "registry = java.lang.System.getProperties();\n")
    if not arm:
        return _single_script_line(prefix + '''record = registry.remove(captureKey);
if (record != null) {
    record[3].cancel();
    statusDisplayer.removeChangeListener(record[1]);
    if (optimizerLogger.getFilter() == record[2]) { optimizerLogger.setFilter(null); }
    task = record[4].get();
    if (task != null && record[0].containsKey("completion")) {
        parameters = task.getParamFlag();
        for (i=0; i<parameters.size(); i++) {
            record[0].setProperty("returned."+i, Double.toString(parameters.get(i).param.getValue()));
        }
        record[0].setProperty("writeback_observed", "true");
    }
    output = new java.io.FileOutputStream(capturePath);
    try { record[0].storeToXML(output, "MeQLab native optimization readback", "UTF-8"); }
    finally { output.close(); }
}
end
End
''')
    # 在官方优化器启动日志同步发出时读取其真实 OptTask，不更改参数、目标或算法。
    return _single_script_line(prefix + '''if (optimizerLogger.getFilter() != null || registry.containsKey(captureKey)) {
    throw new IllegalStateException("Native capture already installed");
}
handler = filterData.getWorkspace().getOptHandler();
taskField = handler.getClass().getDeclaredField("optTask");
taskField.setAccessible(true);
entriesField = handler.getClass().getDeclaredField("entries");
entriesField.setAccessible(true);
capture = new java.util.Properties();
capture.setProperty("armed", "true");
capture.setProperty("handler_class", handler.getClass().getName());
taskReference = new java.util.concurrent.atomic.AtomicReference();
optimizerReference = new java.util.concurrent.atomic.AtomicReference();
stopFile = new java.io.File(stopPath);
if (stopFile.exists()) { throw new IllegalStateException("Stage stop signal already exists"); }
stopTimer = new java.util.Timer("dc-stage-soft-stop", true);
stopTimer.schedule(new java.util.TimerTask() {
    public void run() {
        optimizer = optimizerReference.get();
        if (stopFile.exists() && optimizer != null) {
            synchronized (capture) {
                optimizer.halt();
                capture.setProperty("soft_stop_requested_ms", Long.toString(System.currentTimeMillis()));
                output = new java.io.FileOutputStream(capturePath);
                try { capture.storeToXML(output, "MeQLab native optimization readback", "UTF-8"); }
                finally { output.close(); }
            }
            cancel();
        }
    }
}, 500, 500);
nativeFilter = new java.util.logging.Filter() {
    public boolean isLoggable(java.util.logging.LogRecord logRecord) {
        if (logRecord.getMessage().startsWith("Start to optimize")) {
            try {
                task = taskField.get(handler);
                taskReference.set(task);
                callback = task.getCallback();
                handleField = callback.getClass().getDeclaredField("val$optHandle");
                handleField.setAccessible(true);
                handle = handleField.get(callback);
                internalField = org.netbeans.api.progress.ProgressHandle.class.getDeclaredField("internal");
                internalField.setAccessible(true);
                internal = internalField.get(handle);
                cancelField = org.netbeans.modules.progress.spi.InternalHandle.class.getDeclaredField("cancelable");
                cancelField.setAccessible(true);
                cancelable = cancelField.get(internal);
                optimizerField = cancelable.getClass().getDeclaredField("val$optimizer");
                optimizerField.setAccessible(true);
                optimizerReference.set(optimizerField.get(cancelable));
                capture.setProperty("soft_stop_available", "true");
                capture.setProperty("started_ms", Long.toString(System.currentTimeMillis()));
                capture.setProperty("task_name", task.getCurrentTaskName());
                parameters = task.getParamFlag();
                capture.setProperty("parameter_count", Integer.toString(parameters.size()));
                capture.setProperty("bounds_matrix", java.util.Arrays.deepToString(task.getParamBdy()));
                for (i=0; i<parameters.size(); i++) {
                    parameter = parameters.get(i);
                    capture.setProperty("parameter."+i+".name", parameter.param.getName());
                    capture.setProperty("parameter."+i+".description", parameter.getDescription());
                }
                entries = entriesField.get(handler);
                capture.setProperty("entry_count", Integer.toString(entries.size()));
                xml = new org.jdom2.output.XMLOutputter();
                for (i=0; i<entries.size(); i++) {
                    entry = entries.get(i);
                    capture.setProperty("entry."+i+".title", entry.view.getTitle());
                    capture.setProperty("entry."+i+".enabled", Boolean.toString(entry.isEnabled()));
                    capture.setProperty("entry."+i+".weight", Double.toString(entry.getWeight()));
                    capture.setProperty("entry."+i+".properties", xml.outputString(entry.view.getPropertiesAsElement(entry.view.getFilterData())));
                }
            } catch (Exception error) {
                capture.setProperty("capture_error", error.toString());
            } finally {
                synchronized (capture) {
                output = new java.io.FileOutputStream(capturePath);
                try { capture.storeToXML(output, "MeQLab native optimization readback", "UTF-8"); }
                finally { output.close(); }
                }
                optimizerLogger.setFilter(null);
            }
        }
        return true;
    }
};
nativeListener = new javax.swing.event.ChangeListener() {
    public void stateChanged(javax.swing.event.ChangeEvent event) {
        text = statusDisplayer.getStatusText();
        if (text != null && text.startsWith("Done optimization, after iteration ")) {
            synchronized (capture) {
            capture.setProperty("completion", text);
            capture.setProperty("completed_ms", Long.toString(System.currentTimeMillis()));
            output = new java.io.FileOutputStream(capturePath);
            try { capture.storeToXML(output, "MeQLab native optimization readback", "UTF-8"); }
            finally { output.close(); }
            }
        }
    }
};
registry.put(captureKey, new Object[] {capture, nativeListener, nativeFilter, stopTimer, taskReference});
optimizerLogger.setFilter(nativeFilter);
statusDisplayer.addChangeListener(nativeListener);
output = new java.io.FileOutputStream(capturePath);
try { capture.storeToXML(output, "MeQLab native optimization readback", "UTF-8"); }
finally { output.close(); }
end
End
''')


def parameter_bounds(matrix: list[list[float]], count: int) -> list[list[float]]:
    # 原生矩阵按属性分行、参数分列；真实七参数回执为五行，不能按参数下标取行。
    if len(matrix) < 2 or any(len(row) != count for row in matrix):
        raise ValueError("原生边界矩阵与自由参数数量不一致")
    bounds = [[matrix[0][i], matrix[1][i]] for i in range(count)]
    if any(not math.isfinite(low) or not math.isfinite(high) or low >= high for low, high in bounds):
        raise ValueError("原生参数边界必须有限且递增")
    return bounds


def read_native_capture(path: Path) -> dict:
    root = ElementTree.parse(path).getroot()
    values = {item.attrib["key"]: item.text or "" for item in root.findall("entry")}
    if values.get("armed") != "true" or "capture_error" in values:
        raise ValueError("原生执行记录失败: " + values.get("capture_error", "未安装观察器"))
    if "started_ms" not in values:
        return {"execution_observed": False, "completion_observed": False,
                "parameters": [], "views": [], "source": str(path)}
    count = int(values["parameter_count"])
    matrix = json.loads(values["bounds_matrix"])
    bounds = parameter_bounds(matrix, count)
    # SPICE参数名不区分大小写；保留原名，按任务合同的大写名称核对边界和回写。
    parameters = [{"name": values[f"parameter.{i}.name"].upper(),
                   "native_name": values[f"parameter.{i}.name"],
                   "description": values[f"parameter.{i}.description"],
                   "native_bounds": bounds[i]}
                  for i in range(count)]
    views = [{"title": values[f"entry.{i}.title"],
              "enabled": values[f"entry.{i}.enabled"] == "true",
              "weight": float(values[f"entry.{i}.weight"]),
              "properties": values[f"entry.{i}.properties"]}
             for i in range(int(values["entry_count"]))]
    completion = re.fullmatch(r"Done optimization, after iteration (\d+), best error=([-+\d.eE]+), "
                              r"exit flag=(-?\d+)", values.get("completion", ""))
    returned = completion is not None and math.isfinite(float(completion[2]))
    return {"execution_observed": True, "completion_observed": returned,
            "parameters": parameters, "bounds_matrix": matrix, "views": views, "source": str(path),
            "started_ms": int(values["started_ms"]), "task_name": values["task_name"],
            "soft_stop_available": values.get("soft_stop_available") == "true",
            "soft_stop_requested_ms": values.get("soft_stop_requested_ms"),
            "writeback_observed": values.get("writeback_observed") == "true",
            "returned_parameters": {parameters[i]["name"]: float(values[f"returned.{i}"])
                                    for i in range(count) if f"returned.{i}" in values},
            "completion": ({"iterations": int(completion[1]), "native_error": float(completion[2]),
                            "exit_flag": int(completion[3]), "text": values["completion"]}
                           if returned else None)}
