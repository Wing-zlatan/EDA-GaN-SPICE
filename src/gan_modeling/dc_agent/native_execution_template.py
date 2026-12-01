"""Execute one supplied native deck with an explicit completion and release receipt."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from .native_capture import _single_script_line


def native_execution_template(remote_run: str | Path, deck_path: str | Path,
                              receipt_path: str | Path) -> str:
    paths = [str(path).replace("\\", "/") for path in
             (remote_run, deck_path, receipt_path)]
    if any(not PurePosixPath(path).is_absolute() or
           any(character in path for character in "|\r\n") for path in paths):
        raise ValueError("PEI 执行路径须为不含管道分隔符或换行的绝对路径")
    root, deck, receipt = map(json.dumps, paths)
    # 空 probe 仅传给本次 PEI 调用；Mediate 页随后复用该次原生文件输出。
    script = f'''Filter
type op
name pulse-native-execution
script
root = {root};
deckPath = {deck};
receiptPath = {receipt};
if (!new java.io.File(root).isDirectory() || !new java.io.File(deckPath).isFile()) {{
    throw new IllegalStateException("Pulse run directory or deck missing");
}}
lock = com.platformda.simulate.SimulationManager.SIMULATION_LOCK.writeLock();
manager = com.platformda.simulate.pei.PeiManager.getInstance();
pei = null;
hdl = -1;
receipt = new java.util.Properties();
log = new java.io.PrintWriter(root + "/execution.log");
lock.lock();
try {{
    job = new com.platformda.simulate.SimulationStarter.SimulationJob();
    pei = manager.getPei(job);
    if (pei == null) {{ throw new IllegalStateException("No native Nano engine"); }}
    log.println("engine=" + pei.getClass().getName());
    command = "nanospice|" + deckPath + "|" + com.platformda.simulate.SimulationManager.NANO_COMPATIBLES[0] + "|-o|" + root + "/output|-vao|" + root + "/va" + pei.buildMaxMsgsArgument();
    log.println("command=" + command);
    log.flush();
    pt = com.platformda.simulate.PT.getInstance();
    hdl = pei.pei_newSim(command, pt.genlt(), pt.genvt(), "");
    log.println("handle=" + hdl);
    log.flush();
    status = pei.pei_get_status(hdl);
    log.println("status=" + status);
    log.flush();
    if (status != com.platformda.simulate.pei.Pei.STATUS_FINISH) {{
        throw new IllegalStateException("Native Nano did not finish: " + status);
    }}
    receipt.setProperty("engine", "MeQLab PEI");
    receipt.setProperty("engine_class", pei.getClass().getName());
    receipt.setProperty("pei_status", Integer.toString(status));
}} catch (Throwable error) {{
    error.printStackTrace(log);
    throw error;
}} finally {{
    try {{
        if (pei != null) {{
            try {{ if (hdl >= 0) {{ pei.pei_clear(hdl); }} }}
            finally {{ manager.freePei(pei); }}
        }}
    }} finally {{
        try {{ log.close(); }}
        finally {{ lock.unlock(); }}
    }}
}}
receipt.setProperty("completed", "true");
receipt.setProperty("resources_released", "true");
output = new java.io.FileOutputStream(receiptPath);
try {{ receipt.storeToXML(output, "MeQLab native Pulse execution", "UTF-8"); }}
finally {{ output.close(); }}
end
End
'''
    return _single_script_line(script)
