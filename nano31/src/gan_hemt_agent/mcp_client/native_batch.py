"""Batch the same public simulation/export APIs used by saveSimResult."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import time
import zipfile
import uuid


class NativeBatchCandidateFailure(ValueError):
    pass


def configure_workers(session):
    count = session.config.native_parallel_processes
    if count is None:
        return
    # PPN与预建池同步设置；只处理本次尚未求解的新实例。
    token = uuid.uuid4().hex
    base = session.config.server_model_dir.rsplit("/", 1)[0]
    marker = f"{base}/agent_native/workers_{token}.ready"
    local = session._staging / "data" / f"workers_{token}.ini"
    license_marker = f"{base}/agent_native/workers_{token}.capacity.json"
    license_request = ""
    if session.config.native_parallel_license_checkout:
        license_request = (
            "beforeCapacity=com.platformda.simulate.SimulationManager.getPPNMax(); "
            "extraPacks=0; "
            f"while(com.platformda.simulate.SimulationManager.getPPNMax()<{count} "
            f"&& extraPacks<{(count+3)//4}) {{ "
            "if(!com.platformda.simulate.SimulationManager.checkoutParPEI()) "
            'throw new Exception("Additional native parallel license checkout failed"); '
            "extraPacks++; } "
            'capacityJson="{\\"before_capacity\\":"+beforeCapacity+'
            '",\\"after_capacity\\":"+com.platformda.simulate.SimulationManager.getPPNMax()+'
            '",\\"additional_parallel_packs\\":"+extraPacks+"}"; '
            "com.platformda.utility.common.FileUtil.saveFile(capacityJson,"
            + json.dumps(license_marker) + "); "
        )
    local.write_text(
        "DeviceType Mosfet\nPrepare\ntry { "
        "manager=com.platformda.simulate.pei.PeiManager.getInstance(); "
        'poolField=com.platformda.simulate.pei.PeiManager.class.getDeclaredField("allPeis"); '
        "poolField.setAccessible(true); "
        'if(!poolField.get(manager).isEmpty()) throw new Exception("Worker configuration requires an empty pool"); '
        + license_request
        +
        f'if(com.platformda.simulate.SimulationManager.getPPNMax()<{count}) throw new Exception("Requested PPN exceeds capacity"); '
        f"com.platformda.simulate.pei.PeiManager.MINIMUM={count}; "
        f"com.platformda.simulate.SimulationManager.setPPN({count}); "
        'state=""+com.platformda.simulate.SimulationManager.getPPN()+":"'
        '+com.platformda.simulate.pei.PeiManager.MINIMUM+":"+poolField.get(manager).size(); '
        "com.platformda.utility.common.FileUtil.saveFile(state," + json.dumps(marker) + "); "
        '} catch(Exception err) { com.platformda.utility.common.FileUtil.saveFile("ERROR:"+err.toString()+'
        '"|capacity="+com.platformda.simulate.SimulationManager.getPPNMax(),'
        + json.dumps(marker) + '); }\nEnd\n',
        encoding="utf-8")
    client = session._ensure_client()
    client.upload_file(local, group_name="agent_native")
    client.call("build_filter_by_template", {"filter_template_path": f"{base}/agent_native/{local.name}"})
    from gan_hemt_agent.mcp_client.pmms_client import MeqlabToolError
    deadline = time.monotonic()+10
    while True:
        try:
            state = client.download_file(marker).decode('utf-8').strip()
            break
        except MeqlabToolError as error:
            if error.code != 3 or time.monotonic() >= deadline:
                raise
            # Wait only for this callback. Never rebuild the template or
            # replay a license checkout/simulation to obtain a receipt.
            time.sleep(.1)
    if state.startswith('ERROR:'):
        raise RuntimeError('Native worker preparation failed: '+state[6:])
    if state != f"{count}:{count}:0":
        raise RuntimeError("Native worker configuration was not applied: " + state)
    capacity = None
    if session.config.native_parallel_license_checkout:
        capacity = json.loads(client.download_file(license_marker))
        if capacity["after_capacity"] < count:
            raise RuntimeError("Licensed native capacity remains below the requested workers")
        local.with_suffix('.capacity.json').write_text(json.dumps(capacity, indent=2), encoding='utf-8')
    if session.audit:
        session.audit.log("native.workers_configured", ppn=count, minimum=count, existing_workers=0)
        if capacity is not None:
            session.audit.log("native.parallel_capacity_checked_out", **capacity)


def export_script(model_source: str, sources: list[str], markers: list[str] | None,
                  folder: str, identity: str, *, refresh_markers: list[str] | None = None,
                  invalidate_model: bool = False, parallel_processes: int | None = None) -> str:
    if (not sources or len(set(sources)) != len(sources)
            or (markers is not None and len(sources) != len(markers))):
        raise ValueError("Invalid native export source inventory")
    manifest = json.dumps({"identity": identity, "sources": sources}, separators=(",", ":"))
    metrics_prefix = json.dumps(json.dumps({"identity": identity, "source_count": len(sources)},
                                          separators=(",", ":"))[:-1])
    states = {state: json.dumps(json.dumps({"identity": identity, "state": state}))
              for state in ("solving", "exporting", "completed", "numerical_failure")}
    refresh = ""
    if refresh_markers is not None:
        if not refresh_markers or len(set(refresh_markers)) != len(refresh_markers):
            raise ValueError("Invalid native refresh marker inventory")
        if markers is None or not set(markers).issubset(refresh_markers):
            raise ValueError("Native batch markers missing from refresh inventory")
        # Same operations as _force_native_sources, inside this invocation's
        # existing atomic claim. Reset all markers before any page calculation.
        refresh = "\n".join(
            f'com.platformda.utility.common.FileUtil.saveFile("PENDING", {json.dumps(marker)});'
            for marker in refresh_markers
        )
    if refresh_markers is not None or invalidate_model:
        refresh += "\npages=modelSource.getPages();\nfor(int i=0;i<pages.size();i++) pages.get(i).setSimRequired(true);"
    callback_check = ""
    if markers is not None:
        callback_check = f'''callback=new String(Files.readAllBytes(Paths.get(markers[n])),"UTF-8");
  if(callback.startsWith("INVALID:")) {{
    com.platformda.utility.common.FileUtil.saveFile(names[n]+": "+callback,new File(root,"failure.txt").getAbsolutePath());
    com.platformda.utility.common.FileUtil.saveFile({states['numerical_failure']},stateFile.getAbsolutePath());
    throw new Exception("Native batch candidate rejected: "+names[n]+": "+callback);
  }}
  if(!callback.equals("OK"))
    throw new Exception("Native batch callback incomplete: "+names[n]+": "+callback);'''
    simulation = "manager.simulateWithCancelAndWait(null);"
    if parallel_processes is not None:
        if type(parallel_processes) is not int or parallel_processes < 1:
            raise ValueError("Native parallel process count must be a positive integer")
        # 只并行同一卡的工况，不并发set_param；等待所有计算完成后才允许下一候选。
        simulation = f'''oldPPN=com.platformda.simulate.SimulationManager.getPPN();
oldParallel=com.platformda.simulate.SimulationManager.isParallelEnabled();
oldPEIParallel=com.platformda.simulate.SimulationManager.peiParallelEnabled;
maximum=com.platformda.simulate.SimulationManager.getPPNMax();
if(maximum<{parallel_processes}) throw new Exception("Nano parallel capacity below requested processes");
started=System.currentTimeMillis(); completed=false;
try {{
  com.platformda.simulate.SimulationManager.setParallelEnabled(true);
  com.platformda.simulate.SimulationManager.setPEIParallelEnabled(true);
  com.platformda.simulate.SimulationManager.setPPN({parallel_processes});
  if(com.platformda.simulate.SimulationManager.getPPN()!={parallel_processes})
    throw new Exception("Nano parallel configuration was not applied");
  manager.simulateWithCancelAndWait(null);
  if(com.platformda.simulate.SimulationManager.getPPN()!={parallel_processes})
    throw new Exception("Nano parallel configuration changed during simulation");
  completed=true;
}} finally {{
  finished=System.currentTimeMillis();
  com.platformda.simulate.SimulationManager.setPPN(oldPPN);
  com.platformda.simulate.SimulationManager.setPEIParallelEnabled(oldPEIParallel);
  com.platformda.simulate.SimulationManager.setParallelEnabled(oldParallel);
  receipt="{{\\"identity\\":"+{json.dumps(json.dumps(identity))}+
    ",\\"processes\\":{parallel_processes},\\"capacity\\":"+maximum+
    ",\\"entries\\":"+entries.size()+",\\"started_ms\\":"+started+
    ",\\"finished_ms\\":"+finished+",\\"completed\\":"+completed+"}}";
  com.platformda.utility.common.FileUtil.saveFile(receipt,new File(root,"parallel.json").getAbsolutePath());
}}'''
    return f"""import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.zip.*;
import com.platformda.extraction.filter.AbstractFilterView;
import com.platformda.extraction.simulate.SimEntryManager;
import com.platformda.extraction.workspace.ExportPanel;
void runAgentNativeBatch() {{
agentBatchStarted=System.nanoTime();
names=new String[] {{{','.join(json.dumps(x) for x in sources)}}};
markers=new String[] {{{','.join(json.dumps(x) for x in markers or [])}}};
root=new File({json.dumps(folder)});
if(root.exists()) throw new Exception("Batch export destination already exists");
if(!root.mkdirs()) throw new Exception("Cannot create batch export destination");
modelSource=workspace.getSourceByName({json.dumps(model_source)});
if(modelSource==null) throw new Exception("Batch model source not found");
{refresh}
entries=new ArrayList(); unloaded=new ArrayList();
for(int n=0;n<names.length;n++) {{
  mea=workspace.getMeaSourceByName(names[n]);
  if(mea==null) throw new Exception("Batch measurement source not found: "+names[n]);
  roots=mea.getDistinctPageTypeRoots(); devices=mea.getDevicesByPageTypeRoots(roots);
  for(device:devices) for(type:roots) {{
    AbstractFilterView.getUnloadedPage(workspace,modelSource,type,mea,workspace,device,unloaded);
    AbstractFilterView.getSimEntries(workspace,modelSource,type,mea,workspace,device,entries);
  }}
}}
manager=new SimEntryManager(workspace,workspace,workspace.getPathLocator());
agentComputeStarted=System.nanoTime();
manager.addSimEntries(entries); manager.sort();
stateFile=new File(root.getAbsolutePath()+".status.json");
com.platformda.utility.common.FileUtil.saveFile({states['solving']},stateFile.getAbsolutePath());
{simulation}
agentExportStarted=System.nanoTime();
com.platformda.utility.common.FileUtil.saveFile({states['exporting']},stateFile.getAbsolutePath());
for(int n=0;n<names.length;n++) {{
  {callback_check}
  mea=workspace.getMeaSourceByName(names[n]);
  roots=mea.getDistinctPageTypeRoots(); devices=mea.getDevicesByPageTypeRoots(roots);
  modelSource.setPrimarySource(mea);
  dir=new File(root,Integer.toString(n)); dir.mkdirs();
  ExportPanel.exportPage(workspace,modelSource,devices,roots,null,null,true,dir.getAbsolutePath());
}}
agentBatchFinished=System.nanoTime();
agentMetrics={metrics_prefix}+",\\"entry_count\\":"+entries.size()
  +",\\"prepare_seconds\\":"+((agentComputeStarted-agentBatchStarted)/1.0e9)
  +",\\"compute_wait_seconds\\":"+((agentExportStarted-agentComputeStarted)/1.0e9)
  +",\\"export_seconds\\":"+((agentBatchFinished-agentExportStarted)/1.0e9)+"}}";
com.platformda.utility.common.FileUtil.saveFile(agentMetrics,new File(root,"server_metrics.json").getAbsolutePath());
com.platformda.utility.common.FileUtil.saveFile({json.dumps(manifest)},new File(root,"manifest.json").getAbsolutePath());
archive=new File(root.getAbsolutePath()+".zip");
zip=new ZipOutputStream(new FileOutputStream(archive));
paths=Files.walk(root.toPath());
try {{
  iterator=paths.iterator();
  while(iterator.hasNext()) {{
    path=iterator.next();
    if(!Files.isRegularFile(path)) continue;
    relative=root.toPath().relativize(path).toString().replace('\\\\','/');
    zip.putNextEntry(new ZipEntry(relative)); Files.copy(path,zip); zip.closeEntry();
  }}
}} finally {{ paths.close(); zip.close(); }}
com.platformda.utility.common.FileUtil.saveFile({states['completed']},stateFile.getAbsolutePath());
}}
// Prepare is evaluated more than once by the vendor template filler. Claim
// this invocation before task calculation, including recursive evaluations.
claim=new File({json.dumps(folder + '.lock')});
claim.getParentFile().mkdirs();
if(claim.createNewFile()) runAgentNativeBatch();
"""


def recover_completed_export(session, folder, identity, target):
    # 同步调用超时后，只通过独立文件通道读取同一批次，不重发求解或导出。
    if session.native_call_guard:
        session.native_call_guard()
    seconds = session.native_seconds_remaining() if session.native_seconds_remaining else None
    timeout = min(session.config.download_timeout_s, seconds) if seconds is not None else session.config.download_timeout_s
    transport = os.environ.get('NANO_PMMS_SSH_CONFIG')
    if transport:
        config = json.loads(Path(transport).read_text(encoding='utf-8-sig'))
        host = f"{config['user']}@{config['host']}"
        options = ['-i', config['key'], '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes', '-o', 'IdentityAgent=none']
        result = subprocess.run(['ssh', '-x', '-T', *options, host,
            shlex.join(['cat', folder + '.status.json'])], stdin=subprocess.DEVNULL,
            capture_output=True, timeout=timeout, check=True)
        state = json.loads(result.stdout)
    else:
        state = json.loads(Path(folder + '.status.json').read_text(encoding='utf-8'))
    if state == {'identity': identity, 'state': 'numerical_failure'}:
        # 该终态只在同步求解返回且本批次回调明确INVALID后写入；不重发任何计算。
        if transport:
            result = subprocess.run(['ssh', '-x', '-T', *options, host,
                shlex.join(['cat', folder + '/failure.txt'])], stdin=subprocess.DEVNULL,
                capture_output=True, timeout=timeout, check=True)
            detail = result.stdout.decode('utf-8')
        else:
            detail = Path(folder + '/failure.txt').read_text(encoding='utf-8')
        raise NativeBatchCandidateFailure(detail)
    if state != {'identity': identity, 'state': 'completed'}:
        raise RuntimeError(f'Native batch has no completed export: {state}')
    if session.native_call_guard:
        session.native_call_guard()
    if transport:
        seconds = session.native_seconds_remaining() if session.native_seconds_remaining else None
        timeout = min(timeout, seconds) if seconds is not None else timeout
        subprocess.run(['scp', '-q', *options, f'{host}:{folder}.zip', str(target)],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, check=True)
    else:
        target.write_bytes(Path(folder + '.zip').read_bytes())
    return target.read_bytes()


def unpack_exports(payload: bytes, sources: list[str], identity: str, *, metrics: dict | None = None) -> list[bytes]:
    """Validate invocation/source identity and retain each native PDA export."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or any(
            name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/")
            for name in names
        ):
            raise ValueError("Invalid native batch archive paths")
        manifest = json.loads(archive.read("manifest.json"))
        if manifest != {"identity": identity, "sources": sources}:
            raise ValueError("Stale or mismatched native batch export")
        if "server_metrics.json" in names:
            measured = json.loads(archive.read("server_metrics.json"))
            keys = {"identity", "source_count", "entry_count", "prepare_seconds",
                    "compute_wait_seconds", "export_seconds"}
            if (not isinstance(measured, dict) or set(measured) != keys
                    or measured["identity"] != identity
                    or type(measured["source_count"]) is not int
                    or measured["source_count"] != len(sources)
                    or type(measured["entry_count"]) is not int or measured["entry_count"] < 0
                    or any(type(measured[key]) not in (int, float)
                           or not math.isfinite(measured[key]) or measured[key] < 0
                           for key in ("prepare_seconds", "compute_wait_seconds", "export_seconds"))):
                raise ValueError("Invalid or stale server batch telemetry")
            if metrics is not None:
                metrics.update(measured)
        expected = {str(i) for i in range(len(sources))}
        data = [name for name in names if name.lower().endswith(".dat")]
        if any(name.split("/", 1)[0] not in expected for name in data):
            raise ValueError("Unexpected native batch source")
        results = []
        for index in range(len(sources)):
            selected = [name for name in data if name.startswith(f"{index}/")]
            if not selected:
                raise ValueError(f"Missing native batch result: {sources[index]}")
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w") as output:
                for name in selected:
                    output.writestr(name, archive.read(name))
            results.append(stream.getvalue())
        return results
