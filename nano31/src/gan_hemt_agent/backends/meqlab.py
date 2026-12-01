"""Official MeQLab backend driven through the PMMS MCP server.

Chain (validated 2026-10-03, see analysis/meqlab_mcp/mcp_link_validated_2026-10-03.md):

    agent -> PMMS stdio MCP -> meqlab-wsl.exe relay -> MeQLab gRPC (WSL2) -> NanoSpice

DC/C-V/Pulse/RF implementation:
- data: canonical CSV/Touchstone converted to temperature/protocol-aware `.pms` sources
- C-V/Pulse: official Nano custom GPath/RPath pages; RF: native Spar pages
- model: ModelCard exported to HSPICE `.lib`, `load_model` + `add_model_source`
- simulate: `set_param` the candidate values, `save_sim_result` per data source,
  `download_file` the simulated data and parse it back into aligned records
- fit: local SciPy optimizer through the MCP loop (`run_fit` override); the
  native `start_optimize` is deliberately not used (license availability
  unverified, process opaque)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import shutil
import time
import uuid
import zipfile
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gan_hemt_agent.backends.base import ModelingBackend
from gan_hemt_agent.backends.baseline_checks import BaselineChecks
from gan_hemt_agent.config import MeqlabConfig
from gan_hemt_agent.controller_profiles import validate_synthetic_controllers
from gan_hemt_agent.datasets import load_bundle_manifest
from gan_hemt_agent.mcp_client.analysis_data import (
    AnalysisSweep,
    analysis_records,
    analysis_sweeps,
    render_analysis_pms,
)
from gan_hemt_agent.mcp_client.card_lib import dump_lib, parse_lib
from gan_hemt_agent.mcp_client.native_ac import capacitance_reader, render_capacitance_netlist
from gan_hemt_agent.mcp_client.pulse_waveform import (
    pulse_current_divisor,
    pulse_sweeps,
    pulse_windows,
    render_pulse_pms,
    render_transient,
    WaveformSweep,
    waveform_reader,
)
from gan_hemt_agent.mcp_client.pmms_client import (
    MeqlabToolError,
    PmmsClient,
    PmmsConfig,
    PmmsProtocolError,
)
from gan_hemt_agent.mcp_client.pms_data import (
    PmsSweep,
    dc_records_to_sweeps,
    parse_numeric_blocks,
    render_pms,
    sweep_records,
)
from gan_hemt_agent.mcp_client.project_state import (
    ProjectState,
    ViewFields,
    asset_path,
    digest,
    latest_state,
    read_state,
    write_json,
)
from gan_hemt_agent.model_baseline import MODEL_VERSION, validate_card_version, validate_source
from gan_hemt_agent.models import (
    DatasetKind,
    FitRequest,
    FitResult,
    ModelCard,
    SimulationRequest,
    SimulationResult,
)


class NativeCandidateFailure(ValueError):
    """A completed native callback explicitly rejected incomplete model output."""

_MODEL_SUITE_ID_RE = re.compile(r"ID:\s*(\d+)")
_MODEL_SOURCE_NAME_RE = re.compile(r"名称：(\S+?)，")
_SAVED_PATH_RE = re.compile(r"路径：(\S+)")


def _sim_blocks(payload: bytes, target: str) -> list[list[list[float]]]:
    """Parse a save_sim_result download: plain text or a zip of page files."""

    if payload[:2] == b"PK":
        import io
        import zipfile

        blocks: list[list[list[float]]] = []
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for member in archive.namelist():
                if member.endswith("/"):
                    continue
                blocks.extend(parse_numeric_blocks(archive.read(member)))
        if not blocks:
            raise MeqlabToolError(
                None, f"simulated download for {target} contained no numeric pages", ""
            )
        return blocks
    return parse_numeric_blocks(payload)


class MeQLabMCPBackend(ModelingBackend):
    name = "meqlab_mcp"
    is_official_mcp = True
    supports_baseline_reuse = True
    _supported = frozenset(
        {
            DatasetKind.DC_TRANSFER,
            DatasetKind.DC_OUTPUT,
            DatasetKind.CV,
            DatasetKind.SPARAM,
            DatasetKind.PULSE,
        }
    )

    def __init__(
        self,
        config: MeqlabConfig,
        *,
        audit: Any | None = None,
        seed: int = 20260921,
    ):
        self.config = config
        self.audit = audit
        self.seed = seed
        self.native_call_guard = None
        self.native_seconds_remaining = None
        self._client: PmmsClient | None = None
        self._run_dir: Path | None = None
        self._response_root: Path | None = None
        self._response_cache = None
        self._staging: Path | None = None
        self._project: str | None = None
        self._project_dir: str = ""
        self._suite_id: int | None = None
        self._model_source: str | None = None
        # save_model exports the current model state back to
        # `<projectdir>/user/<uploaded model file name>` (path argument is
        # ignored); remembered from load_card.
        self._uploaded_lib_name: str = ""
        # MCP resolves the inner .MODEL node, not the four-port wrapper.
        self._node_name = "core"
        self._server_va_path = ""
        self._pushed_values: dict[str, float] = {}
        self._layouts: dict[str, list[PmsSweep]] = {}
        self._analysis_sweeps: dict[str, list[AnalysisSweep]] = {}
        self._sim_cache: dict[str, list[dict[str, float]]] = {}
        self._baseline_checks = BaselineChecks()
        self._results_group_ready = False
        self._view_fields: list[ViewFields] = []
        self._checkpoint_view_reference: dict[str, Any] | None = None
        self._native_view_bindings: set[tuple[str, str]] = set()
        self._global_tree_detached = False
        self._active_profile = "static"
        self._geometry = (config.w_um, config.l_um)
        self._source_geometry: dict[str, dict] = {}
        self._native_installed_sources: set[str] = set()
        self._native_assets: dict[str, Path] = {}
        self._profile_models: dict[str, dict[str, Any]] = {}
        self._last_card: ModelCard | None = None
        self.last_project_save: dict[str, Any] = {}
        self._asset_namespace = uuid.uuid4().hex[:12] if config.isolate_uploads else ""
        self.pulse_timeout_recovery = None
        self._pulse_timeout_count = 0
        self._rejected_pulse_inputs: set[str] = set()
        self._source_operation = None
        self._dataset_dir: Path | None = None
        self._run_storage = None
        self._completed_source_exports = []
        if config.compact_native_runtime is not None:
            from gan_hemt_agent.run_storage import RunStorage
            self._run_storage = RunStorage(config.compact_native_runtime)

    # -- capability --------------------------------------------------------

    def supported_kinds(self) -> set[DatasetKind]:
        return set(self._supported)

    # -- session lifecycle -------------------------------------------------

    def _pmms_config(self) -> PmmsConfig:
        cfg = self.config
        return PmmsConfig(
            pmms_path=cfg.pmms_path,
            entry_script=cfg.pmms_entry_script,
            meqlab_path=cfg.meqlab_launcher,
            feature=cfg.feature,
            port_start=cfg.port_start,
            port_end=cfg.port_end,
            prjdir=cfg.prjdir,
            initialize_timeout_s=cfg.initialize_timeout_s,
            call_timeout_s=cfg.call_timeout_s,
            download_timeout_s=cfg.download_timeout_s,
            unavailable_window_s=cfg.unavailable_window_s,
            unavailable_poll_s=cfg.unavailable_poll_s,
            busy_max_retries=cfg.busy_max_retries,
            download_busy_max_retries=cfg.download_busy_max_retries,
            job_poll_interval_s=cfg.job_poll_interval_s,
            job_timeout_s=cfg.job_timeout_s,
            broker_port=cfg.broker_port,
            keepwarm_after_run=cfg.keepwarm_after_run,
        )

    def _ensure_client(self) -> PmmsClient:
        if self._client is None:
            self._client = PmmsClient(
                self._pmms_config(),
                audit=self.audit,
                stderr_path=(self._run_dir or Path.cwd()) / "pmms_stderr.log",
            )
            self._client.start()
        self._client.audit = self.audit
        # 取当前预算回调，避免连接在预算上下文之前建立时丢失截止保护。
        self._client.call_guard = lambda: self.native_call_guard() if self.native_call_guard else None
        self._client.seconds_remaining = lambda: self.native_seconds_remaining() if self.native_seconds_remaining else None
        return self._client

    def health_check(self) -> dict[str, Any]:
        try:
            client = self._ensure_client()
            info = client.session_info()
            source = self.config.model_source
            if self.config.model_implementation == "verilog_a":
                validate_source(source)
            source_ok = True
            health: dict[str, Any] = {
                "ok": source_ok,
                "backend": self.name,
                "model_version": MODEL_VERSION,
                "model_source": (str(source) if self.config.model_implementation == "verilog_a"
                                 else "Nano builtin asm_gan; requested VERSION=101.0"),
                "model_source_ok": source_ok,
                "model_implementation": self.config.model_implementation,
                "model_execution_verified": False,
                "server": info["server"],
                "tools": info["tools"],
            }
            if info.get("broker_port"):
                health["broker_port"] = info["broker_port"]
            return health
        except Exception as exc:
            return {"ok": False, "backend": self.name, "reason": str(exc)[-800:]}

    def project_probe(self) -> dict[str, Any]:
        """Smoke test used by `meqlab-doctor`: first real gRPC roundtrip."""

        client = self._ensure_client()
        text = client.call("exist_project", {"project_name": "gan_agent_doctor_probe"})
        return {"probe": "exist_project", "response": text.strip()}

    def create_session(self, device_id: str, run_dir: Path) -> str:
        if self.config.external_ieps and 'dp' not in self.config.feature.split('|'):
            raise ValueError('External IEPS requires dp to defer engine startup')
        self._run_dir = run_dir
        # Explicit checkpoint continuation keeps the original recovery ceiling
        # and previously rejected inputs; it must not reset the retry budget.
        for path in sorted((run_dir / "pulse-timeouts").glob("*.json")):
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("old_session_released") and saved.get("replacement_ready"):
                self._pulse_timeout_count = max(self._pulse_timeout_count, saved["recovery"])
                if saved.get("input_key"):
                    self._rejected_pulse_inputs.add(saved["input_key"])
        if self._response_root is None:
            self._response_root = run_dir / 'spice-responses'
        self._staging = run_dir / "meqlab_staging"
        (self._staging / "data").mkdir(parents=True, exist_ok=True)
        (self._staging / "model").mkdir(parents=True, exist_ok=True)
        if self._client is None or not self._client.session_info()["tools"]:
            self._ensure_client()
        client = self._client
        assert client is not None
        client.device_id = device_id
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        project = f"asmhemt_{device_id}_{stamp}"
        if self._asset_namespace:
            project += "_" + self._asset_namespace
        exists = client.call("exist_project", {"project_name": project})
        if "否" in exists:
            opened = client.call(
                "generate_project",
                {
                    "project_name": project,
                    "device_type": self.config.device_type,
                    "device_polarity": self.config.device_polarity,
                },
            )
        else:
            opened = client.call("open_project", {"project_name": project})
        self._project = project
        match = re.search(r"路径：(\S+)", opened)
        self._project_dir = match.group(1).replace("\\", "/").rstrip("/") if match else ""
        self._pushed_values = {}
        self._sim_cache = {}
        self._baseline_checks.clear()
        self._layouts = {}
        self._analysis_sweeps = {}
        self._source_geometry = {}
        self._native_installed_sources = set()
        self._native_assets = {}
        self._profile_models = {}
        self._last_card = None
        self._active_profile = "static"
        self._results_group_ready = False
        self._model_source = None
        self._suite_id = None
        self._view_fields = []
        self._checkpoint_view_reference = None
        self._native_view_bindings.clear()
        self._global_tree_detached = False
        self.last_project_save = {}
        if self.config.external_ieps:
            self._configure_external_engine()
        if self.config.native_parallel_processes is not None:
            from gan_hemt_agent.mcp_client.native_batch import configure_workers
            configure_workers(self)
        return project

    def _configure_external_engine(self) -> None:
        """Bind this GUI to its device worker's independent Nano service."""
        assert self._staging is not None
        base = self.config.server_model_dir.rsplit('/', 1)[0]
        token = uuid.uuid4().hex
        marker = f'{base}/agent_native/engine_launch_{token}.ready'
        local = self._staging/'data'/f'engine_launch_{token}.ini'
        local.write_text(
            'DeviceType Mosfet\nPrepare\n'
            'com.platformda.simulate.pei.PeiManager.external(); '
            # The bundled external-mode API has no port setter. Adapt only
            # this transport field, before any worker connects; licensing and
            # model controls remain under their normal vendor APIs.
            'engineManager=com.platformda.simulate.pei.PeiManager.getInstance(); '
            'portField=com.platformda.simulate.pei.PeiManager.class.getDeclaredField("port"); '
            'portField.setAccessible(true); '
            + f'if(portField.getInt(engineManager)!={self.config.external_ieps_port}) {{ '
            'poolField=com.platformda.simulate.pei.PeiManager.class.getDeclaredField("allPeis"); '
            'poolField.setAccessible(true); '
            'if(!poolField.get(engineManager).isEmpty()) throw new RuntimeException("Cannot rebind an active Nano pool"); '
            + f'portField.setInt(engineManager,{self.config.external_ieps_port}); }} '
            + f'if(portField.getInt(engineManager)!={self.config.external_ieps_port}) throw new RuntimeException("IEPS port mismatch"); '
            'ownedProject=com.platformda.system.EditingProjectService.getInstance().getEditingProject(); '
            'simSwitch=ownedProject.getLookup().lookup(com.platformda.extraction.SimulationSwitch.class); '
            'if(simSwitch==null) throw new RuntimeException("Owned project has no simulation switch"); '
            'if(simSwitch.isAutoSimulation()) simSwitch.setAutoSimulation(false); '
            'if(simSwitch.isAutoSimulation()) throw new RuntimeException("GUI automatic simulation is still enabled"); '
            'com.platformda.utility.common.FileUtil.saveFile("OK",'
            + json.dumps(marker) + ');\nEnd\n', encoding='utf-8')
        client = self._ensure_client()
        client.upload_file(local, group_name='agent_native')
        client.call('build_filter_by_template', {'filter_template_path': f'{base}/agent_native/{local.name}'})
        deadline = time.monotonic()+10
        while client.download_file(marker) != b'OK':
            if time.monotonic() >= deadline:
                raise RuntimeError('MeQLab did not acknowledge the external IEPS mode')
            time.sleep(.1)

    def _dump_serialized_views(self, server_path: str) -> None:
        """Prepare views serially, then use the vendor's XLSX exporter."""
        assert self._staging is not None
        base = self.config.server_model_dir.rsplit('/',1)[0]
        token = uuid.uuid4().hex
        marker = f'{base}/agent_native/view_export_{token}.ready'
        inner = self._staging/'data'/f'view_export_{token}.bsh'
        inner.write_text(
            'groups=workspace.getLoadedViewGroups(); '
            'if(groups==null || groups.isEmpty()) throw new RuntimeException("No owned QA view groups"); '
            'preparer=new com.platformda.extraction.ViewPreparer(workspace,workspace,workspace,workspace.getDao()); '
            'preparer.setSimulationEnabled(true); '
            'cancellation=new com.platformda.utility.common.Cancellation(); '
            'for(group:groups) { ownedViews=group.getViews(false); if(ownedViews!=null) '
            'for(ownedView:ownedViews) preparer.prepare(java.util.Collections.singletonList(ownedView),cancellation); } '
            'preparer.setSimulationEnabled(false); '
            'reportFile=new java.io.File('+json.dumps(server_path)+'); '
            'reportParent=reportFile.getParentFile(); '
            'if(reportParent!=null && !reportParent.isDirectory() && !reportParent.mkdirs()) '
            'throw new RuntimeException("Cannot create report output directory: "+reportParent); '
            'options=new com.platformda.extraction.ExtractionReportOptions(); '
            + 'options.resultPath='+json.dumps(server_path)+'; '
            'options.dumpData=true; '
            'options.reportFormat=com.platformda.report.ReportUtil.FORMAT.XLSX; '
            'toc=new com.platformda.report.TOCEntry("Root",null,-1); '
            'com.platformda.extraction.ReportPanel.dumpToReportSync(workspace,preparer,null,null,groups,options,null,toc,true); '
            'com.platformda.utility.common.FileUtil.saveFile("OK",'+json.dumps(marker)+');',encoding='utf-8')
        wrapper = inner.with_suffix('.ini')
        claim = marker+'.claim'
        wrapper.write_text('DeviceType Mosfet\nPrepare\n'
            'if(new java.io.File('+json.dumps(claim)+').createNewFile()) { '
            'try { source('+json.dumps(base+'/agent_native/'+inner.name)+'); } '
            'catch(Exception err) { com.platformda.utility.common.FileUtil.saveFile("ERROR:"+err.toString(),'
            +json.dumps(marker)+'); }}\nEnd\n',encoding='utf-8')
        client=self._ensure_client()
        client.upload_file(inner,group_name='agent_native')
        client.upload_file(wrapper,group_name='agent_native')
        client.call('build_filter_by_template',{'filter_template_path':base+'/agent_native/'+wrapper.name})
        deadline=time.monotonic()+self.config.call_timeout_s
        while True:
            receipt=client.download_file(marker).decode('utf-8',errors='replace')
            if receipt=='OK':
                return
            if receipt.startswith('ERROR:'):
                raise RuntimeError('Serialized view export failed: '+receipt[6:])
            if time.monotonic()>=deadline:
                raise TimeoutError('Serialized view export did not finish')
            time.sleep(.25)

    # -- data --------------------------------------------------------------

    def catalog_datasets(
        self, device_id: str, device_dir: Path | None = None
    ) -> list[dict[str, Any]]:
        if device_dir is not None:
            self._dataset_dir = Path(device_dir)
            self._prepare_datasets(Path(device_dir))
        return [{"kind": kind.value, "device_id": device_id} for kind in sorted(self._supported)]

    def _geometry_um(self, manifest) -> tuple[float, float]:
        geometry = getattr(manifest, "geometry", None) or {}

        def coerce(name: str, default: float) -> float:
            value = geometry.get(name)
            if value is None:
                return default
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid geometry {name}={value}; expected positive micrometers")
            return value  # The explicitly named *_um fields already contain micrometers.

        return coerce("w_um", self.config.w_um), coerce("l_um", self.config.l_um)

    def _prepare_datasets(self, device_dir: Path) -> None:
        manifest = load_bundle_manifest(device_dir)
        from gan_hemt_agent.response_handoff import ResponseCache
        self._response_cache = ResponseCache(self, [item.model_dump(mode='json') for item in manifest.datasets])
        if self._layouts or self._analysis_sweeps:
            return
        validate_synthetic_controllers(manifest)
        w_um, l_um = self._geometry_um(manifest)
        self._geometry = (w_um, l_um)
        from gan_hemt_agent.conditions import resolve_geometry
        for spec in manifest.datasets:
            geo = resolve_geometry(spec.geometry or manifest.geometry, {"w_um": w_um, "l_um": l_um})
            if (spec.kind in self._supported and geo["nf"] != 1
                    and self.config.nf_width_convention != "per_finger"):
                raise ValueError("NF>1 requires explicit nf_width_convention='per_finger'; native parity is not yet verified")
        client = self._ensure_client()
        assert self._staging is not None
        for spec in manifest.datasets:
            if spec.kind not in self._supported:
                continue
            declared = (spec.geometry or manifest.geometry) | ({'geometry_id': spec.geometry_id} if spec.geometry_id else {})
            geo = resolve_geometry(declared, {"w_um": w_um, "l_um": l_um})
            w_um, l_um = geo["w_um"], geo["l_um"]
            if spec.kind in {DatasetKind.CV, DatasetKind.SPARAM, DatasetKind.PULSE}:
                # analysis_data reads spec.path directly, so resolve it first.
                absolute = spec.model_copy(update={"path": (device_dir / spec.path).resolve()})
                sweeps = (
                    pulse_sweeps(absolute)
                    if spec.kind == DatasetKind.PULSE
                    else analysis_sweeps(absolute)
                )
                if spec.kind == DatasetKind.PULSE:
                    sweeps = [
                        replace(
                            window,
                            data_source_name=f"{sweep.name}_w{index}",
                            page_names=[f"Pulse_{sweep.name}_w{index}"],
                        )
                        for sweep in sweeps
                        for index, window in enumerate(pulse_windows(sweep))
                    ]
                if spec.kind == DatasetKind.CV:
                    sweeps = [
                        replace(
                            sweep,
                            capacitance_via_rf=False,
                            conditions={
                                key: value
                                for key, value in sweep.conditions.items()
                                if key != "vgs"
                            },
                            page_names=[f"{cap}_{sweep.name}" for cap in ("Cgs", "Cgd", "Cds")],
                        )
                        for sweep in sweeps
                    ]
                for sweep in sweeps:
                    if self._asset_namespace:
                        sweep = replace(sweep, data_source_name=f"{sweep.name}_{self._asset_namespace}")
                    if spec.geometry or geo["nf"] != 1:
                        for row in sweep.points:
                            row.update(geo)
                    self._source_geometry[sweep.data_source_name] = geo
                    local = self._staging / "data" / f"{sweep.data_source_name}.pms"
                    local.write_text(
                        (
                            render_pulse_pms
                            if spec.kind == DatasetKind.PULSE
                            else render_analysis_pms
                        )(sweep, w_um=w_um, l_um=l_um, nf=geo["nf"], field_plate_geometry=geo),
                        encoding="utf-8",
                    )
                    client.upload_file(local, group_name="data")
                    client.call(
                        "load_data",
                        {
                            "data_type": 0,
                            "path": f"data/{local.name}",
                            "data_source_name": sweep.data_source_name,
                        },
                    )
                    self._analysis_sweeps[sweep.data_source_name] = [sweep]
                continue
            csv_path = device_dir / spec.path
            with csv_path.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            prefix = "dctr" if spec.kind == DatasetKind.DC_TRANSFER else "dco"
            if self._asset_namespace:
                prefix += "_" + self._asset_namespace
            if spec.geometry:
                prefix += "_" + hashlib.sha256(spec.id.encode()).hexdigest()[:12]
            sweeps = dc_records_to_sweeps(
                rows,
                spec.kind.value,
                data_source_prefix=prefix,
                agent_dataset_id=spec.id,
            )
            for sweep in sweeps:
                self._source_geometry[sweep.data_source_name] = geo if spec.geometry or geo["nf"] != 1 else {}
                local = self._staging / "data" / f"{sweep.data_source_name}.pms"
                local.write_text(
                    render_pms(sweep, w_um=w_um, l_um=l_um, polarity=self.config.device_polarity, nf=geo["nf"], field_plate_geometry=geo),
                    encoding="utf-8",
                )
                client.upload_file(local, group_name="data")
                client.call(
                    "load_data",
                    {
                        "data_type": 0,
                        "path": f"data/{local.name}",
                        "data_source_name": sweep.data_source_name,
                    },
                )
                self._layouts[sweep.data_source_name] = [sweep]

    # -- model -------------------------------------------------------------

    def _check_field_plate_session(self, card):
        if self._last_card is not None and (
                self._last_card.metadata.get('field_plate_contract_sha256') !=
                card.metadata.get('field_plate_contract_sha256')):
            raise ValueError('Field-plate topology/geometry changed; create a new session')

    def load_card(self, card: ModelCard, *, profile: str = "static") -> None:
        validate_card_version(card)
        self._check_field_plate_session(card)
        self._last_card = card.model_copy(deep=True)
        client = self._ensure_client()
        assert self._staging is not None
        source = self.config.model_source
        if self.config.model_implementation == "verilog_a":
            validate_source(source)
        # Explicitly upload the VA dependencies before loading its parameter card.
        dependencies = (("asmhemt_1010.va", "discipline.h", "constants.h")
                        if self.config.model_implementation == "verilog_a" else ())
        for name in dependencies:
            original = source if name.endswith(".va") else source.parent / name
            dependency = self._staging / "model" / name
            shutil.copy2(original, dependency)
            client.upload_file(dependency, group_name="model")
        self._server_va_path = self.config.server_model_dir.rstrip("/") + "/asmhemt_1010.va"
        model_name = "asmhemt1010" + ("_" + profile if profile != "static" else "")
        suffix = f"_{self._asset_namespace}" if self._asset_namespace else ""
        local = self._staging / "model" / f"asmhemt_{card.device_id}_{profile}{suffix}.lib"
        local.write_text(
            dump_lib(
                card,
                va_path=self._server_va_path,
                model_implementation=self.config.model_implementation,
                model_name=model_name,
                profile_switches={
                    "TRAPMOD": {"static": 0, "pulse_iv": 2, "dynamic_ron": 3}[profile]
                },
            ),
            encoding="utf-8",
        )
        client.upload_file(local, group_name="model")
        self._uploaded_lib_name = local.name
        client.call("load_model", {"path": f"model/{local.name}", "format": "hspice"})
        listing = client.call("list_available_models")
        suite_ids = _MODEL_SUITE_ID_RE.findall(listing)
        if not suite_ids:
            raise MeqlabToolError(None, f"no ModelSuite after load_model: {listing[:200]}", listing)
        matching = re.search(
            r"ID:\s*(\d+),[^\n]*[/\\]" + re.escape(local.name) + r"\s*(?:\n|$)", listing
        )
        if not matching:
            raise MeqlabToolError(None, f"loaded ModelSuite not found for {local.name}", listing)
        self._suite_id = int(matching.group(1))
        self._install_native_pages()
        added = client.call(
            "add_model_source",
            {"model_suite_id": self._suite_id, "simulator": "Nano", "model_name": model_name},
        )
        names = _MODEL_SOURCE_NAME_RE.findall(added)
        if not names:
            raise MeqlabToolError(None, f"no model source name in: {added[:200]}", added)
        self._model_source = names[0]
        self._pushed_values = {}
        self._active_profile = profile
        self._push_bounds(card)
        self._remember_profile()
        self._sim_cache = {}
        self._baseline_checks.clear_profile(profile)

    def _push_bounds(self, card: ModelCard) -> None:
        client = self._ensure_client()
        assert self._model_source is not None
        for name, spec in card.parameters.items():
            client.call(
                "set_param",
                {
                    "model_source_name": self._model_source,
                    "param_name": name,
                    "param_value": f"{spec.value:.12g}",
                    "param_min": spec.lower,
                    "param_max": spec.upper,
                    "param_step": card.metadata.get("shared_native_steps", {}).get(
                        name, (spec.upper - spec.lower) / 20.0),
                    # The server resolves parameters under the `.MODEL` node;
                    # without the full node name it hits a ModelBin cast error.
                    "node_name": self._node_name,
                },
            )
            self._pushed_values[name] = spec.value

    def _sync_params(self, card: ModelCard) -> list[str]:
        validate_card_version(card)
        self._last_card = card.model_copy(deep=True)
        client = self._ensure_client()
        assert self._model_source is not None
        changed = []
        for name, spec in card.parameters.items():
            wire_value = f"{spec.value:.12g}"
            previous = self._pushed_values.get(name)
            # Both initial bounds and later writes use this exact wire format.
            # Different Python floats can therefore represent the same server
            # value; retain the requested card without sending a no-op write.
            if previous is not None and f"{previous:.12g}" == wire_value:
                self._pushed_values[name] = spec.value
                continue
            client.call(
                "set_param",
                {
                    "model_source_name": self._model_source,
                    "param_name": name,
                    "param_value": wire_value,
                    "node_name": self._node_name,
                },
            )
            self._pushed_values[name] = spec.value
            changed.append(name)
        return changed

    # -- simulation --------------------------------------------------------

    def simulate(self, request: SimulationRequest) -> SimulationResult:
        self._check_field_plate_session(request.card)
        started = time.perf_counter()
        storage_runtime = self._run_storage.current() if self._run_storage else None
        export_mode = request.options.get("export_mode")
        batch_exports = self.config.batch_exports_for(request.kind.value, export_mode)
        if request.kind not in self._supported:
            return SimulationResult(
                success=False,
                kind=request.kind,
                message=f"MeQLab backend does not support {request.kind.value} yet",
            )
        if self._model_source is None:
            return SimulationResult(
                success=False,
                kind=request.kind,
                message="MeQLab model source not loaded; run load_card first",
            )
        if not self._layouts and not self._analysis_sweeps:
            return SimulationResult(
                success=False,
                kind=request.kind,
                message="MeQLab data sources not loaded; run catalog_datasets first",
            )
        profile = request.profile
        if request.kind == DatasetKind.PULSE and profile == "static":
            profile = "pulse_iv"
        if profile == "rf":
            profile = "static"  # Same controller as _select_profile's RF alias.
        signature = hashlib.sha256(
            repr((sorted((name, f"{value:.12g}") for name, value in request.card.values().items()),
                  profile, self._source_geometry)).encode()
        ).hexdigest()[:16]
        # An incomplete candidate remains invalid even when a later QA asks
        # for it again. Never synthesize rows or repeatedly execute this input.
        if request.kind == DatasetKind.PULSE and self._pulse_input_key(request) in self._rejected_pulse_inputs:
            self._log_tool(request, success=False, error="Pulse input previously timed out; no replay")
            return SimulationResult(success=False, kind=request.kind,
                message="Pulse input previously timed out; candidate rejected without replay")
        self._source_operation = None
        self._completed_source_exports = []
        try:
            # Checkpoint views retain model pages and can refresh them while
            # parameters are being changed. All optimizer paths (including
            # the IC-CAP strategy optimizer) enter here, so detach views before
            # synchronizing candidates or exporting an explicit simulation.
            self._ensure_client().call("clear_views")
            # A cached result still has to restore the candidate on the server.
            self._select_profile(profile, request.card)
            self._sync_params(request.card)
            self._remember_profile()
        except (MeqlabToolError, PmmsProtocolError, TimeoutError) as exc:
            self._log_tool(request, success=False, error=str(exc)[-800:])
            raise
        except ValueError as exc:
            return SimulationResult(success=False, kind=request.kind, message=str(exc)[-800:])
        identity = (profile, request.kind.value, signature)
        check = request.options.get("baseline_check")
        calibrated = self._baseline_checks.get(identity, check)
        if request.options.get("force_refresh") and check is None:
            self._baseline_checks.discard(identity)
        cached = calibrated if calibrated is not None else (
            None if request.options.get("force_refresh") else self._sim_cache.get(f"{request.kind.value}:{signature}")
        )
        if cached is not None:
            self._baseline_checks.record(identity, check, cached)
            if self.audit:
                self.audit.log("tool.simulate_cache_hit", backend=self.name,
                               kind=request.kind.value, profile=profile,
                               points=len(cached), force_refresh=False,
                               cache_identity="server_parameter_wire_values",
                               baseline_check=check, calibration_reused=calibrated is not None,
                               elapsed_seconds=time.perf_counter() - started)
            return SimulationResult(
                success=True,
                kind=request.kind,
                records=[row.copy() for row in cached],
                elapsed_seconds=time.perf_counter() - started,
                cache_hit=True,
            )
        client = self._ensure_client()
        try:
            records: list[dict[str, float]] = []
            analysis = request.kind in {DatasetKind.CV, DatasetKind.SPARAM, DatasetKind.PULSE}
            sources = [
                (name, sweep)
                for name, sweeps in (self._analysis_sweeps if analysis else self._layouts).items()
                for sweep in sweeps
                if sweep.kind == request.kind.value
            ]
            all_sources, reused, contexts = list(sources), {}, {}
            if self._response_cache is not None:
                for name, sweep in all_sources:
                    relative, context = self._response_cache.context(
                        request, sweep, self._source_geometry.get(name, {}), profile)
                    contexts[name] = relative, context
                    if not request.options.get('force_refresh'):
                        previous = self._response_cache.get(relative, context, sweep)
                        if previous is not None:
                            reused[name] = previous
                sources = [(name, sweep) for name, sweep in all_sources if name not in reused]
            # Save every source to its own fresh per-call folder (the parent
            # group is created once via a placeholder upload).  Reusing the
            # server's default folder made reads race with the async write:
            # a read returned the previous evaluation's pages.
            self._ensure_results_group()
            native = request.kind in {DatasetKind.CV, DatasetKind.PULSE} and self._staging is not None
            standard_batched = (
                request.kind in {DatasetKind.DC_TRANSFER, DatasetKind.DC_OUTPUT, DatasetKind.SPARAM}
                and self._staging is not None and batch_exports
            )
            batched = (native and batch_exports) or standard_batched
            fused_refresh = native and batched and (
                export_mode == "server_batch_fused_v1" if export_mode is not None
                else self.config.native_batch_fused_refresh)
            if (not native and not standard_batched and self._staging is not None
                    and request.options.get('force_refresh')):
                # clear_views/report preparation can leave materialized model
                # pages with invalid contents but unchanged parameter values.
                # Bypassing the Python cache alone does not re-run Nano.
                self._force_native_sources()
            if native and sources:
                # Template evaluation can execute callbacks itself. Reset every
                # marker before invalidation, never after a callback has finished.
                for name, _sweep in ([] if batched else sources):
                    pending = self._staging / "data" / self._native_marker(name)
                    pending.write_text("PENDING", encoding="utf-8")
                    client.upload_file(pending, group_name="agent_native")
                client.call("save_model", {"model_suite_id": self._suite_id, "path": "pulse.lib"})
                if not fused_refresh:
                    self._force_native_sources([name for name, _ in sources] if batched else None)
            targets: list[tuple[str, Any, str]] = []
            if standard_batched:
                batch_payloads = self._batch_native_exports(
                    sources, signature, require_native_callbacks=False,
                    invalidate_model=bool(request.options.get("force_refresh")))
            else:
                batch_payloads = self._batch_native_exports(
                    sources, signature, fused_refresh=fused_refresh) if batched else {}
            for name, _sweep in ([] if batched else sources):
                explicit = self._source_export_path(name, signature)
                saved = self._save_source(request, name, signature, "compute_export", {
                        "data_source_name": name,
                        "model_source_name": self._model_source,
                        "path": explicit,
                    })
                # The server appends per-device pages under the returned
                # location (a folder when it ends in `.dat`); let it choose
                # the default and download whatever it reports back.
                server_path = _SAVED_PATH_RE.search(saved)
                target = server_path.group(1).strip() if server_path else explicit
                if native:
                    self._wait_native_callback(name, request.kind)
                    # The first export can start asynchronous page computation.
                    # Export again after acknowledgement to capture complete Y
                    # arrays rather than an earlier NaN snapshot.
                    explicit = self._source_export_path(name, signature)
                    saved = self._save_source(request, name, signature, "acknowledged_export",
                        {"data_source_name": name, "model_source_name": self._model_source,
                         "path": explicit})
                    server_path = _SAVED_PATH_RE.search(saved)
                    target = server_path.group(1).strip() if server_path else explicit
                targets.append((name, _sweep, target))
            if batched:
                targets = [(name, sweep, "native_batch") for name, sweep in sources]
            for name, sweep, target in targets:
                offset = len(records)
                # Parse exactly the freshly exported source. Missing/mismatched
                # coordinates fail the evaluation; never silently drop a source
                # or reload an existing source under the same name.
                payload = batch_payloads[name] if batched else client.download_file(target)
                if (
                    request.kind in {DatasetKind.CV, DatasetKind.PULSE}
                    and self._staging is not None and not batched
                ):
                    base = self.config.server_model_dir.rsplit("/", 1)[0]
                    if (
                        client.download_file(f"{base}/agent_native/{self._native_marker(name)}")
                        != b"OK"
                    ):
                        self._dump_failed_result(name, signature, payload)
                        raise ValueError(
                            f"Native {request.kind.value} callback did not finish for {name}"
                        )
                try:
                    if analysis:
                        records.extend(analysis_records(sweep, payload))
                    else:
                        blocks = _sim_blocks(payload, target)
                        if not blocks:
                            raise ValueError(f"simulated data for {name} was empty or unparsable")
                        parsed = sweep_records(sweep, blocks, current_scale=self.config.current_scale)
                        geo = self._source_geometry.get(name, {})
                        records.extend({**row, **geo} for row in parsed)
                except ValueError:
                    self._dump_failed_result(name, signature, payload)
                    raise
                if self._response_cache is not None:
                    self._response_cache.save(*contexts[name], records[offset:])
            if reused:
                # 新响应仍按原source顺序消费；只对尚无响应的源提交原生求解。
                fresh_records = iter(records)
                combined = []
                for name, sweep in all_sources:
                    if name in reused:
                        combined.extend(reused[name])
                        self._response_cache.save(*contexts[name], reused[name])
                    else:
                        count = len(sweep.points) if analysis else len(sweep.x_values) * len(sweep.branches)
                        combined.extend(next(fresh_records) for _ in range(count))
                records = combined
                if self.audit:
                    self.audit.log('tool.simulate_response_reuse', kind=request.kind.value,
                                   reused_sources=len(reused), simulated_sources=len(sources))
            if not records or (
                not analysis and any(not math.isfinite(row["id"]) for row in records)
            ):
                raise ValueError(
                    "MeQLab returned empty or non-finite results; inspect NanoSpice "
                    "simulation messages and the preserved result dump"
                )
        except NativeCandidateFailure as exc:
            self._log_tool(request, success=False, error=str(exc)[-800:])
            if self._run_storage:
                self._run_storage.failed(storage_runtime)
            return SimulationResult(success=False,kind=request.kind,message=str(exc)[-800:])
        except (MeqlabToolError, PmmsProtocolError, TimeoutError) as exc:
            self._log_tool(request, success=False, error=str(exc)[-800:])
            if self._run_storage:
                self._run_storage.failed(storage_runtime)
            if self._recover_pulse_timeout(request, signature, exc):
                return SimulationResult(success=False, kind=request.kind,
                    message="Pulse source timed out; owned session replaced; candidate rejected without replay",
                    elapsed_seconds=time.perf_counter() - started)
            raise
        except ValueError as exc:
            self._log_tool(request, success=False, error=str(exc)[-800:])
            raise RuntimeError(f"Invalid MeQLab native result: {str(exc)[-800:]}") from exc
        elapsed = time.perf_counter() - started
        self._log_tool(request, success=True, points=len(records), elapsed_seconds=elapsed)
        self._sim_cache[f"{request.kind.value}:{signature}"] = [row.copy() for row in records]
        if self._run_storage:
            while len(self._sim_cache) > 32:
                self._sim_cache.pop(next(iter(self._sim_cache)))
        self._baseline_checks.record(identity, check, records)
        if self._run_storage:
            try:
                self._run_storage.settled(self, request)
            except (OSError, ValueError) as error:
                if self.audit:
                    self.audit.log('storage.cleanup_deferred', error=str(error)[:300])
        return SimulationResult(
            success=True, kind=request.kind, records=records, elapsed_seconds=elapsed,
            cache_hit=bool(reused) and not sources,
        )

    def _save_source(self, request, name, signature, phase, arguments):
        operation = {"source": name, "kind": request.kind.value, "signature": signature,
                     "phase": phase, "state": "submitted", "path": arguments["path"],
                     "geometry": self._source_geometry.get(name, {}),
                     "parameters": request.card.values()}
        if request.kind == DatasetKind.PULSE:
            operation["input_key"] = self._pulse_input_key(request)
            sweeps = self._analysis_sweeps.get(name, [])
            operation["conditions"] = [s.conditions for s in sweeps]
        self._source_operation = operation
        path = self._staging / "data" / "last_source_operation.json" if self._staging else None
        if path:
            write_json(path, operation)
        if self.audit:
            self.audit.log("mcp.source_export_started",
                           **{k: v for k, v in operation.items() if k != "parameters"})
        client = self._ensure_client()
        previous_progress = getattr(client, 'call_progress_guard', None)
        if (request.kind == DatasetKind.PULSE and self._run_storage
                and self.config.pulse_stall_window_s is not None
                and self.pulse_timeout_recovery is not None):
            runtime = self._run_storage.current()
            if runtime is not None:
                from gan_hemt_agent.mcp_client.pulse_progress import PulseProgress
                sweeps = self._analysis_sweeps.get(name, [])
                minimum = min((float(p['time']) * s.scales['time'] for s in sweeps for p in s.points), default=1e-8)
                def record_stall(evidence):
                    write_json(self._run_dir / 'pulse-stalls' / f'{signature}-{phase}.json', operation | evidence)
                    if self.audit:
                        self.audit.log('pulse.native_progress_stalled', source=name, **evidence)
                client.call_progress_guard = PulseProgress(runtime, minimum_sample_s=minimum,
                    window_s=self.config.pulse_stall_window_s, record=record_stall)
        try:
            timeout = (self.config.pulse_source_timeout_s
                       if request.kind == DatasetKind.PULSE else None)
            options = {"timeout": timeout} if timeout is not None else {}
            result = client.call("save_sim_result", arguments, **options)
        except (MeqlabToolError, PmmsProtocolError, TimeoutError) as error:
            operation.update(state="terminal_unknown", error=str(error))
            if path:
                write_json(path, operation)
            raise
        finally:
            client.call_progress_guard = previous_progress
        operation["state"] = "completed"
        match = _SAVED_PATH_RE.search(result)
        self._completed_source_exports.append(match.group(1).strip() if match else arguments['path'])
        if path:
            write_json(path, operation)
        return result

    def _source_export_path(self, name, signature):
        folder = f"{self._project_dir}/user/results" if self._run_storage else "results"
        return f"{folder}/{name}_{signature}_{uuid.uuid4().hex}"

    def _pulse_input_key(self, request):
        # Unlike server page signatures, this key survives a new upload
        # namespace/project. Parameter provenance labels do not change physics.
        metadata = request.card.metadata
        payload = {"parameters": dict(metadata.get('complete_initial_parameters', {})) | request.card.values(),
                   "controllers": metadata.get('shared_controller_profiles'),
                   "instances": metadata.get('profile_and_instance_parameters'),
                   "profile": "pulse_iv" if request.profile == "static" else request.profile,
                   "dataset_dir": str(self._dataset_dir),
                   "model": getattr(self._response_cache, 'model', None),
                   "datasets": getattr(self._response_cache, 'datasets', None),
                   "config": self.config.model_dump(mode="json")}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _recover_pulse_timeout(self, request, signature, error):
        operation = self._source_operation or {}
        if (request.kind != DatasetKind.PULSE or operation.get("state") != "terminal_unknown"
                or operation.get("signature") != signature
                or not isinstance(error, (PmmsProtocolError, TimeoutError))
                or "save_sim_result timed out" not in str(error)
                or self.pulse_timeout_recovery is None
                or self._pulse_timeout_count >= self.config.pulse_timeout_recoveries
                or self._dataset_dir is None):
            return False
        if self.native_call_guard:
            self.native_call_guard()
        # The owner MUST terminate the old solver tree, close PMMS/GUI and
        # confirm release before starting another instance. Failure is fatal.
        count = self._pulse_timeout_count + 1
        recovery, audit = self.pulse_timeout_recovery, self.audit
        run_dir, dataset_dir = self._run_dir, self._dataset_dir
        response_root, seed, storage = self._response_root, self.seed, self._run_storage
        guard, remaining = self.native_call_guard, self.native_seconds_remaining
        rejected = self._rejected_pulse_inputs | {self._pulse_input_key(request)}
        receipt = operation | {"recovery": count, "simulation_replayed": False,
                               "candidate_rejected": True}
        write_json(run_dir / "pulse-timeouts" / f"{count:02d}-{signature}.json", receipt)
        recovery(self)
        if guard:
            guard()
        # Keep this Python object: accounting wrappers and graph references
        # continue to point to it. Rebuild all server-derived identifiers.
        self.__dict__.update(type(self)(self.config, seed=seed).__dict__)
        self.audit, self.pulse_timeout_recovery = audit, recovery
        self._response_root = response_root
        self._run_storage = storage
        self.native_call_guard, self.native_seconds_remaining = guard, remaining
        self.create_session(request.device_id, run_dir)
        self.catalog_datasets(request.device_id, dataset_dir)
        self.load_card(request.card)
        self._pulse_timeout_count, self._rejected_pulse_inputs = count, rejected
        write_json(run_dir / "pulse-timeouts" / f"{count:02d}-{signature}.json",
                   receipt | {"old_session_released": True, "replacement_ready": True})
        if audit:
            audit.log("pulse.timeout_candidate_rejected", **receipt,
                      old_session_released=True, replacement_ready=True)
        return True

    def _remember_profile(self) -> None:
        self._profile_models[self._active_profile] = {
            "suite_id": self._suite_id,
            "model_source": self._model_source,
            "uploaded_lib_name": self._uploaded_lib_name,
            "pushed_values": self._pushed_values.copy(),
        }

    def _select_profile(self, profile: str, card: ModelCard) -> None:
        profile = "static" if profile == "rf" else profile
        if profile not in {"static", "pulse_iv", "dynamic_ron"}:
            raise ValueError(f"Unknown ASM-HEMT controller profile: {profile}")
        if profile == self._active_profile:
            return
        self._remember_profile()
        if profile not in self._profile_models:
            self.load_card(card, profile=profile)
            return
        saved = self._profile_models[profile]
        self._suite_id = saved["suite_id"]
        self._model_source = saved["model_source"]
        self._uploaded_lib_name = saved["uploaded_lib_name"]
        self._pushed_values = saved["pushed_values"].copy()
        self._active_profile = profile

    def _suspend_global_tree_updates(self) -> None:
        if self._global_tree_detached or self._staging is None:
            return
        if len({(g.get("w_um"), g.get("l_um"), g.get("nf", 1)) for g in self._source_geometry.values() if g}) < 2:
            return
        base = self.config.server_model_dir.rsplit("/", 1)[0]
        local = self._staging / "data" / f"global_tree_{uuid.uuid4().hex}.ini"
        statement = (
            "for(listener: workspace.getListeners()) { "
            'if(listener.getClass().getName().startsWith("com.platformda.extraction.WorkspaceTopComponent$")) '
            "workspace.removeListener(listener); }"
        )
        local.write_text("DeviceType Mosfet\nPrepare\n" + statement + "\nEnd\n", encoding="utf-8")
        client = self._ensure_client()
        client.upload_file(local, group_name="agent_native")
        client.call("build_filter_by_template",
                    {"filter_template_path": f"{base}/agent_native/{local.name}"})
        self._global_tree_detached = True
        if self.audit:
            self.audit.log("mcp.gui_tree_suppressed", project=self._project,
                           scope="owned_global_workspace_lifetime", sources=len(self._source_geometry))

    def _install_native_pages(self) -> None:
        """Install official Nano GPath/RPath custom pages, before model page creation."""
        assert self._staging is not None
        self._suspend_global_tree_updates()
        client = self._ensure_client()
        base = self.config.server_model_dir.rsplit("/", 1)[0]
        bindings = []
        for name, sweeps in self._analysis_sweeps.items():
            sweep = sweeps[0]
            if sweep.kind not in {"pulse", "cv"}:
                continue
            if name in self._native_installed_sources:
                continue
            stem = hashlib.sha256(f"{self._project}:{name}".encode()).hexdigest()[:20]
            geo = self._source_geometry.get(name, {})
            w_um = geo.get("w_um", self._geometry[0])
            l_um = geo.get("l_um", self._geometry[1])
            circuit = (
                render_transient(
                    sweep,
                    model_path="__MODEL_PATH__",
                    model_name="__MODEL_NAME__",
                    w_um=w_um,
                    l_um=l_um,
                    solver_profile=self.config.pulse_solver_profile,
                    nf=geo.get("nf", 1),
                    field_plate_geometry=((self._last_card.metadata if self._last_card else {}).get('field_plate_contract', {}).get('geometry_defaults_m', {}) | geo),
                )
                if sweep.kind == "pulse"
                else render_capacitance_netlist(
                    sweep, w_um=w_um, l_um=l_um, nf=geo.get("nf", 1),
                    field_plate_geometry=((self._last_card.metadata if self._last_card else {}).get('field_plate_contract', {}).get('geometry_defaults_m', {}) | geo)
                )
            )
            generator = self._staging / "data" / f"pulse_{stem}_g.bsh"
            generator.write_text(
                "import com.platformda.utility.common.*;\n"
                "page.setYValues(new double[1][1][page.getXValues().length]);\n"
                "java.util.Arrays.fill(page.getYValues(0,0), Double.NaN);\n"
                'file=FileUtil.createTempFile("AgentPulse", ".sp", pathLocator.getTempPath());\n'
                + f"content={json.dumps(circuit)};\n"
                + f'content=content.replace("__MODEL_PATH__", "{self._project_dir}/user/"+new java.io.File(source.getModelSuite().getPath()).getName());\n'
                + 'content=content.replace("__MODEL_NAME__", model.getModelName());\n'
                + "FileUtil.saveFile(content, file.getAbsolutePath());\n"
                + "pathHolder.setNetlistPath(file.getAbsolutePath());\n"
                + f'pathHolder.setResultPath(file.getParent()+"/output.output/"+FileUtil.getBaseName(file)+".print{"tr" if sweep.kind == "pulse" else "ac"}0");\n',
                encoding="utf-8",
            )
            reader = self._staging / "data" / f"pulse_{stem}_r.bsh"
            transition = sweep.conditions.get("pre_time", 0) + sweep.conditions.get("rise_time", 0)
            divisor = pulse_current_divisor(sweep, w_um, geo.get("nf", 1)) / self.config.current_scale
            reader.write_text(
                f"""import java.util.*;
import java.io.*;
rows=new ArrayList();
file=new java.io.File(pathHolder.getNetlistPath());
raw=file.getParent()+"/output.output/"+com.platformda.utility.common.FileUtil.getBaseName(file)+".printtr0";
br=new BufferedReader(new FileReader(raw));
while((line=br.readLine())!=null) {{
  fields=line.trim().split("\\\\s+");
  if(fields.length==4) {{
    try {{
      row=new double[4];
      for(int k=0;k<4;k++) row[k]=Double.parseDouble(fields[k]);
      rows.add(row);
    }} catch(NumberFormatException ex) {{ }}
  }}
}}
br.close();
if(rows.size()<2) throw new Exception("Incomplete native transient output");
x=page.getXValues(); y=page.getYValues(0,0); cursor=0;
for(int i=0;i<x.length;i++) {{
  target=x[i]+{transition:.17g};
  while(cursor+1<rows.size() && rows.get(cursor+1)[0]<target) cursor++;
  if(cursor+1>=rows.size() || rows.get(cursor)[0]>target) throw new Exception("Pulse time outside output");
  left=rows.get(cursor); right=rows.get(cursor+1);
  ratio=(target-left[0])/(right[0]-left[0]);
  for(int k=2;k<4;k++) {{
    bias=left[k]+ratio*(right[k]-left[k]);
    expected=(k==2) ? {sweep.conditions.get("vgs", 0):.17g} : {sweep.conditions["vds"]:.17g};
    if(Math.abs(bias-expected)>1e-7*Math.max(1,Math.abs(expected))) throw new Exception("Wrong Pulse bias");
  }}
  y[i]=(left[1]+ratio*(right[1]-left[1]))/{divisor:.17g};
  if(Double.isNaN(y[i]) || Double.isInfinite(y[i])) throw new Exception("Invalid Pulse current");
}}
com.platformda.utility.common.FileUtil.saveFile("OK", "{base}/agent_native/{self._native_marker(name)}");
""",
                encoding="utf-8",
            )
            if sweep.kind == "cv":
                reader.write_text(
                    capacitance_reader(sweep, f"{base}/agent_native/{self._native_marker(name)}"),
                    encoding="utf-8",
                )
            elif isinstance(sweep, WaveformSweep):
                reader.write_text(waveform_reader(sweep, f"{base}/agent_native/{self._native_marker(name)}", divisor), encoding="utf-8")
            else:
                # A completed reader can explicitly reject a truncated or
                # invalid transient. A missing callback remains a fatal error;
                # only these known numerical-output failures are soft rejects.
                imports,body=reader.read_text(encoding='utf-8').split('rows=new ArrayList();',1)
                marker=json.dumps(f'{base}/agent_native/{self._native_marker(name)}')
                reader.write_text(imports+'try {\nrows=new ArrayList();'+body
                    +'\n} catch(Exception agentError) { agentReason=agentError.getMessage(); '
                    +'agentNumerical=agentReason!=null && (agentReason.equals("Incomplete native transient output") '
                    +'|| agentReason.equals("Pulse time outside output") || agentReason.equals("Wrong Pulse bias") '
                    +'|| agentReason.equals("Invalid Pulse current")); '
                    +'com.platformda.utility.common.FileUtil.saveFile((agentNumerical ? "INVALID:" : "ERROR:")'
                    +'+agentError.toString(),'+marker+'); }\n',encoding='utf-8')
            token = uuid.uuid4().hex
            template = self._staging / "data" / f"pulse_install_{token}.ini"
            template.write_text(
                "DeviceType Mosfet\nSource\ndata(Data) 0\nEnd\nPrepare\n"
                + f"mea=workspace.getMeaSourceByName({json.dumps(name)});\n"
                + 'filler.fill("Data", mea);\n'
                + "for(int i=0;i<pages.size();i++) {\n"
                + "pt=pages.get(i).getPageType(); root=pt.getRoot();\n"
                + "root.setType(2); pt.setType(2);\n"
                + f'root.setSimulationPath("Nano.GPath", "{base}/agent_native/{generator.name}");\n'
                + f'root.setSimulationPath("Nano.RPath", "{base}/agent_native/{reader.name}");\n'
                + f'pt.setSimulationPath("Nano.GPath", "{base}/agent_native/{generator.name}");\n'
                + f'pt.setSimulationPath("Nano.RPath", "{base}/agent_native/{reader.name}");\n'
                + "workspace.updatePageTypeRoot(root); workspace.updatePageType(pt);\n"
                + "}\n"
                + "End\n",
                encoding="utf-8",
            )
            # Prepare evaluates each template line independently. Keep loops
            # in a sourced script; a multi-line inline loop silently fails.
            text = template.read_text(encoding="utf-8")
            prefix, body = text.split("Prepare\n", 1)
            prepare = body.rsplit("\nEnd\n", 1)[0]
            # Filler adds a calculated data(Data) page to the measurement source.
            # Only original measurement pages receive simulator callbacks; the
            # calculated page is not a native circuit page. Snapshot before fill.
            prepare = prepare.replace('filler.fill("Data", mea);',
                'pages=new java.util.ArrayList(mea.getPages());\nfiller.fill("Data", mea);')
            installer = self._staging / "data" / f"pulse_install_{token}.bsh"
            installed = f"{base}/agent_native/pulse_{stem}.installed"
            installer.write_text(
                prepare
                + f'\ncom.platformda.utility.common.FileUtil.saveFile("OK", "{installed}");\n',
                encoding="utf-8",
            )
            template.write_text(
                prefix + f'Prepare\nsource("{base}/agent_native/{installer.name}");\n' + "End\n",
                encoding="utf-8",
            )
            for asset in (generator, reader):
                client.upload_file(asset, group_name="agent_native")
                self._native_assets[f"agent_native/{asset.name}"] = asset
            # Creating hundreds of Swing template panels builds a deep AWT
            # listener chain (observed StackOverflowError at source 238).
            # Bind every source in one template invocation, not one per source.
            if bindings:
                prepare = prepare.replace('filler.fill("Data", mea);', "")
            bindings.append((name, installed, prepare))
        if not bindings:
            return
        # One 204-source template finished its bindings but exceeded the
        # transport's 180s receipt deadline. Small batches avoid both the deep
        # Swing listener chain and a single oversized call; retain every source.
        for start in range(0, len(bindings), 32):
            selected = bindings[start:start+32]
            token = uuid.uuid4().hex
            batch = self._staging / "data" / f"pulse_install_batch_{token}.bsh"
            parts = []
            for index, (_name, installed, prepare) in enumerate(selected):
                if index == 0 and 'filler.fill("Data", mea);' not in prepare:
                    prepare = prepare.replace('pages=new java.util.ArrayList(mea.getPages());',
                        'pages=new java.util.ArrayList(mea.getPages());\nfiller.fill("Data", mea);')
                parts.append(prepare + f'\ncom.platformda.utility.common.FileUtil.saveFile("OK", "{installed}");\n')
            # All bindings complete before any simulation is requested. One
            # invalidation per batch is sufficient; the old per-source scan
            # performed 204 * 264 reflective BeanShell iterations globally.
            parts.append("for(int k=0;k<workspace.getSourceNumber();k++) { src=workspace.getSource(k); "
                         "if(src instanceof com.platformda.extraction.ModelSource) src.invalidateRecords(); }\n")
            batch.write_text("\n".join(parts), encoding="utf-8")
            template = batch.with_suffix(".ini")
            template.write_text('DeviceType Mosfet\nSource\ndata(Data) 0\nEnd\nPrepare\n'
                + f'source("{base}/agent_native/{batch.name}");\nEnd\n', encoding="utf-8")
            for asset in (batch, template):
                client.upload_file(asset, group_name="agent_native")
                self._native_assets[f"agent_native/{asset.name}"] = asset
            client.call("build_filter_by_template",
                        {"filter_template_path": f"{base}/agent_native/{template.name}"})
            for name, installed, _prepare in selected:
                if client.download_file(installed).decode("utf-8") != "OK":
                    raise ValueError("MeQLab Pulse page installation did not complete")
                self._native_installed_sources.add(name)

    def _native_marker(self, name: str) -> str:
        stem = hashlib.sha256(f"{self._project}:{name}".encode()).hexdigest()[:20]
        return f"native_{stem}.read"

    def _wait_native_callback(self, name: str, kind: DatasetKind) -> None:
        client = self._ensure_client()
        base = self.config.server_model_dir.rsplit("/", 1)[0]
        marker = f"{base}/agent_native/{self._native_marker(name)}"
        deadline = time.monotonic() + min(self.config.call_timeout_s, 30.0)
        while True:
            receipt=client.download_file(marker)
            if receipt==b'OK':
                return
            if receipt.startswith((b'INVALID:',b'ERROR:')):
                message=receipt.decode('utf-8',errors='replace')
                if self._staging is not None:
                    self._dump_failed_result(name,'callback',receipt)
                if receipt.startswith(b'INVALID:'):
                    raise NativeCandidateFailure(f'Native {kind.value} candidate rejected for {name}: {message}')
                raise ValueError(f'Native {kind.value} reader failed for {name}: {message}')
            if time.monotonic() >= deadline:
                raise ValueError(f"Native {kind.value} callback did not finish for {name}")
            time.sleep(min(self.config.job_poll_interval_s, 1.0))

    def _force_native_sources(self, reset_markers: list[str] | None = None) -> None:
        """Invalidate the native server page cache before an uncached evaluation."""
        if self._staging is None:
            return
        token = uuid.uuid4().hex
        local = self._staging / "data" / f"native_refresh_{token}.ini"
        statement = (
            "for(int k=0;k<workspace.getSourceNumber();k++) { src=workspace.getSource(k); "
            f"if(src.getName().equals({json.dumps(self._model_source)})) {{ "
            "src.invalidateRecords(); pages=src.getPages(); for(int i=0;i<pages.size();i++) pages.get(i).setSimRequired(true); }}"
        )
        if reset_markers:
            base = self.config.server_model_dir.rsplit("/", 1)[0]
            statement = " ".join(
                f'com.platformda.utility.common.FileUtil.saveFile("PENDING", '
                f'{json.dumps(base + "/agent_native/" + self._native_marker(name))});'
                for name in reset_markers
            ) + " " + statement
        # Prepare runs for multiple filler bindings. Invalidation and marker
        # resets belong to the invocation, not to every bound device/source.
        base = self.config.server_model_dir.rsplit("/", 1)[0]
        claim = f"{base}/agent_native/native_refresh_{token}.claim"
        statement = f"if(new java.io.File({json.dumps(claim)}).createNewFile()) {{ {statement} }}"
        local.write_text(
            "DeviceType Mosfet\nPrepare\n" + statement + "\nEnd\n",
            encoding="utf-8",
        )
        client = self._ensure_client()
        client.upload_file(local, group_name="agent_native")
        base = self.config.server_model_dir.rsplit("/", 1)[0]
        client.call(
            "build_filter_by_template",
            {"filter_template_path": f"{base}/agent_native/{local.name}"},
        )

    def _batch_native_exports(self, sources, signature: str, *,
                              require_native_callbacks: bool = True,
                              invalidate_model: bool = False,
                              fused_refresh: bool | None = None) -> dict[str, bytes]:
        from gan_hemt_agent.mcp_client.native_batch import (
            NativeBatchCandidateFailure, export_script, unpack_exports, recover_completed_export,
        )

        client = self._ensure_client()
        base = self.config.server_model_dir.rsplit("/", 1)[0]
        payloads = {}
        size = self.config.native_export_batch_size
        refresh_markers = (
            [base + "/agent_native/" + self._native_marker(name) for name, _ in sources]
            if require_native_callbacks and (
                self.config.native_batch_fused_refresh if fused_refresh is None else fused_refresh) else None
        )
        for offset in range(0, len(sources), size):
            selected = sources[offset:offset + size]
            names = [name for name, _ in selected]
            token = f"{signature}_{uuid.uuid4().hex}"
            folder = f"{self._project_dir}/user/results/native_batch_{token}"
            script = self._staging / "data" / f"native_export_{token}.bsh"
            script.write_text(export_script(
                self._model_source, names,
                [base + "/agent_native/" + self._native_marker(name) for name in names]
                if require_native_callbacks else None,
                folder, token, refresh_markers=refresh_markers if offset == 0 else None,
                invalidate_model=invalidate_model and offset == 0,
                parallel_processes=self.config.native_parallel_processes),
                encoding="utf-8")
            template = script.with_suffix(".ini")
            template.write_text('DeviceType Mosfet\nSource\ndata(Data) 0\nEnd\nPrepare\n'
                + f'if(!new java.io.File("{folder}.lock").exists()) '
                + f'source("{base}/agent_native/{script.name}");\nEnd\n', encoding="utf-8")
            for asset in (script, template):
                client.upload_file(asset, group_name="agent_native")
            operation_path = script.with_suffix('.operation.json')
            operation = {'identity': token, 'sources': names, 'folder': folder,
                         'state': 'submitted', 'signature': signature}
            write_json(operation_path, operation)
            try:
                client.call("build_filter_by_template", {
                    "filter_template_path": f"{base}/agent_native/{template.name}"})
                payload = client.download_file(f"{folder}.zip")
            except (MeqlabToolError, PmmsProtocolError, TimeoutError) as error:
                # 候选的真实非有限波形仍由原优化器按候选失败处理，不改成基础设施故障。
                if isinstance(error, MeqlabToolError) and "Native batch candidate rejected:" in error.message:
                    write_json(operation_path, operation | {'state': 'numerical_failure', 'error': str(error)})
                    raise NativeCandidateFailure(error.message) from error
                operation.update(state='terminal_unknown', error=str(error))
                write_json(operation_path, operation)
                try:
                    payload = recover_completed_export(self, folder, token, script.with_suffix('.zip'))
                    unpack_exports(payload, names, token)
                    # 终态和完整归档已确认，原消息通道还需一次只读访问成功才允许继续用。
                    client.unhealthy_reason = None
                    probe = client.call('exist_project', {'project_name': self._project})
                    if '否' in probe:
                        raise RuntimeError('Native project disappeared after completed export')
                except Exception as recovery_error:
                    if isinstance(recovery_error, NativeBatchCandidateFailure):
                        client.unhealthy_reason = None
                        probe = client.call('exist_project', {'project_name': self._project})
                        if '否' in probe:
                            raise RuntimeError('Native project disappeared after rejected candidate') from error
                        write_json(operation_path, operation | {
                            'state': 'numerical_failure', 'error': str(recovery_error),
                            'simulation_replayed': False})
                        raise NativeCandidateFailure(str(recovery_error)) from error
                    client.unhealthy_reason = str(error)
                    write_json(operation_path, operation | {'recovery_error': str(recovery_error)})
                    raise error from recovery_error
                operation.update(recovered=True, simulation_replayed=False)
                if self.audit:
                    self.audit.log('mcp.native_export_recovered', identity=token,
                                   sources=names, simulation_replayed=False)
            metrics = {}
            payloads.update(zip(names, unpack_exports(payload, names, token, metrics=metrics), strict=True))
            if metrics and self.audit:
                self.audit.log("mcp.server_batch_metrics", kind=selected[0][1].kind,
                               parallel_processes=self.config.native_parallel_processes, **metrics)
            write_json(operation_path, operation | {'state': 'completed'})
            if self.config.native_parallel_processes is not None:
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    receipt = json.loads(archive.read("parallel.json"))
                if (receipt["identity"] != token or receipt["processes"] != self.config.native_parallel_processes
                        or not receipt["completed"]):
                    raise ValueError("Native parallel execution receipt differs from the requested batch")
                write_json(script.with_suffix(".receipt.json"), receipt)
                if self.audit:
                    self.audit.log("mcp.native_parallel_batch", sources=names, **receipt)
        return payloads

    # -- fitting (local optimizer over the MCP loop) ------------------------

    def _dump_failed_result(self, name: str, signature: str, payload: bytes | str) -> None:
        """Keep the offending server page for diagnosis."""
        if self._staging is None:
            return
        dumps = self._staging / "result_dumps"
        dumps.mkdir(parents=True, exist_ok=True)
        (dumps / f"{name}_{signature}.dat").write_bytes(
            payload if isinstance(payload, bytes) else str(payload).encode("utf-8")
        )

    def _ensure_results_group(self) -> None:
        """Create the server-side parent folder for per-call result paths.

        save_sim_result does not create intermediate folders, but upload_file
        creates its group directory; a placeholder therefore prepares
        `<base>/results/` for the explicit per-call result paths.
        """
        if self._results_group_ready:
            return
        if self._run_storage and self._project_dir:
            (Path(self._project_dir) / 'user/results').mkdir(parents=True, exist_ok=True)
            self._results_group_ready = True
            return
        client = self._ensure_client()
        if self._staging is None:
            # Fake-client test context: no staging, nothing to upload.
            self._results_group_ready = True
            return
        placeholder = self._staging / "data" / ".results_placeholder"
        placeholder.write_text("", encoding="utf-8")
        client.upload_file(placeholder, group_name="results", file_name=".keep")
        self._results_group_ready = True

    def run_fit(self, request: FitRequest) -> FitResult:
        from gan_hemt_agent.extraction.reference_fit import run_reference_fit

        # Loaded views auto-refresh on parameter writes, racing the explicit
        # optimizer simulation and shared server card export. Rebuild them at
        # the next checkpoint/QA after the numerical loop finishes.
        self._ensure_client().call("clear_views")
        return run_reference_fit(self, request, seed=self.seed,
                                 global_maxiter=self.config.fit_global_maxiter,
                                 diff_step=self.config.fit_diff_step)

    # -- QA / export -------------------------------------------------------

    def official_qa(self, report_path: Path) -> dict[str, Any]:
        """Run vendor QA, then export its views without parallel refresh storms."""

        client = self._ensure_client()
        views = self.create_views()
        job_id = client.start_job("start_qa", {})
        status, text = client.poll_job(job_id)
        if status != "DONE":
            raise MeqlabToolError(None, f"official QA job {status}: {text[:300]}", text)
        rules=client.call("get_view_group_error")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.with_suffix('.rules.json').write_text(json.dumps({
            'status':status,'job_id':job_id,'view_count':views['view_count'],
            'rule_results':rules,'workbook_exported':False},ensure_ascii=False,indent=2),encoding='utf-8')
        server_path = f"{self._project_dir}/user/report/official_qa.xlsx"
        if self.config.external_ieps:
            # Use the same serial preparation and vendor XLSX exporter as
            # verified checkpoint exports. dump_report starts competing view
            # refreshes and can block the entire PMMS session until timeout.
            self._dump_serialized_views(server_path)
        else:
            client.call("dump_report", {"path": server_path})
        payload = client.download_file(server_path)
        with zipfile.ZipFile(io.BytesIO(payload)) as workbook:
            if "xl/workbook.xml" not in workbook.namelist():
                raise ValueError("MeQLab QA export is not an XLSX workbook")
        report_path.write_bytes(payload)
        report_path.with_suffix('.rules.json').write_text(json.dumps({
            'status':status,'job_id':job_id,'view_count':views['view_count'],
            'rule_results':rules,'workbook_exported':True},ensure_ascii=False,indent=2),encoding='utf-8')
        return {
            "status": status,
            "job_id": job_id,
            "report": str(report_path),
            "view_count": views["view_count"],
            "rule_results": rules,
        }

    def run_qa(self, card: ModelCard, records: list[dict[str, float]], validation_loss: float):
        from gan_hemt_agent.qa import run_qa as local_run_qa

        return local_run_qa(card, records, validation_loss)

    def save_checkpoint(self, card: ModelCard, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(card.model_dump_json(indent=2), encoding="utf-8")
        if self._suite_id is not None:
            self._export_lib(card, path.with_suffix(".lib"))
            self._save_project_state(card, path, attempt_server_save=False)
            if self._run_storage and self._run_dir:
                self._run_storage.checkpoints(self._run_dir)

    def export_card(self, card: ModelCard, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(card.model_dump_json(indent=2), encoding="utf-8")
        if self._suite_id is not None:
            self._export_lib(card, path.with_suffix(".lib"))
            self._save_project_state(card, path, attempt_server_save=True)

    def create_views(self, fields: list[dict[str, str]] | None = None) -> dict[str, Any]:
        """Track exact agent-owned view/selection fields and verify construction."""
        client = self._ensure_client()
        if self.config.external_ieps:
            # Keep the GUI's Ctrl+J auto-simulation switch off. Explicit MCP
            # calls above supply the verified data; charts must not compete for
            # the same finite Nano worker pool during optimization/export.
            self._configure_external_engine()
        if not self._model_source:
            raise ValueError("Load data and model before creating views")
        if self._analysis_sweeps and self._last_card is not None:
            card = self._last_card.model_copy(deep=True)
            for kind in sorted(
                {s.kind for sweeps in self._analysis_sweeps.values() for s in sweeps}
            ):
                result = self.simulate(
                    SimulationRequest(
                        device_id=card.device_id,
                        kind=DatasetKind(kind),
                        card=card,
                        points=[],
                        profile="pulse_iv" if kind == "pulse" else "static",
                    )
                )
                if not result.success:
                    raise ValueError(f"Cannot build {kind} QA views: {result.message}")
            # Native CV refresh invalidates other pages on the static source.
            # Python result-cache hits do not mark those server pages complete.
            # Drain pending ordinary DC/RF pages sequentially before showing a
            # large workbook, rather than letting every chart start jobs.
            ordinary = {s.kind for sweeps in self._layouts.values() for s in sweeps}
            if any(s.kind == 'sparam' for sweeps in self._analysis_sweeps.values() for s in sweeps):
                ordinary.add('sparam')
            for kind in sorted(ordinary):
                result = self.simulate(SimulationRequest(
                    device_id=card.device_id, kind=DatasetKind(kind), card=card,
                    points=[], profile='static', options={'force_refresh': True},
                ))
                if not result.success:
                    raise ValueError(f"Cannot complete {kind} server pages before QA views: {result.message}")
            for profile in list(self._profile_models):
                self._select_profile(profile, card)
                self._sync_params(card)
                self._remember_profile()
            self._select_profile("static", card)
            self._sync_params(card)
            self._remember_profile()
        chosen = (
            [ViewFields.model_validate(item) for item in fields]
            if fields is not None
            else (
                self._view_fields
                or [
                    ViewFields(
                        filter_string="name," + name,
                        source_string=name + "," + self._model_source,
                        page_string="id_vg" if sweeps[0].kind == "dc_transfer" else "id_vd",
                    )
                    for name, sweeps in self._layouts.items()
                ]
                + [
                    ViewFields(
                        filter_string="name,agent_view_" + name,
                        source_string=name
                        + ","
                        + self._profile_models[
                            "pulse_iv" if sweeps[0].kind == "pulse" else "static"
                        ]["model_source"],
                        page_string="group=" + page,
                    )
                    for name, sweeps in self._analysis_sweeps.items()
                    for page in sweeps[0].page_names
                ]
            )
        )
        if not chosen or not self._model_source:
            raise ValueError("Load data and model before creating views")
        global_views = len({(g.get("w_um"), g.get("l_um"), g.get("nf", 1)) for g in self._source_geometry.values() if g}) > 1
        if global_views:
            self._create_global_filters()
        # The verbose global catalog exceeded the vendor gRPC 4MB response
        # limit (observed 15.6MB). Verify owned names in small native receipts.
        listing = "" if global_views else client.call("list_filters")
        for name in {**self._layouts, **self._analysis_sweeps}:
            if global_views:
                profile = "pulse_iv" if name in self._analysis_sweeps and self._analysis_sweeps[name][0].kind == "pulse" else "static"
                if (name, self._profile_models[profile]["model_source"]) in self._native_view_bindings:
                    continue
            if name in self._analysis_sweeps:
                assert self._staging is not None
                source = self._profile_models[
                    "pulse_iv" if self._analysis_sweeps[name][0].kind == "pulse" else "static"
                ]["model_source"]
                binding = (name, source)
                if binding in self._native_view_bindings:
                    continue
                token = uuid.uuid4().hex
                template = self._staging / "data" / f"view_{token}.ini"
                template.write_text(
                    "DeviceType Mosfet\nSource\ndata(Data) 0\nmodel(Model) 0\nEnd\nPrepare\n"
                    + f'filler.fill("Data", workspace.getMeaSourceByName({json.dumps(name)}));\n'
                    + f'for(int k=0;k<workspace.getSourceNumber();k++) {{ src=workspace.getSource(k); if(src.getName().equals({json.dumps(source)})) filler.fill("Model",src); }}\n'
                    + "filler.setup();\n"
                    + f"End\nFilter\ntype op\nname agent_view_{name}\npage data(Data)\ndevice data(Data)\nsource Data Model\nrule rms(Data, Model)\nEnd\n",
                    encoding="utf-8",
                )
                client.upload_file(template, group_name="agent_native")
                base = self.config.server_model_dir.rsplit("/", 1)[0]
                client.call(
                    "build_filter_by_template",
                    {"filter_template_path": f"{base}/agent_native/{template.name}"},
                )
                self._native_view_bindings.add(binding)
                continue
            if not re.search(r"^\s*-\s*" + re.escape(name) + r"(?:\s|\()", listing, re.MULTILINE):
                client.call("build_filter_by_data", {"data_source_name": name})
        client.call("clear_views")
        client.call("view", {"view_fields": [item.arguments() for item in chosen]})
        # get_view_group_error counts only views with RuleResults. C-V views
        # may exist without a rule result, so that response is not an inventory.
        assert self._staging is not None
        token = uuid.uuid4().hex
        count_path = f"{self._project_dir}/user/agent_view_count_{token}.txt"
        verify = self._staging / "data" / f"verify_views_{token}.ini"
        statement = (
            "count=0; groups=workspace.getLoadedViewGroups(); "
            "for(int i=0;i<groups.size();i++) { views=groups.get(i).getViews(false); "
            "for(int j=0;j<views.size();j++) if(views.get(j) instanceof "
            "com.platformda.extraction.filter.FilterView) count++; } "
            f'com.platformda.utility.common.FileUtil.saveFile(""+count, "{count_path}");'
        )
        verify.write_text("DeviceType Mosfet\nPrepare\n" + statement + "\nEnd\n", encoding="utf-8")
        client.upload_file(verify, group_name="agent_native")
        base = self.config.server_model_dir.rsplit("/", 1)[0]
        deadline = time.monotonic() + 10.0
        while True:
            client.call(
                "build_filter_by_template",
                {"filter_template_path": f"{base}/agent_native/{verify.name}"},
            )
            count = int(client.download_file(count_path).decode("utf-8").strip())
            errors = client.call("get_view_group_error")
            if count >= len(chosen):
                self._view_fields = chosen
                return {"view_count": count, "view_errors": errors}
            if time.monotonic() >= deadline:
                raise ValueError(f"MeQLab created {count} views, expected at least {len(chosen)}")
            time.sleep(0.5)

    def _create_global_filters(self) -> None:
        """Construct all condition filters in small templates, avoiding GUI churn."""
        client = self._ensure_client()
        assert self._staging is not None
        base = self.config.server_model_dir.rsplit("/", 1)[0]
        bindings = []
        for name in {**self._layouts, **self._analysis_sweeps}:
            profile = "pulse_iv" if name in self._analysis_sweeps and self._analysis_sweeps[name][0].kind == "pulse" else "static"
            source = self._profile_models[profile]["model_source"]
            if (name, source) not in self._native_view_bindings:
                bindings.append((name, source))
        for start in range(0, len(bindings), 16):
            selected = bindings[start:start+16]
            models = list(dict.fromkeys(source for _name, source in selected))
            declarations = [f"data(D{i}) 0" for i in range(len(selected))]
            declarations += [f"model(M{i}) 0" for i in range(len(models))]
            prepare = [f'filler.fill("D{i}", workspace.getMeaSourceByName({json.dumps(name)}));'
                       for i, (name, _source) in enumerate(selected)]
            prepare += [f'for(int k=0;k<workspace.getSourceNumber();k++) {{ src=workspace.getSource(k); if(src.getName().equals({json.dumps(source)})) filler.fill("M{i}",src); }}'
                        for i, source in enumerate(models)]
            prepare.append("filler.setup();")
            filters = []
            for i, (name, source) in enumerate(selected):
                model = f"M{models.index(source)}"
                filter_name = "agent_view_" + name if name in self._analysis_sweeps else name
                filters.append(f"Filter\ntype op\nname {filter_name}\npage data(D{i})\n"
                    f"device data(D{i})\nsource D{i} {model}\nrule rms(D{i}, {model})\nEnd\n")
            token = uuid.uuid4().hex
            script = self._staging / "data" / f"global_views_{token}.bsh"
            verified = f"{base}/agent_native/{token}.valid_filters"
            expected_names = ["agent_view_" + name if name in self._analysis_sweeps else name
                              for name, _source in selected]
            # Instantiate the vendor parser/filler directly. The MCP template
            # wizard rebuilds Swing editors for every data/model alias, whose
            # listener chain made successive batches double in elapsed time.
            # A Prepare-only wrapper has no alias editors; the inner template
            # still uses exactly the native filter and RMS-rule semantics.
            inner = script.with_suffix(".filters.ini")
            inner.write_text("DeviceType Mosfet\nSource\n" + "\n".join(declarations)
                + "\nEnd\n" + "".join(filters), encoding="utf-8")
            script.write_text(
                "group=com.platformda.extraction.filter.template.FilterTemplateGroup.load("
                + f'workspace.getDistinctDeviceTagsBySource().get(0), "{base}/agent_native/{inner.name}");\n'
                + "nativeFiller=new com.platformda.extraction.filter.template.FilterTemplateFiller(group, workspace);\n"
                + "\n".join(line.replace("filler.", "nativeFiller.") for line in prepare)
                + "\nfilters=group.getFilterTemplates(nativeFiller);\n"
                # FilterSetup emits filterChanged after Prepare returns too.
                # Keep the GUI-tree listener detached for this owned global
                # workspace, not only inside the add loop. It belongs to the
                # workspace lifetime; opening a fresh project attaches its own
                # listener. Simulation/model listeners and view groups remain.
                + "for(listener: workspace.getListeners()) { "
                + 'if(listener.getClass().getName().startsWith("com.platformda.extraction.WorkspaceTopComponent$")) '
                + "workspace.removeListener(listener); }\n"
                + "createdNames=new java.util.HashSet();\n"
                + "for(int i=0;i<filters.size();i++) { filter=filters.get(i).getFilter(nativeFiller, workspace); "
                + 'if(filter==null) throw new RuntimeException("Native filter construction failed"); '
                + 'if(!workspace.addFilter(filter)) throw new RuntimeException("Native filter insertion failed"); '
                + "createdNames.add(filter.getFilterData().getName()); }\n"
                + "verifiedCount=0; for(filterName: new String[]{"
                + ",".join(json.dumps(name) for name in expected_names)
                + "}) if(createdNames.contains(filterName)) verifiedCount++;\n"
                + f'com.platformda.utility.common.FileUtil.saveFile(""+verifiedCount, "{verified}");\n',
                encoding="utf-8")
            template = script.with_suffix(".ini")
            template.write_text("DeviceType Mosfet\nPrepare\n"
                + f'source("{base}/agent_native/{script.name}");\nEnd\n', encoding="utf-8")
            for asset in (inner, script, template):
                client.upload_file(asset, group_name="agent_native")
            client.call("build_filter_by_template",
                        {"filter_template_path": f"{base}/agent_native/{template.name}"})
            if client.download_file(verified).decode("utf-8").strip() != str(len(selected)):
                raise ValueError("Native global filter name inventory does not match the batch")
            self._native_view_bindings.update(selected)

    def _save_project_state(
        self, card: ModelCard, path: Path, *, attempt_server_save: bool
    ) -> None:
        if not self._project or not self._project_dir or self._staging is None:
            raise ValueError("Cannot persist a MeQLab project without session context")
        client = self._ensure_client()
        reference = self._checkpoint_view_reference
        reuse_views = (not attempt_server_save and reference is not None
                       and reference["fields"] == self._view_fields)
        # Checkpointing must not restart view auto-refresh jobs between fits.
        # Reuse a labelled layout reference; final exports render current views.
        view_result = ({"view_count": reference["count"]} if reuse_views else self.create_views())
        self.last_project_save = {}
        # Immutable generations keep the last good snapshot usable after a
        # later partial export or disconnect. The pointer is committed last.
        package = path.with_suffix(".meqlab")
        if self._run_dir is not None and not package.resolve().is_relative_to(
            self._run_dir.resolve()
        ):
            # External card exports still keep the recovery bundle under the
            # active run, where the guarded latest-state pointer can resolve it.
            package = self._run_dir / package.name
        folder = package / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        originals = {
            "card.json": path,
            "card.lib": path.with_suffix(".lib"),
            "card.server.lib": path.with_suffix(".server.lib"),
        }
        if self.config.model_implementation == "verilog_a":
            originals.update(
                {
                    name: path.parent / name
                    for name in ("asmhemt_1010.va", "discipline.h", "constants.h")
                }
            )
        originals.update(
            {
                f"data/{name}.pms": self._staging / "data" / f"{name}.pms"
                for name in {**self._layouts, **self._analysis_sweeps}
            }
        )
        originals.update(self._native_assets)
        # A DC-only stage updates static, while Pulse can still hold the last
        # accepted card. Reusing the view layout skips create_views(), so its
        # profile synchronization cannot be relied on for persistence.
        if self._profile_models:
            previous_profile = self._active_profile
            try:
                for profile in list(self._profile_models):
                    self._select_profile(profile, card)
                    self._sync_params(card)
                    self._remember_profile()
            finally:
                self._select_profile(previous_profile, card)
        for profile, context in self._profile_models.items():
            client.call(
                "save_model", {"model_suite_id": context["suite_id"], "path": "profile.lib"}
            )
            native = client.download_file(
                f"{self._project_dir}/user/{context['uploaded_lib_name']}"
            )
            values = parse_lib(native.decode("utf-8"))
            if values.get("trapmod") != {"static": 0, "pulse_iv": 2, "dynamic_ron": 3}[profile]:
                raise ValueError(f"Profile {profile} controller changed unexpectedly")
            if any(
                not math.isclose(
                    values.get(name.lower(), math.nan), spec.value, rel_tol=1e-9, abs_tol=1e-24
                )
                for name, spec in card.parameters.items()
            ):
                raise ValueError(f"Profile {profile} export does not match the checkpoint card")
            relative = f"profiles/{profile}.server.lib"
            target = asset_path(folder, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(native)
            files[relative] = digest(target)
        for relative, original in originals.items():
            target = asset_path(folder, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
            files[relative] = digest(target)
        if reuse_views:
            payload = reference["payload"]
        else:
            server_path = f"{self._project_dir}/user/agent_views.xlsx"
            if self.config.external_ieps:
                self._dump_serialized_views(server_path)
            else:
                client.call("dump_view_group", {"path": server_path})
            payload = client.download_file(server_path)
        with zipfile.ZipFile(io.BytesIO(payload)) as workbook:
            if "xl/workbook.xml" not in workbook.namelist():
                raise ValueError("MeQLab view export is not an XLSX workbook")
        (folder / "views.xlsx").write_bytes(payload)
        files["views.xlsx"] = digest(folder / "views.xlsx")
        reference_hash = reference["card_sha256"] if reuse_views else digest(path)
        if not reuse_views:
            self._checkpoint_view_reference = {
                "payload": payload, "count": view_result["view_count"],
                "fields": list(self._view_fields), "card_sha256": reference_hash,
            }
        server_save = {"attempted": attempt_server_save, "success": None}
        if attempt_server_save:
            try:
                client.call("save_current_project")
                server_save["success"] = True
            except MeqlabToolError as exc:
                # Only bypass the diagnosed defect, never hide unrelated failures.
                if exc.code != 8 or "viewGroups" not in exc.message or "null" not in exc.message:
                    raise
                server_save.update(success=False, error=str(exc))
        state = ProjectState(
            schema_version=4 if self.config.model_implementation == "nano_builtin" else 3,
            model_implementation=self.config.model_implementation,
            asset_namespace=self._asset_namespace,
            created_utc=datetime.now(UTC).isoformat(),
            project_name=self._project,
            project_dir=self._project_dir,
            device_id=card.device_id,
            model_source=self._model_source,
            uploaded_lib_name=self._uploaded_lib_name,
            layouts=self._layouts,
            analysis_sweeps=self._analysis_sweeps,
            profile_models=self._profile_models,
            geometry_um=self._geometry,
            geometry_by_source=self._source_geometry,
            view_fields=self._view_fields,
            view_count=view_result["view_count"],
            view_workbook_scope="layout_reference" if reuse_views else "current_card",
            view_reference_card_sha256=reference_hash,
            files=files,
            server_save=server_save,
        )
        state_path = folder / "project_state.json"
        write_json(state_path, state.model_dump(mode="json"))
        # Check the complete bundle before exposing the newest recovery pointer.
        read_state(state_path)
        if self._run_dir is not None:
            write_json(
                self._run_dir / "meqlab_project_state.json",
                {
                    "state_file": str(state_path.resolve().relative_to(self._run_dir.resolve())),
                    "sha256": digest(state_path),
                },
            )
        self.last_project_save = {
            "mode": "project_side",
            "portable_complete": True,
            "state_file": str(state_path.resolve()),
            "view_count": state.view_count,
            "server_save": server_save,
        }
        write_json(path.with_suffix(".persistence.json"), self.last_project_save)
        if self.audit is not None:
            self.audit.log("mcp.project_persistence", **self.last_project_save)

    def resume_requires_rebuild(self, path: Path) -> bool:
        """A portable snapshot is not proof that the vendor saved its workspace."""
        state, _card = read_state(path.resolve())
        return state.server_save.get("success") is not True

    def rebuild_resume_project(
        self, path: Path, device_dir: Path, card: ModelCard, *, run_dir: Path
    ) -> dict[str, Any]:
        """Reconstruct an interrupted run without reusing detached ModelSuites."""
        state, saved_card = read_state(path.resolve())
        if state.model_implementation != self.config.model_implementation:
            raise ValueError("Checkpoint model implementation differs from MeQLab configuration")
        self._asset_namespace = state.asset_namespace
        if saved_card.values() != card.values() or saved_card.device_id != card.device_id:
            raise ValueError("Graph card differs from the verified MeQLab checkpoint")
        expected_switches = {}
        for profile in state.profile_models:
            original = path.parent / "profiles" / f"{profile}.server.lib"
            values = parse_lib(original.read_text(encoding="utf-8"))
            expected_switches[profile] = {
                key: values[key] for key in ("trapmod", "shmod", "rgatemod", "rdsmod")
            }
        project = self.create_session(card.device_id, run_dir)
        self.catalog_datasets(card.device_id, device_dir)
        self.load_card(card)
        for profile in state.profile_models:
            self._select_profile(profile, card)
            self._sync_params(card)
            self._remember_profile()
        self._select_profile("static", card)
        # Populate and verify every model page before a view export can start
        # background DC simulations. Rendering cold reconstructed pages can
        # exhaust the Nano pool while dump_view_group waits for those workers.
        # A failed forward check must not publish a new recovery snapshot.
        points = {}
        for kind in DatasetKind:
            result = self.simulate(SimulationRequest(
                device_id=card.device_id, kind=kind, card=card, points=[],
                profile="pulse_iv" if kind == DatasetKind.PULSE else "static",
                options={"force_refresh": True},
            ))
            if not result.success:
                raise ValueError(f"Rebuilt {kind.value} simulation failed: {result.message}")
            points[kind.value] = len(result.records)
        checkpoint = run_dir / "checkpoints" / "resume_rebuilt_card.json"
        self.save_checkpoint(card, checkpoint)
        rebuilt_path = latest_state(run_dir)
        rebuilt, rebuilt_card = read_state(rebuilt_path)
        if rebuilt_card.values() != card.values():
            raise ValueError("Rebuilt MeQLab checkpoint values differ from the graph")
        if state.geometry_by_source and rebuilt.geometry_by_source != state.geometry_by_source:
            raise ValueError("Rebuilt geometry/source bindings differ from the checkpoint")
        for profile, expected in expected_switches.items():
            values = parse_lib((rebuilt_path.parent / "profiles" / f"{profile}.server.lib").read_text(
                encoding="utf-8"
            ))
            if any(values.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Rebuilt controller switches differ: {profile}")
        result = {
            "success": True, "project": project, "previous_project": state.project_name,
            "state_file": str(rebuilt_path), "checkpoint_card_preserved": True,
            "controller_switches_preserved": True, "simulated_points": points,
            "view_count": rebuilt.view_count,
        }
        write_json(run_dir / "rebuild_resume_result.json", result)
        if self.audit:
            self.audit.log("mcp.project_rebuilt_for_resume", **result)
        return result

    def restore_project(self, path: Path, *, run_dir: Path | None = None) -> dict[str, Any]:
        """Reopen an existing project and rebuild state from verified local files."""
        path = path.resolve()
        state, card = read_state(path)  # Validate before any server mutation.
        if state.model_implementation != self.config.model_implementation:
            raise ValueError("Checkpoint model implementation differs from MeQLab configuration")
        self._asset_namespace = state.asset_namespace
        self._run_dir = run_dir or path.parent.parent / (
            "restored_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        )
        self._staging = self._run_dir / "meqlab_staging"
        (self._staging / "data").mkdir(parents=True, exist_ok=True)
        (self._staging / "model").mkdir(parents=True, exist_ok=True)
        client = self._ensure_client()
        client.device_id = card.device_id
        if self.config.external_ieps:
            # Set the process-wide external mode in an owned empty workspace
            # before reopening saved views, which can request simulations.
            self.create_session(card.device_id+'_restore_bootstrap', self._run_dir)
            client.device_id = card.device_id
        if "否" in client.call("exist_project", {"project_name": state.project_name}):
            raise ValueError("Saved MeQLab project is missing; re-import its model/data first")
        opened = client.call("open_project", {"project_name": state.project_name})
        self._project = state.project_name
        match = re.search(r"路径：(\S+)", opened)
        if not match or match.group(1).replace('\\', '/').rstrip("/") != state.project_dir:
            raise ValueError("Opened project directory differs from the saved snapshot")
        self._project, self._project_dir = state.project_name, state.project_dir
        listing = client.call("list_available_models")
        match = re.search(
            r"ID:\s*(\d+),[^\n]*[/\\]" + re.escape(state.uploaded_lib_name) + r"\s*(?:\n|$)",
            listing,
        )
        if not match or state.model_source not in _MODEL_SOURCE_NAME_RE.findall(
            client.call("list_model_sources")
        ):
            raise ValueError("Saved model suite/source is missing from the reopened project")
        sources = client.call("list_data_sources")
        for name in {**state.layouts, **state.analysis_sweeps}:
            if not re.search(r"^\s*-\s*" + re.escape(name) + r"\s+\(ID:", sources, re.MULTILINE):
                raise ValueError(f"Saved data source is missing: {name}")
            shutil.copy2(
                path.parent / "data" / f"{name}.pms", self._staging / "data" / f"{name}.pms"
            )
        self._suite_id = int(match.group(1))
        self._model_source, self._uploaded_lib_name = state.model_source, state.uploaded_lib_name
        self._layouts, self._view_fields = state.layouts, state.view_fields
        self._analysis_sweeps, self._geometry = state.analysis_sweeps, state.geometry_um
        self._source_geometry = state.geometry_by_source.copy()
        self._native_installed_sources = set()
        self._native_view_bindings.clear()
        self._active_profile = "static"
        self._global_tree_detached = False
        self._pushed_values, self._sim_cache = {}, {}
        self._baseline_checks.clear()
        self._profile_models, self._native_assets = {}, {}
        self._remember_profile()
        source_names = _MODEL_SOURCE_NAME_RE.findall(client.call("list_model_sources"))
        for profile, context in state.profile_models.items():
            suite = re.search(
                r"ID:\s*(\d+),[^\n]*[/\\]"
                + re.escape(context["uploaded_lib_name"])
                + r"\s*(?:\n|$)",
                listing,
            )
            if not suite or context["model_source"] not in source_names:
                raise ValueError(f"Saved controller profile is missing: {profile}")
            self._profile_models[profile] = {
                **context,
                "suite_id": int(suite.group(1)),
                "pushed_values": {},
            }
        if state.analysis_sweeps:
            # Reopened ModelSources retain simulator page objects from before
            # native page registration. Rebuild only snapshot-owned sources
            # against the freshly installed GPath/RPath definitions.
            client.call("clear_views")
            for context in self._profile_models.values():
                client.call("remove_model_source", {"model_source_name": context["model_source"]})
            for name in {**state.layouts, **state.analysis_sweeps}:
                client.call("remove_data_source", {"data_source_name": name})
                local = self._staging / "data" / f"{name}.pms"
                client.upload_file(local, group_name="data")
                client.call(
                    "load_data",
                    {"data_type": 0, "path": f"data/{local.name}", "data_source_name": name},
                )
            self._install_native_pages()
            for profile, context in self._profile_models.items():
                model_name = "asmhemt1010" + ("_" + profile if profile != "static" else "")
                added = client.call(
                    "add_model_source",
                    {
                        "model_suite_id": context["suite_id"],
                        "simulator": "Nano",
                        "model_name": model_name,
                    },
                )
                if context["model_source"] not in _MODEL_SOURCE_NAME_RE.findall(added):
                    raise ValueError(f"Recreated controller source differs: {profile}")
        for profile in list(self._profile_models):
            self._select_profile(profile, card)
            self._push_bounds(card)
            self._remember_profile()
            for name, spec in card.parameters.items():
                response = client.call(
                    "get_param",
                    {"model_source_name": self._model_source, "param_name": name.lower()},
                )
                value = re.search(r"值：\s*(\S+)", response)
                if not value or not math.isclose(
                    float(value.group(1)), spec.value, rel_tol=1e-9, abs_tol=1e-24
                ):
                    raise ValueError(f"Restored {profile} parameter differs: {name}")
            client.call("save_model", {"model_suite_id": self._suite_id, "path": "profile.lib"})
            values = parse_lib(
                client.download_file(f"{self._project_dir}/user/{self._uploaded_lib_name}").decode(
                    "utf-8"
                )
            )
            if values.get("trapmod") != {"static": 0, "pulse_iv": 2, "dynamic_ron": 3}[profile]:
                raise ValueError(f"Restored controller profile differs: {profile}")
            original_profile = path.parent / "profiles" / f"{profile}.server.lib"
            if not original_profile.exists():
                original_profile = path.parent / "card.server.lib"
            expected_switches = parse_lib(original_profile.read_text(encoding="utf-8"))
            if any(
                values.get(key) != expected_switches.get(key)
                for key in ("trapmod", "shmod", "rgatemod", "rdsmod")
            ):
                raise ValueError(f"Restored controller switches differ: {profile}")
        self._select_profile("static", card)
        self._export_lib(card, self._run_dir / "restored_card.lib")
        views = self.create_views()
        if views["view_count"] != state.view_count:
            raise ValueError("Restored view count differs from the saved snapshot")
        points = {}
        for kind in sorted(
            {
                sweep.kind
                for sweeps in {**self._layouts, **self._analysis_sweeps}.values()
                for sweep in sweeps
            }
        ):
            simulation = self.simulate(
                SimulationRequest(
                    device_id=card.device_id,
                    kind=DatasetKind(kind),
                    card=card,
                    points=[],
                    profile="pulse_iv" if kind == "pulse" else "static",
                )
            )
            if not simulation.success:
                raise ValueError(f"Restored simulation failed: {simulation.message}")
            points[kind] = len(simulation.records)
        result = {
            "success": True,
            "project": self._project,
            "state_file": str(path),
            "parameters_verified": len(card.parameters),
            "simulated_points": points,
            "restore_report": str((self._run_dir / "restore_result.json").resolve()),
            **views,
        }
        write_json(self._run_dir / "restore_result.json", result)
        if self.audit is not None:
            self.audit.log("mcp.project_restore", **result)
        return result

    def _export_lib(self, card: ModelCard, path: Path) -> None:
        validate_card_version(card)
        self._select_profile("static", card)
        dependencies = (("asmhemt_1010.va", "discipline.h", "constants.h")
                        if self.config.model_implementation == "verilog_a" else ())
        for name in dependencies:
            original = (
                self.config.model_source
                if name.endswith(".va")
                else self.config.model_source.parent / name
            )
            shutil.copy2(original, path.parent / name)
        if not self._uploaded_lib_name:
            # No model loaded this session; fall back to the local exporter so
            # the artifact still exists (identical .MODEL grammar).
            path.write_text(
                dump_lib(
                    card,
                    va_path="asmhemt_1010.va",
                    model_implementation=self.config.model_implementation,
                ),
                encoding="utf-8",
            )
            return
        client = self._ensure_client()
        self._sync_params(card)
        client.call("save_model", {"model_suite_id": self._suite_id, "path": "export.lib"})
        native = client.download_file(f"{self._project_dir}/user/{self._uploaded_lib_name}")
        path.with_suffix(".server.lib").write_bytes(native)
        exported_values = parse_lib(native.decode("utf-8", errors="replace"))
        for name, spec in card.parameters.items():
            actual = exported_values.get(name.lower())
            if not isinstance(actual, (int, float)) or not math.isclose(
                actual, spec.value, rel_tol=1e-9, abs_tol=1e-24
            ):
                raise ValueError(f"Server export does not preserve {name}={spec.value}: {actual}")
        # Keep the original server export as audit evidence; make the delivered
        # card self-contained using a relative VA include and all 101.0 defaults.
        path.write_text(
            dump_lib(
                card,
                va_path="asmhemt_1010.va",
                model_implementation=self.config.model_implementation,
                profile_switches={
                    key: exported_values[key] for key in ("trapmod", "shmod", "rgatemod", "rdsmod")
                },
            ),
            encoding="utf-8",
        )

    def close_session(self, *, keep_project_open: bool = False) -> None:
        retain_project = keep_project_open and self.config.keepwarm_after_run
        if self._client is not None:
            unhealthy = getattr(self._client, "unhealthy_reason", None)
            try:
                if unhealthy and self.audit is not None:
                    self.audit.log("mcp.close_project", success=False, skipped=True,
                                   reason="session_marked_unsafe", error=unhealthy)
                if self._project is not None and not retain_project and not unhealthy:
                    self._client.call("close_current_project")
            except Exception as exc:
                if self.audit is not None:
                    self.audit.log("mcp.close_project", success=False, error=str(exc)[-200:])
            try:
                self._client.close(shutdown_server=bool(unhealthy) or not self.config.keepwarm_after_run)
            finally:
                self._client = None

    # -- helpers -----------------------------------------------------------

    def _log_tool(
        self,
        request: SimulationRequest,
        *,
        success: bool,
        points: int = 0,
        elapsed_seconds: float = 0.0,
        error: str | None = None,
    ) -> None:
        if self.audit is None:
            return
        details: dict[str, Any] = {
            "event": "tool.simulate",
            "backend": self.name,
            "device_id": request.device_id,
            "kind": request.kind.value,
            "success": success,
        }
        if points:
            details["points"] = points
        if elapsed_seconds:
            details["elapsed_seconds"] = elapsed_seconds
        if error:
            details["error"] = error
        self.audit.log(details.pop("event"), **details)
