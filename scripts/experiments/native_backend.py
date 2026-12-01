"""Isolated Nano built-in crosscheck for both GaN calibration tasks.

This intentionally small adapter submits native decks without measurement pages.
Every run retains its exact deck, raw output, effective card and cleanup receipt.
"""
from __future__ import annotations

from contextlib import ExitStack
import argparse
import json
import re
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

_CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE_ROOT / part) for part in
                ("", "nano31/src", "shared", "src")]
from gan_hemt_agent.audit import AuditLogger
from gan_hemt_agent.backends.meqlab import MeQLabMCPBackend
from gan_hemt_agent.config import MeqlabConfig
from gan_config.native_model import builtin_model_text
from gan_modeling.dc_agent.native_execution_template import native_execution_template
from gan_modeling.dc_agent.nano_print import read_print
from gan_agent.native_runtime import LocalLinuxRuntime, prepare_native_runtime
from gan_agent.runtime_config import RuntimeConfig, load_runtime_config
from ngspice_backend import CandidateSimulationFailure, NgspiceBackend, _CV_DEFINITION, _NUMERICAL
from task_profile import fixed_parameters, resolve_task
from task_model import model_contract

_AC_REFERENCE_RMS_TOLERANCE = 10 * _NUMERICAL["reltol"]
_AC_REFERENCE_MAX_TOLERANCE = 100 * _NUMERICAL["reltol"]


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    path.chmod(0o600)


def native_ac_convergence_issue(log: str) -> bool:
    # A bare warning is unresolved. Only a complete same-card crosscheck can
    # accept it; legacy finite arrays without that evidence stay ineligible.
    return bool(re.search(r"singular matrix|cannot converge|failed to converge|convergence failure", log, re.I))


def native_explicit_convergence_issue(log: str) -> bool:
    # PEI completion and finite output do not prove a DC/AC analysis converged.
    return bool(re.search(
        r"cannot converge|failed to converge|convergence failure", log, re.I))


def _native_fatal_issue(log: str) -> bool:
    return bool(re.search(
        r"(?im)^\s*(?:!NanoSpice-)?(?:ERROR|FATAL)\b|invalid parameter|timestep too small", log))


def native_view_accepted(folder: Path) -> bool:
    """Apply the same native acceptance to fresh and recursively cached views."""
    folder = Path(folder)
    log = (folder / "output.log").read_text(errors="replace")
    if _native_fatal_issue(log) or native_explicit_convergence_issue(log):
        return False
    inputs = json.loads((folder / "input.json").read_text())
    view = inputs["view"]
    path = folder / "predictions.npy"
    if not path.is_file():
        return False
    matrix = np.load(path, allow_pickle=False)
    expected = np.asarray(view["rows"], dtype=float)
    if (matrix.shape != expected.shape or not np.isfinite(matrix).all()
            or not np.allclose(matrix[:, 0], expected[:, 0], rtol=5e-7, atol=1e-12)):
        return False
    is_ac = view["family"].startswith("cv_") or view["family"] == "sparameters"
    if not is_ac or not native_ac_convergence_issue(log):
        return True
    receipt_path = folder / "native-validation.json"
    if not receipt_path.is_file():
        return False
    receipt = json.loads(receipt_path.read_text())
    return bool(receipt.get("accepted") and receipt.get("view_id") == view["id"]
                and receipt.get("method") == "complete_same_card_ngspice_crosscheck"
                and receipt.get("normalized_rms_difference", float("inf")) <= _AC_REFERENCE_RMS_TOLERANCE
                and receipt.get("normalized_max_difference", float("inf")) <= _AC_REFERENCE_MAX_TOLERANCE)


class NativeBackend:
    """One owned MeQLab/IEPS instance; Matrix contract matches NgspiceBackend."""

    def __init__(self, run_root: Path, gui_port: int = 19881, engine_port: int = 26500, *,
                 manifest: dict | None = None, runtime_config: RuntimeConfig | None = None,
                 reference_root: Path | None = None):
        self.root = Path(run_root)
        self.runtime_config = runtime_config or load_runtime_config()
        self.manifest = manifest
        self.reference_root = Path(reference_root) if reference_root is not None else self.root
        self._warning_reference = None
        self.fixed_parameters = fixed_parameters(manifest)
        self.last_parameter_changes: dict = {}
        self.task = self.root / ("native-crosscheck-" + time.strftime("%Y%m%d-%H%M%S"))
        self.gui_port, self.engine_port = gui_port, engine_port
        self.stack = ExitStack()
        self.backend = None
        self.counter = 0
        catalog = json.loads((_CODE_ROOT / "shared/gan_config/data/model_parameters.json").read_text())["parameters"]
        self.defaults = {row["name"]: float(row["default"]) for row in catalog}
        self.instance_names = {row["name"] for row in catalog if row["scope"] == "instance"}

    def __enter__(self) -> "NativeBackend":
        runtime = self.task / "runtime"
        config_data = prepare_native_runtime(runtime, self.runtime_config,
                                            self.gui_port, self.engine_port)
        _json(self.task / "backend.json", config_data)
        config = MeqlabConfig.model_validate(config_data)
        try:
            self.stack.enter_context(LocalLinuxRuntime(
                config, self.runtime_config.meqlab_home, self.task / "owned-runtime"))
            # The GUI userdir lives beside owned-runtime, so the engine's
            # shutdown scope cannot find it. Reuse its actual launcher's scope.
            self.stack.callback(self._release_gui, runtime)
            self.backend = MeQLabMCPBackend(config, audit=AuditLogger(self.task / "audit.jsonl"))
            session = self.task / "session"
            session.mkdir()
            self.backend._run_dir = session
            self.stack.callback(self.backend.close_session)
            health = self.backend.health_check()
            _json(self.task / "health.json", health)
            if not health["ok"]:
                raise RuntimeError(health)
            self.backend.create_session("case1direct", session)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def __exit__(self, kind, error, traceback) -> None:
        if isinstance(error, SystemExit) and self.backend is not None:
            client = self.backend._client
            if client is not None:
                # Skip a new close-project RPC during the owned worker's shutdown.
                client.unhealthy_reason = "case1_owned_worker_interrupted"
        self.stack.__exit__(kind, error, traceback)

    def _release_gui(self, runtime: Path) -> None:
        result = subprocess.run(
            [sys.executable, str(_CODE_ROOT / "scripts/dc_agent/nano31_powereda/remote_engine.py"), "release-gui",
             "--root", str(runtime), "--phase", ".", "--meqlab-port", str(self.gui_port)],
            check=True, capture_output=True, text=True, timeout=50,
        )
        receipt = json.loads(result.stdout)
        _json(runtime / "gui-release.json", receipt)
        if receipt.get("state") != "released":
            raise RuntimeError(f"Native GUI release was not confirmed: {runtime}")

    def _header(self, card: dict[str, float], device: dict) -> tuple[list[str], str]:
        extras = sorted(self.instance_names - {"W", "L", "NF"})
        geometry = " ".join(f"{name.lower()}={card[name]:.17g}" for name in ["W", "L", "NF", *extras])
        # W/L/NF belong on the actual device; duplicate model-scope values are ignored by Nano.
        model = {name: value for name, value in card.items() if name not in self.instance_names}
        return ["* Case1 independent native Nano ASM101 crosscheck",
                builtin_model_text(model, geometry=geometry, instance_parameters=extras),
                ".option post=2 numdgt=15 ingold=2 pei_gen_output=1 spice_output=1",
                f".temp {device['temperature_C']:.17g}"], geometry

    def _run(self, folder: Path, lines: list[str], analysis: str, columns: list[str]) -> np.ndarray:
        (folder / "native.sp").write_text("\n".join(lines + [".end", ""]))
        template = folder / "execute.ini"
        template.write_text(native_execution_template(folder, folder / "native.sp", folder / "execution.xml"))
        result = self.backend._ensure_client().call("build_filter_by_template", {"filter_template_path": str(template)})
        (folder / "mcp_response.txt").write_text(str(result))
        receipt = {entry.attrib["key"]: entry.text for entry in ET.parse(folder / "execution.xml").getroot().findall("entry")}
        if receipt.get("completed") != "true" or receipt.get("resources_released") != "true":
            raise RuntimeError(f"Native execution incomplete: {receipt}")
        log = (folder / "output.log").read_text(errors="replace")
        if _native_fatal_issue(log):
            raise RuntimeError(f"Native simulator rejected the deck at {folder}: {log[-3000:]}")
        if native_explicit_convergence_issue(log):
            raise CandidateSimulationFailure(f"Native {analysis} analysis did not converge; see {folder / 'output.log'}")
        # Singular warnings are resolved after the full view is reconstructed,
        # against independent same-card evidence. Explicit failure never reaches it.
        return read_print(folder, analysis, columns)

    def _dc(self, card: dict[str, float], view: dict, folder: Path) -> np.ndarray:
        simulation = view["simulation"]
        lines, geometry = self._header(card, simulation["device"])
        lines.append("Vsw sweep 0 0")
        columns = []
        response = [column for column in view["columns"] if column["role"] == "response"]
        for index, column in enumerate(response):
            bias = float(column["parameter_value_raw"])
            if simulation["axis"]["name"].lower() == "vgs":
                lines += [f"Eg{index} gb{index} 0 sweep 0 1", f"Vg{index} g{index} gb{index} 0",
                          f"Vd{index} d{index} 0 {bias:.17g}"]
            else:
                lines += [f"Ed{index} db{index} 0 sweep 0 1", f"Vd{index} d{index} db{index} 0",
                          f"Vg{index} g{index} 0 {bias:.17g}"]
            lines.append(f"X{index} d{index} g{index} 0 0 gan_nested {geometry}")
            columns += [f"i(vd{index})", f"i(vg{index})"]
        axis = np.asarray(view["rows"], dtype=float)[:, 0]
        # Continue from zero to the first measured point; discard only warm-up rows.
        warmup = np.linspace(0., axis[0], 101)[:-1] if axis[0] != 0. else np.array([])
        sweep = np.r_[warmup, axis]
        lines += [f".dc Vsw poi {len(sweep)} " + " ".join(f"{x:.17g}" for x in sweep),
                  ".print dc " + " ".join(columns)]
        raw = self._run(folder, lines, "dc", columns)
        if raw.shape[0] != len(sweep) or not np.allclose(raw[:, 0], sweep, rtol=1e-10, atol=1e-12):
            raise ValueError("Native DC axis differs from requested initialization and measurement points")
        raw = raw[len(warmup):]
        matrix = np.full_like(np.asarray(view["rows"], dtype=float), np.nan)
        matrix[:, 0] = axis
        for index, column in enumerate(response):
            current = 2 if column["name"].lower() == "ig" else 1
            matrix[:, column["index"]] = -raw[:, 2 * index + current]
        return matrix

    def _ac(self, card: dict[str, float], view: dict, folder: Path) -> np.ndarray:
        simulation = view["simulation"]
        lines, geometry = self._header(card, simulation["device"])
        is_cv = view["family"].startswith("cv_")
        matrix = np.full_like(np.asarray(view["rows"], dtype=float), np.nan)
        matrix[:, 0] = np.asarray(view["rows"], dtype=float)[:, 0]
        if is_cv:
            frequencies = np.asarray([NgspiceBackend._cv_frequency(view)])
            biases = [(float(vds), float(simulation["cv"]["Vgs_V"])) for vds in matrix[:, 0]]
        else:
            frequencies = matrix[:, 0]
            conditions = simulation["conditions_raw_numeric"]
            biases = [(float(conditions["vds"]), float(conditions["vgs"]))]
        columns = []
        for index, (vds, vgs) in enumerate(biases):
            for excitation in (0, 1):
                label = f"a{index}_{excitation}"
                if is_cv:
                    # Match ordinary MOSFET CV in installed pei.xml, including
                    # the fixed fourth terminal and the voltage-source polarity.
                    lines += [f"Eg{label} gb{label} 0 cv_bias 0 {vgs:.17g}",
                              f"Vg0{label} gb{label} g{label} dc=0 ac=0",
                              f"Ed{label} db{label} 0 cv_bias 0 {vds:.17g}",
                              f"Vd0{label} db{label} d{label} dc=0 ac={excitation}",
                              f"Vs0{label} 0 s{label} dc=0 ac={1-excitation}",
                              f"X{label} d{label} g{label} s{label} 0 gan_nested {geometry}"]
                else:
                    lines += [f"Vg{label} g{label} 0 dc={vgs:.17g} ac={1-excitation}",
                              f"Vd{label} d{label} 0 dc={vds:.17g} ac={excitation}",
                              f"X{label} d{label} g{label} 0 0 gan_nested {geometry}"]
                sense = "0" if is_cv else ""
                for port in ("g", "d"):
                    columns += [f"ir(v{port}{sense}{label})", f"ii(v{port}{sense}{label})"]
        if is_cv:
            # 从零偏压连续到目标DC工作点；AC激励、终值和读出协议保持不变。
            lines += ["Vcvbias cv_bias 0 dc=1 ac=0", ".dc Vcvbias 0 1 0.01"]
        else:
            lines += ["Vprobe unused 0 0", ".dc Vprobe 0 0 1"]
        lines += [f".ac poi {len(frequencies)} " + " ".join(f"{x:.17g}" for x in frequencies),
                  ".print ac " + " ".join(columns)]
        raw = self._run(folder, lines, "ac", columns)
        if raw.shape[0] != len(frequencies) or not np.allclose(raw[:, 0], frequencies, rtol=1e-10):
            raise ValueError("Native AC frequencies differ from requested points")
        for index in range(len(biases)):
            current = raw[:, 1+8*index:1+8*(index+1)]
            current = current[:, 0::2] + 1j*current[:, 1::2]
            if is_cv:
                omega = 2*np.pi*frequencies[0]
                caps = {"cv_cgd": current[0, 2].imag/omega,
                        "cv_cgs": current[0, 0].imag/omega,
                        "cv_cds": current[0, 1].imag/omega}
                matrix[index, 1] = caps[view["family"]]
            else:
                y = -current.reshape(len(frequencies), 2, 2).transpose(0, 2, 1)
                ports = NgspiceBackend._s_ports(view)
                if ports == ["d", "g"]:
                    y = y[:, ::-1, ::-1]
                elif ports != ["g", "d"]:
                    raise ValueError(f"Unsupported S port order: {ports}")
                z0 = NgspiceBackend._s_impedance(view)
                identity = np.eye(2)[None, :, :]
                scattering = np.linalg.solve((identity + z0*y).transpose(0, 2, 1),
                    (identity - z0*y).transpose(0, 2, 1)).transpose(0, 2, 1)
                for name, (real_column, imaginary_column) in simulation["sparameters"]["complex_column_pairs"].items():
                    i, j = int(name[1])-1, int(name[2])-1
                    matrix[:, real_column] = scattering[:, i, j].real
                    matrix[:, imaginary_column] = scattering[:, i, j].imag
        return matrix

    def _pulse(self, card: dict[str, float], view: dict, folder: Path) -> np.ndarray:
        simulation = view["simulation"]
        lines, geometry = self._header(card, simulation["device"])
        protocol = simulation["pulse_protocol"]
        pulse_names = ("initial_V", "pulsed_V", "delay_s", "first_edge_s", "second_edge_s", "pulse_width_s", "period_s")
        waveform = " ".join(f"{float(protocol[name]):.17g}" for name in pulse_names)
        times = np.asarray(view["rows"], dtype=float)[:, 0]
        stop = max(float(protocol["stop_s"]), float(times[-1]))
        step = float(protocol["output_step_s"])
        lines += [f"Vd0 d0 0 dc={protocol['initial_V']:.17g} PULSE({waveform})",
                  f"Vg0 g0 0 {protocol['gate_V']:.17g}", f"X0 d0 g0 0 0 gan_nested {geometry}",
                  f".option delmax={step*.1:.17g}", f".tran {step:.17g} {stop:.17g}",
                  ".print tran i(Vd0) v(d0) v(g0)"]
        raw = self._run(folder, lines, "tran", ["i(vd0)", "v(d0)", "v(g0)"])
        if times[0] < raw[0, 0]-1e-15 or times[-1] > raw[-1, 0]+1e-15:
            raise ValueError("Native transient does not cover requested time grid")
        predicted = {"id": -np.interp(times, raw[:, 0], raw[:, 1]),
                     "vdq": np.interp(times, raw[:, 0], raw[:, 2]),
                     "vgq": np.interp(times, raw[:, 0], raw[:, 3])}
        matrix = np.full_like(np.asarray(view["rows"], dtype=float), np.nan)
        matrix[:, 0] = times
        for column in view["columns"]:
            if column["role"] != "axis":
                matrix[:, column["index"]] = predicted[column["name"].lower()]
        return matrix

    def _warning_reference_matrix(self, values: dict[str, float], view: dict) -> np.ndarray:
        extension = view["simulation"].get("circuit_extension")
        reference_values = {**values, **(extension["inductances_H"] if extension else {})}
        if self._warning_reference is None:
            evaluator_class = NgspiceBackend
            if extension:
                from case2_series import SeriesInductanceNgspice
                evaluator_class = SeriesInductanceNgspice
            self._warning_reference = evaluator_class(
                self.reference_root, workers=1, manifest=self.manifest,
                runtime_config=self.runtime_config)
        evaluator = self._warning_reference
        remaining = self.backend.native_seconds_remaining() if self.backend.native_seconds_remaining else None
        if remaining is not None:
            evaluator.deadline = time.monotonic() + max(0., remaining)
        # Existing full/partial same-card responses take precedence over a new
        # simulator call. Construction above verifies the task implementation.
        state_path = self.reference_root / "state.json"
        if state_path.is_file():
            candidates = json.loads(state_path.read_text()).get("candidates", {})
            for candidate in reversed(list(candidates.values())):
                if (candidate.get("backend") != "ngspice"
                        or candidate.get("parameters") != reference_values
                        or candidate.get("model", {"kind": "asm101"}) != model_contract(self.manifest)
                        or candidate.get("protocol") != _CV_DEFINITION):
                    continue
                source = candidate.get("responses_path")
                if not source or not Path(source).is_file():
                    continue
                with np.load(source, allow_pickle=False) as saved:
                    if view["id"] not in saved:
                        continue
                    arrays = {view["id"]: saved[view["id"]].copy()}
                evaluator.seed_cache(reference_values, [view], arrays, source=source)
                break
        return evaluator.evaluate(reference_values, [view])[view["id"]]

    def _validate_warning(self, values: dict[str, float], view: dict,
                          folder: Path, matrix: np.ndarray) -> None:
        log = (folder / "output.log").read_text(errors="replace")
        is_ac = view["family"].startswith("cv_") or view["family"] == "sparameters"
        if not is_ac or not native_ac_convergence_issue(log):
            return
        reference = self._warning_reference_matrix(values, view)
        if (reference.shape != matrix.shape or not np.isfinite(reference).all()
                or not np.allclose(reference[:, 0], matrix[:, 0], rtol=5e-7, atol=1e-12)):
            raise CandidateSimulationFailure("Native warning cannot be resolved against a different response grid")
        columns = [column["index"] for column in view["columns"] if column["role"] == "response"]
        delta = matrix[:, columns] - reference[:, columns]
        scale = float(np.max(np.abs(reference[:, columns])))
        if scale:
            rms = float(np.sqrt(np.mean(delta ** 2)) / scale)
            maximum = float(np.max(np.abs(delta)) / scale)
        else:
            rms = maximum = 0. if np.all(delta == 0.) else float("inf")
        accepted = rms <= _AC_REFERENCE_RMS_TOLERANCE and maximum <= _AC_REFERENCE_MAX_TOLERANCE
        receipt = {
            "view_id": view["id"], "method": "complete_same_card_ngspice_crosscheck",
            "singular_warning": True, "explicit_convergence_failure": False,
            "response_shape": list(matrix.shape), "complete_finite_grid": True,
            "normalized_rms_difference": rms if np.isfinite(rms) else None,
            "normalized_max_difference": maximum if np.isfinite(maximum) else None,
            "rms_tolerance": _AC_REFERENCE_RMS_TOLERANCE,
            "max_tolerance": _AC_REFERENCE_MAX_TOLERANCE,
            "tolerance_basis": "10/100 times configured ngspice relative solver tolerance",
            "reference_evaluation_dir": str(self._warning_reference.last_evaluation_dir),
            "accepted": accepted,
        }
        _json(folder / "native-validation.json", receipt)
        if not accepted:
            raise CandidateSimulationFailure(
                f"Native AC warning remains unresolved by same-card crosscheck; see {folder / 'native-validation.json'}")

    def evaluate(self, parameters: dict[str, float], views: list[dict]) -> dict[str, np.ndarray]:
        if self.backend is None:
            raise RuntimeError("NativeBackend must be used as a context manager")
        unknown = parameters.keys() - self.defaults.keys()
        if unknown:
            raise ValueError(f"Unknown model parameters: {sorted(unknown)}")
        values = dict(self.defaults)
        values.update({name: float(value) for name, value in parameters.items()})
        self.last_parameter_changes = {
            name: {"supplied_or_default": values[name], "effective": value}
            for name, value in self.fixed_parameters.items()
            if name in values and values[name] != value}
        values.update(self.fixed_parameters)
        if not np.isfinite(list(values.values())).all():
            raise ValueError("Nonfinite model parameters")
        output = {}
        for view in views:
            simulation = view["simulation"]
            device = simulation["device"]
            card = dict(values, **simulation["model_flags"])
            card.update(W=device["width_per_finger_m"], L=device["length_m"], NF=device["fingers"])
            self.counter += 1
            folder = self.task / f"{view['family']}-{self.counter:03d}"
            folder.mkdir()
            inputs = {"parameters": card, "view": view,
                      "task_control_changes": self.last_parameter_changes}
            if view["family"].startswith("cv_"):
                inputs["cv_definition"] = _CV_DEFINITION
            _json(folder / "input.json", inputs)
            if view["family"] in {"id_vg", "id_vd", "ig_vg"}:
                matrix = self._dc(card, view, folder)
            elif view["family"].startswith("cv_") or view["family"] == "sparameters":
                matrix = self._ac(card, view, folder)
            elif view["family"] == "pulse":
                matrix = self._pulse(card, view, folder)
            else:
                raise NotImplementedError(view["family"])
            expected = np.asarray(view["rows"], dtype=float)
            if (matrix.shape != expected.shape or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[:, 0], expected[:, 0], rtol=5e-7, atol=1e-12)):
                raise CandidateSimulationFailure("Native result has an incomplete response grid")
            self._validate_warning(values, view, folder, matrix)
            np.save(folder / "predictions.npy", matrix)
            output[view["id"]] = matrix
        return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--representative", action="store_true")
    parser.add_argument("--case", choices=("case1", "case2"))
    parser.add_argument("--runtime-config", type=Path)
    args = parser.parse_args()
    saved = json.loads(args.card.read_text())
    parameters = saved.get("parameters", saved)
    manifest = resolve_task(json.loads((args.run_root / "input/manifest.json").read_text()), case=args.case)
    def nominal(view: dict) -> bool:
        device = view["simulation"]["device"]
        return (device["temperature_C"] == 25 and device["fingers"] == 6
                and device["length_m"] == 2.5e-7)
    available = manifest["views"]
    if not available:
        raise ValueError("The task manifest contains no views")
    preferred = next((v for v in available if v["family"] == "id_vg"
                      and v["auxiliary"] and nominal(v)), None)
    views = [preferred or next((v for v in available if v["family"] == "id_vg"), available[0])]
    if args.representative:
        for family in dict.fromkeys(v["family"] for v in available):
            if family == views[0]["family"]:
                continue
            candidates = [v for v in available if v["family"] == family]
            views.append(next((v for v in candidates if v["scored"] and nominal(v)), candidates[0]))
    runtime_config = load_runtime_config(args.runtime_config)
    evaluator = NgspiceBackend(args.run_root, manifest=manifest, runtime_config=runtime_config)
    reference = evaluator.evaluate(parameters, views)
    effective_card = {**evaluator.defaults, **parameters, **evaluator.fixed_parameters}
    with NativeBackend(args.run_root, manifest=manifest, runtime_config=runtime_config,
                      reference_root=args.run_root) as native:
        print("native_task", native.task, flush=True)
        _json(native.task / "input-card.json", saved)
        _json(native.task / "card-snapshot.json", effective_card)
        _json(native.task / "task-control-changes.json", evaluator.last_parameter_changes)
        comparisons = []
        for index, view in enumerate(views):
            prediction = native.evaluate(parameters, [view])[view["id"]]
            expected = reference[view["id"]]
            delta = prediction[:, 1:] - expected[:, 1:]
            scale = np.maximum(np.max(np.abs(expected[:, 1:]), axis=0), 1e-30)
            comparison = {"view": view["id"], "family": view["family"],
                "points": len(prediction), "curves": delta.shape[1],
                "native_model": "Nano builtin asm_gan VERSION=101.0",
                "reference_model": "ngspice OSDI ASM-HEMT 101.0.0",
                "max_absolute_difference_by_column": np.max(np.abs(delta), axis=0).tolist(),
                "curve_normalized_rms_difference": (np.sqrt(np.mean(delta**2, axis=0)) / scale).tolist(),
                "curve_normalized_max_difference": (np.max(np.abs(delta), axis=0) / scale).tolist()}
            comparisons.append(comparison)
            _json(native.task / "comparison.json", comparisons)
            np.savez(native.task / f"comparison-{index:02d}.npz", native=prediction, ngspice=expected)
            print(json.dumps(comparison, ensure_ascii=False), flush=True)
    print("owned_runtime_released", native.task / "owned-runtime/stop.json", flush=True)




# Keep imports from previously published task entry points compatible.
Case1Backend = NativeBackend

if __name__ == "__main__":
    main()
