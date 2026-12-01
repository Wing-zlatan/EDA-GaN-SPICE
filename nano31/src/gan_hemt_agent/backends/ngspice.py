from __future__ import annotations

import csv
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from gan_hemt_agent.audit import AuditLogger
from gan_hemt_agent.backends.base import ModelingBackend
from gan_hemt_agent.backends.ngspice_runtime import SimulatorLaunchError, validate_native_output
from gan_hemt_agent.capabilities import inspect_model_capabilities
from gan_hemt_agent.conditions import GEOMETRY_FIELDS, geometry_key, resolve_geometry
from gan_hemt_agent.controller_profiles import controller_switches
from gan_hemt_agent.model_baseline import validate_card_version
from gan_hemt_agent.models import DatasetKind, ModelCard, SimulationRequest, SimulationResult
from gan_hemt_agent.simulation_protocol import time_windows

_CV_OP_COLUMNS = (
    "cgs",
    "cgd",
    "cggi",
    "cgsi",
    "cgdi",
    "cgbi",
    "cddi",
    "cdgi",
    "cdsi",
    "cdbi",
    "cssi",
    "csgi",
    "csdi",
    "csbi",
    "cbbi",
    "cbsi",
    "cbdi",
    "cbgi",
)
_ASMHEMT_DEFAULT_WIDTH = 200.0e-6
_ASMHEMT_DEFAULT_FINGERS = 1.0


def _console_options() -> dict[str, Any]:
    # A hidden Python worker does not automatically hide console executables.
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


class NgspiceBackend(ModelingBackend):
    name = "ngspice"

    def __init__(
        self,
        executable: Path,
        osdi_path: Path,
        timeout_seconds: int = 60,
        audit: AuditLogger | None = None,
        *,
        pulse_waveform: str = "pwl",
        regularized_pulse_source: bool = False,
        allow_pulse_retry: bool = True,
        pulse_max_step: float | None = None,
        keep_work_files: bool = False,
        normalize_cache_options: bool = False,
    ):
        if pulse_waveform not in {"pwl", "pulse"}:
            raise ValueError("pulse_waveform must be 'pwl' or 'pulse'")
        if pulse_max_step is not None and (
            not np.isfinite(pulse_max_step) or pulse_max_step <= 0
        ):
            raise ValueError("pulse_max_step must be finite and positive")
        self.executable = executable
        self.osdi_path = osdi_path
        self.timeout_seconds = timeout_seconds
        self.audit = audit
        self.pulse_waveform = pulse_waveform
        self.regularized_pulse_source = regularized_pulse_source
        self.allow_pulse_retry = allow_pulse_retry
        self.pulse_max_step = pulse_max_step
        self.keep_work_files = keep_work_files
        self.normalize_cache_options = normalize_cache_options
        self.native_call_guard = None
        self.native_call_count = 0
        self.native_seconds_remaining = None
        self._owned_workspaces: set[Path] = set()
        self._copied_model: Path | None = None
        self.last_failures = deque(maxlen=32)
        self.session_id: str | None = None
        self.run_dir: Path | None = None
        self._health_cache: dict[str, Any] | None = None
        self._simulation_cache: dict[str, SimulationResult] = {}
        self._simulation_geometry: dict = resolve_geometry({})

    def _instance_geometry(self) -> str:
        geo = self._simulation_geometry
        return f"w={geo['w_um'] * 1e-6:.15g} l={geo['l_um'] * 1e-6:.15g} nf={geo['nf']}"

    def health_check(self) -> dict[str, Any]:
        if self._health_cache is not None:
            return self._health_cache
        result: dict[str, Any] = {
            "ok": False,
            "backend": self.name,
            "executable": str(self.executable),
            "osdi": str(self.osdi_path),
            "executable_exists": self.executable.exists(),
            "osdi_exists": self.osdi_path.exists(),
        }
        if not result["executable_exists"] or not result["osdi_exists"]:
            return result
        if self.osdi_path.name == "asmhemt_1010.osdi":
            capabilities = inspect_model_capabilities(
                self.osdi_path.parent / "asmhemt.va", self.osdi_path
            )
            result["model_version"] = capabilities.get("model_version")
            result["build_receipt_verified"] = capabilities.get("build_receipt_verified", False)
            if not capabilities.get("ok"):
                result["reason"] = "ASM-HEMT source/OSDI build receipt verification failed"
                return result
        completed = self._run_native(
            [str(self.executable), "--version"],
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
            **_console_options(),
        )
        version_lines = (completed.stdout + "\n" + completed.stderr).splitlines()
        result["version"] = next(
            (line.strip("* ") for line in version_lines if "ngspice-" in line.lower()),
            "unknown",
        )
        result["ok"] = completed.returncode == 0
        self._health_cache = result
        return result

    def create_session(self, device_id: str, run_dir: Path) -> str:
        if self.normalize_cache_options:
            self._simulation_cache.clear()
        self.session_id = f"ngspice-{device_id}-{uuid.uuid4().hex[:8]}"
        self.run_dir = (run_dir / "ngspice").resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._prepare_model_copy()
        self._log("tool.create_session", device_id=device_id, session_id=self.session_id)
        return self.session_id

    def catalog_datasets(
        self, device_id: str, device_dir: Path | None = None
    ) -> list[dict[str, Any]]:
        self._log("tool.catalog_datasets", device_id=device_id)
        return [
            {"kind": DatasetKind.DC_TRANSFER, "device_id": device_id},
            {"kind": DatasetKind.DC_OUTPUT, "device_id": device_id},
            {"kind": DatasetKind.CV, "device_id": device_id},
            {"kind": DatasetKind.PULSE, "device_id": device_id},
            {"kind": DatasetKind.SPARAM, "device_id": device_id},
        ]

    def load_card(self, card: ModelCard) -> None:
        from gan_hemt_agent.extraction.rth_guard import validate_rth0_card
        validate_rth0_card(card)
        validate_card_version(card)
        self._log("tool.load_card", device_id=card.device_id, model=card.model_version)

    def _cache_key(self, request: SimulationRequest) -> str:
        # Normalize only a literal false flag. Keep every other field, ordering,
        # and the separate force-refresh identity exactly as before.
        if self.normalize_cache_options and request.options.get("force_refresh") is False:
            request = request.model_copy(update={"options": {
                k: v for k, v in request.options.items() if k != "force_refresh"}})
        return hashlib.sha256(request.model_dump_json().encode("utf-8")).hexdigest()

    def simulate(self, request: SimulationRequest) -> SimulationResult:
        from gan_hemt_agent.extraction.rth_guard import validate_rth0_card
        validate_rth0_card(request.card)
        started = time.perf_counter()
        card_error = self._validate_card(request.card)
        if card_error:
            self._log(
                "tool.simulate_rejected",
                device_id=request.device_id,
                kind=request.kind,
                error=card_error,
            )
            return SimulationResult(success=False, kind=request.kind, message=card_error)
        cache_key = self._cache_key(request)
        cached = self._simulation_cache.get(cache_key)
        if cached is not None and not request.options.get("force_refresh"):
            self._log(
                "tool.simulate_cache_hit",
                device_id=request.device_id,
                kind=request.kind,
                points=len(cached.records),
            )
            return cached.model_copy(deep=True, update={'cache_hit': True})
        if not self.health_check()["ok"]:
            return SimulationResult(
                success=False, kind=request.kind, message="ngspice or ASMHEMT OSDI is unavailable"
            )
        if self.run_dir is None:
            self.run_dir = Path(tempfile.mkdtemp(prefix="gan-hemt-ngspice-"))
            self._prepare_model_copy()

        try:
            if not request.options.get("_geometry_bound") and any(
                geometry_key(row) for row in request.points
            ):
                groups = {}
                for row in request.points:
                    groups.setdefault(geometry_key(row), []).append(row)
                records = []
                all_geometry_cached = True
                for points in groups.values():
                    geo = resolve_geometry({key: points[0][key] for key in GEOMETRY_FIELDS
                                            if key in points[0]})
                    response = self.simulate(request.model_copy(update={
                        "points": points, "options": {**request.options, "_geometry_bound": True,
                            **geo, "width": geo["w_um"] * 1e-6,
                            "length": geo["l_um"] * 1e-6, "fingers": geo["nf"]},
                    }))
                    if not response.success:
                        return response
                    all_geometry_cached = all_geometry_cached and response.cache_hit
                    records.extend({**row, **geo} for row in response.records)
                combined = SimulationResult(success=True, kind=request.kind, records=records,
                                            elapsed_seconds=time.perf_counter()-started,
                                            cache_hit=all_geometry_cached)
                self._simulation_cache[cache_key] = combined.model_copy(deep=True)
                return combined
            self._simulation_geometry = resolve_geometry({
                "w_um": request.options.get("w_um", request.options.get("width", 200e-6) * 1e6),
                "l_um": request.options.get("l_um", request.options.get("length", 0.25e-6) * 1e6),
                "nf": request.options.get("nf", request.options.get("fingers", 1)),
            })
            if request.kind == DatasetKind.DC_TRANSFER:
                records = self._simulate_dc_transfer(request)
            elif request.kind == DatasetKind.DC_OUTPUT:
                records = self._simulate_dc_output(request)
            elif request.kind == DatasetKind.SPARAM:
                records = self._simulate_sparam(request)
            elif request.kind == DatasetKind.CV:
                records = self._simulate_cv(request)
            elif request.kind == DatasetKind.PULSE:
                records = self._simulate_pulse(request)
            else:
                return SimulationResult(
                    success=False, kind=request.kind, message="unsupported analysis"
                )
            if not records:
                raise RuntimeError(f"ngspice produced no {request.kind.value} records")
            for row in records:
                for name, value in row.items():
                    if isinstance(value, (int, float, np.integer, np.floating)) and not np.isfinite(
                        value
                    ):
                        raise RuntimeError(
                            f"ngspice produced non-finite {request.kind.value} value: {name}={value}"
                        )
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
            self._log(
                "tool.simulate", device_id=request.device_id, success=False, error=str(exc)[-2000:]
            )
            return SimulationResult(success=False, kind=request.kind, message=str(exc)[-2000:])

        elapsed = time.perf_counter() - started
        self._log(
            "tool.simulate",
            device_id=request.device_id,
            kind=request.kind,
            points=len(records),
            elapsed_seconds=elapsed,
        )
        result = SimulationResult(
            success=True, kind=request.kind, records=records, elapsed_seconds=elapsed
        )
        self._simulation_cache[cache_key] = result.model_copy(deep=True)
        return result

    def _simulate_dc_transfer(self, request: SimulationRequest) -> list[dict[str, float]]:
        grouped: dict[tuple[str, float, float], list[dict[str, float]]] = {}
        for point in request.points:
            key = (
                str(point.get("dataset_id", "dc_transfer")),
                float(point["vds"]),
                float(point.get("temperature", request.temperature)),
            )
            grouped.setdefault(key, []).append(point)
        records: list[dict[str, float]] = []
        for index, ((dataset_id, vds, temperature), points) in enumerate(sorted(grouped.items())):
            points = sorted(points, key=lambda row: row["vgs"])
            if len(points) < 2:
                raise ValueError("DC sweep requires at least two VGS points")
            step = points[1]["vgs"] - points[0]["vgs"]
            records.extend(self._analysis(
                f"sim_{index:04d}",
                self._render_dc_netlist(
                    request.card, vds, points[0]["vgs"], points[-1]["vgs"], step, temperature
                ),
                lambda path: self._parse_wrdata(path, dataset_id, vds, temperature),
            ))
        return records

    def _simulate_dc_output(self, request: SimulationRequest) -> list[dict[str, float]]:
        grouped: dict[tuple[str, float, float], list[dict[str, float]]] = {}
        for point in request.points:
            key = (
                str(point.get("dataset_id", "dc_output")),
                float(point["vgs"]),
                float(point.get("temperature", request.temperature)),
            )
            grouped.setdefault(key, []).append(point)
        records: list[dict[str, float]] = []
        for index, ((dataset_id, vgs, temperature), points) in enumerate(sorted(grouped.items())):
            points = sorted(points, key=lambda row: row["vds"])
            # Low-VDS stage selection can legitimately retain one bias per curve.
            # A zero-span DC sweep solves that point without adding training data.
            step = float(points[1]["vds"] - points[0]["vds"]) if len(points) > 1 else 1.0
            records.extend(self._analysis(
                f"out_{index:04d}",
                self._render_output_netlist(
                    request.card, vgs, points[0]["vds"], points[-1]["vds"], step, temperature
                ),
                lambda path: self._parse_output(path, dataset_id, vgs, temperature),
            ))
        return records

    def _admittance(self, card, vgs, vds, temperature, frequencies, *, width=200e-6, fingers=1.0):
        return self._analysis(
            "ac_ports",
            self._render_sp_netlist(
                card, vgs, vds, temperature, np.asarray(frequencies), width=width, fingers=fingers
            ),
            lambda path: self._read_admittance(path, frequencies),
        )

    @staticmethod
    def _read_admittance(result, frequencies):
        outputs = []
        for line in result.read_text().splitlines():
            try:
                row = [float(value) for value in line.split()]
            except ValueError:
                continue
            if len(row) != 9 or not all(np.isfinite(row)):
                raise ValueError("Incomplete independent AC port response")
            currents = [complex(row[i], row[i + 1]) for i in (1, 3, 5, 7)]
            y = -np.array([[currents[0], currents[2]], [currents[1], currents[3]]])
            outputs.append((row[0], y))
        if len(outputs) != len(frequencies):
            raise ValueError("Incomplete independent AC frequency grid")
        return outputs

    def _simulate_sparam(self, request: SimulationRequest) -> list[dict[str, float]]:
        groups = {}
        for point in request.points:
            key = (
                str(point.get("dataset_id", "rf")),
                float(point.get("vgs", 0)),
                float(point.get("vds", 5)),
                float(point.get("temperature", request.temperature)),
            )
            groups.setdefault(key, []).append(point)
        output = []
        z0 = float(request.options.get("z0_ohm", 50))
        for (dataset_id, vgs, vds, temperature), points in groups.items():
            frequencies = sorted({float(point["frequency"]) for point in points})
            ys = self._admittance(request.card, vgs, vds, temperature, frequencies,
                                  width=self._simulation_geometry["w_um"] * 1e-6,
                                  fingers=self._simulation_geometry["nf"])
            by_frequency = {}
            for frequency, y in ys:
                s = np.linalg.solve((np.eye(2) + z0 * y).T, (np.eye(2) - z0 * y).T).T
                by_frequency[frequency] = {
                    f"s{i + 1}{j + 1}_{part}": float(getattr(s[i, j], attr))
                    for i in (0, 1)
                    for j in (0, 1)
                    for part, attr in (("re", "real"), ("im", "imag"))
                }
            for point in points:
                frequency = float(point["frequency"])
                key = min(by_frequency, key=lambda value: abs(value - frequency))
                if not np.isclose(key, frequency, rtol=1e-9):
                    raise ValueError("Wrong independent AC frequency")
                output.append({**point, **by_frequency[key]})
        return output

    def _simulate_cv(self, request: SimulationRequest) -> list[dict[str, float]]:
        output = []
        for point in request.points:
            frequency = float(point.get("frequency", 1e4))
            vgs, vds = float(point["vgs"]), float(point.get("vds", 0))
            temperature = float(point.get("temperature", request.temperature))
            ((_, y),) = self._admittance(
                request.card,
                vgs,
                vds,
                temperature,
                [frequency],
                width=float(request.options.get("width", _ASMHEMT_DEFAULT_WIDTH)),
                fingers=float(request.options.get("fingers", _ASMHEMT_DEFAULT_FINGERS)),
            )
            omega = 2 * np.pi * frequency
            caps = {
                "cgd": float(-y[0, 1].imag / omega),
                "cgs": float((y[0, 0] + y[0, 1]).imag / omega),
                "cds": float((y[1, 1] + y[0, 1]).imag / omega),
            }
            row = {
                key: value
                for key, value in point.items()
                if key not in {*_CV_OP_COLUMNS, "cds_overlap", "cgg"}
            }
            output.append(
                {
                    **row,
                    **caps,
                    "frequency": frequency,
                    "cgg": caps["cgs"] + caps["cgd"],
                    "capacitance_source": "independent_ac_ports",
                }
            )
        return output

    def _simulate_pulse(self, request: SimulationRequest) -> list[dict[str, float]]:
        if any(point.get('pulse_protocol') == 'nano_pulse_waveform_v1' for point in request.points):
            raise ValueError('Absolute-time PMS Pulse waveforms require the MeQLab Nano backend')
        groups: dict[str, list[dict[str, float]]] = {}
        for point in request.points:
            groups.setdefault(str(point.get("pulse_id", "pulse")), []).append(point)
        output: list[dict[str, float]] = []
        windows = [
            (pulse_id, window) for pulse_id, rows in groups.items() for window in time_windows(rows)
        ]
        for index, (pulse_id, points) in enumerate(windows):
            points = sorted(points, key=lambda row: row["time"])
            target_times = np.asarray([float(row["time"]) for row in points])
            max_time = max(float(target_times[-1]), 1.0e-9)
            first_time = (
                float(target_times[target_times > 0].min())
                if (target_times > 0).any()
                else max_time
            )
            step = min(first_time / 4, max_time / 200)
            vgs = float(points[0]["vgs"])
            vds = float(points[0]["vds"])
            temperature = float(points[0].get("temperature", request.temperature))
            pulse_options = dict(request.options)
            pulse_options["controller_profile"] = (
                "dynamic_ron" if request.profile == "dynamic_ron" else "pulse_iv"
            )
            # A dataset may contain several quiescent stress protocols.  Keep
            # those conditions with each pulse rather than applying one global
            # request option to every pulse group.
            for name in ("stress_vgs", "stress_vds", "pre_time", "rise_time"):
                if name in points[0]:
                    pulse_options[name] = points[0][name]
            pre_time = float(pulse_options.get("pre_time", 1.0e-3))
            pulse_options["min_time"] = float(target_times[0])
            transition_time = pre_time + float(pulse_options.get("rise_time", 1e-9))
            nominal = min(max(pre_time / 100, max_time / 200),
                          self.pulse_max_step or float("inf"))
            attempts = [(None, False, 2)]
            if self.allow_pulse_retry:
                # Never change the pulse's voltages, ramp, stress, observation
                # times, card or physical switches to obtain convergence.
                attempts += [(nominal / 2, True, 2), (nominal / 4, True, 2),
                             (nominal / 2, True, 1), (nominal / 4, True, 1)]
            for attempt, (cap, robust, order) in enumerate(attempts):
                def response(cap, tolerance):
                    deck = self._render_pulse_netlist(
                        request.card, vgs, vds, temperature, pre_time, max_time, step,
                        pulse_options, robust=robust, integration_order=order,
                        max_step_override=cap, relative_tolerance=tolerance,
                    )
                    return self._analysis(
                        f"pulse_{index:04d}", deck,
                        lambda path: self._sample_pulse(path, transition_time, target_times),
                    )

                try:
                    values = response(cap, 1e-7)
                    if attempt:
                        # A converged retry is still not trusted until an
                        # independent half-step, tighter-tolerance solve agrees.
                        reference = response(cap / 2, 1e-8)
                        scale = max(float(np.sqrt(np.mean(reference ** 2))), 1e-14)
                        error = float(np.sqrt(np.mean((values - reference) ** 2)) / scale)
                        worst = float(np.max(np.abs(values - reference) /
                                             np.maximum(np.abs(reference), 1e-14)))
                        self._log("tool.pulse_integration_check", pulse_id=pulse_id,
                                  attempt=attempt, max_step=cap, integration_order=order,
                                  reference_NRMSE=error, maximum_scaled_error=worst,
                                  threshold=1e-4, absolute_scale_floor=1e-14)
                        if error > 1e-4 or worst > 1e-3:
                            raise RuntimeError("Pulse retry disagrees with independent reference")
                    break
                except RuntimeError as exc:
                    self._log("tool.pulse_retry", device_id=request.device_id,
                              pulse_id=pulse_id, attempt=attempt, max_step=cap,
                              integration_order=order, reason=str(exc)[-1000:])
                    if attempt == len(attempts) - 1:
                        raise
            for source, value in zip(points, values, strict=True):
                output.append({**source, "id": float(value)})
        return output

    def _sample_pulse(self, path, transition_time, target_times):
        rows = self._parse_pulse(path, transition_time)
        if not rows:
            raise RuntimeError("Empty pulse trace")
        times = np.asarray([row["time"] for row in rows])
        currents = np.asarray([row["id"] for row in rows])
        if (not np.isfinite(times).all() or not np.isfinite(currents).all()
                or np.any(np.diff(times) < 0)):
            raise RuntimeError("Invalid or non-monotonic pulse trace")
        tolerance = 64 * np.finfo(float).eps * max(abs(transition_time), 1e-12)
        if times[0] > target_times[0] + tolerance or times[-1] < target_times[-1] - tolerance:
            raise RuntimeError("Partial pulse trace cannot cover requested observation times")
        # Retain the last solution at repeated integration timestamps.
        unique = np.r_[np.diff(times) > 0, True]
        return np.interp(target_times, times[unique], currents[unique])

    def _work_dir(self, prefix: str) -> Path:
        assert self.run_dir is not None
        work = self.run_dir / f"{prefix}_{uuid.uuid4().hex[:8]}"
        work.mkdir(parents=True, exist_ok=True)
        self._owned_workspaces.add(work.resolve())
        return work

    def _prepare_model_copy(self):
        target = self.run_dir / "asmhemt.osdi"
        self._copied_model = None
        if target.exists():
            if target.read_bytes() != self.osdi_path.read_bytes():
                raise ValueError("Existing native model copy differs from the configured model")
            return  # An existing caller-owned file must survive session cleanup.
        shutil.copy2(self.osdi_path, target)
        self._copied_model = target

    @contextmanager
    def _workspace(self, prefix):
        work = self._work_dir(prefix)
        try:
            yield work
        except Exception as exc:
            # Keep compact, reproducible failure evidence in the run's existing
            # audit, not thousands of raw files or partial waveform CSVs.
            details = {"workspace": str(work), "error": str(exc)[-4000:]}
            for name in ("run.cir", "ngspice.log"):
                path = work / name
                if path.is_file():
                    try:
                        details[name] = path.read_text(errors="replace")[-12000:]
                    except OSError as evidence_error:
                        details[name] = f"Evidence unavailable: {evidence_error}"
            self.last_failures.append(details)
            self._log("tool.native_failure", **details)
            raise
        finally:
            if not self.keep_work_files:
                self._dispose_workspace(work)

    def _dispose_workspace(self, work):
        resolved = work.resolve()
        if (resolved not in self._owned_workspaces or self.run_dir is None
                or resolved.parent != self.run_dir.resolve()
                or work.is_symlink() or work.is_junction()):
            raise ValueError("Refusing cleanup of an unowned native workspace")
        for attempt in range(3):
            try:
                shutil.rmtree(work)
                self._owned_workspaces.discard(resolved)
                return
            except FileNotFoundError:
                self._owned_workspaces.discard(resolved)
                return
            except OSError as exc:
                if attempt == 2:
                    self._log("tool.workspace_cleanup_failed", path=str(work), error=str(exc))
                else:
                    time.sleep(0.05)

    def _analysis(self, prefix, deck, parser):
        with self._workspace(prefix) as work:
            netlist, result = work / "run.cir", work / "result.csv"
            netlist.write_text(deck, encoding="utf-8")
            self._execute(netlist, result)
            return parser(result)

    def _run_native(self, args, **options):
        if self.native_call_guard is not None:
            self.native_call_guard()
        if self.native_seconds_remaining is not None:
            remaining = self.native_seconds_remaining()
            if remaining is not None:
                options["timeout"] = min(options.get("timeout", self.timeout_seconds), remaining)
        started = time.perf_counter()
        result = None
        failure_category = None
        try:
            self.native_call_count += 1
            result = subprocess.run(args, **options)
        except OSError as exc:
            failure = SimulatorLaunchError(self.executable, exc)
            failure_category = failure.failure_category
            self._log("tool.execution_blocked", category=failure.failure_category,
                      winerror=failure.winerror, executable=str(self.executable), retryable=False)
            raise failure from exc
        except subprocess.TimeoutExpired:
            failure_category = "native_timeout"
            raise
        finally:
            self._log("tool.native_run", elapsed_seconds=time.perf_counter() - started,
                      returncode=result.returncode if result is not None else None,
                      failure_category=failure_category)
        if self.native_call_guard is not None:
            self.native_call_guard()
        return result

    def _execute(self, netlist: Path, expected: Path) -> None:
        work = netlist.parent
        expected.unlink(missing_ok=True)
        (work / "ngspice.log").unlink(missing_ok=True)
        completed = self._run_native(
            [str(self.executable), "-b", "-o", str(work / "ngspice.log"), str(netlist)],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
            **_console_options(),
        )
        validate_native_output(netlist, expected, completed.returncode, completed.stderr)

    def _render_dc_netlist(
        self,
        card: ModelCard,
        vds: float,
        vgs_start: float,
        vgs_stop: float,
        vgs_step: float,
        temperature: float,
    ) -> str:
        params = self._model_parameters(card, "static")
        sweep_stop = vgs_stop + 0.25 * abs(vgs_step)
        return f"""ASMHEMT automated DC sweep
.model nfet asmhemt
+ {params}
vd d 0 dc={vds:.12g}
vg g 0 dc=0
vs s 0 dc=0
vb b 0 dc=0
N1 d g s b dt nfet {self._instance_geometry()}
.temp {temperature - 273.15:.12g}
.control
pre_osdi ../asmhemt.osdi
set numdgt=15
set wr_vecnames
set wr_singlescale
dc vg {vgs_start:.12g} {sweep_stop:.12g} {vgs_step:.12g}
wrdata result.csv -i(vd)
quit
.endc
.end
"""

    def _render_output_netlist(
        self,
        card: ModelCard,
        vgs: float,
        vds_start: float,
        vds_stop: float,
        vds_step: float,
        temperature: float,
    ) -> str:
        params = self._model_parameters(card, "static")
        sweep_stop = (vds_stop if vds_start == vds_stop
                      else vds_stop + 0.25 * abs(vds_step))
        return f"""ASMHEMT automated output sweep
.model nfet asmhemt
+ {params}
vd d 0 dc=0
vg g 0 dc={vgs:.12g}
vs s 0 dc=0
vb b 0 dc=0
N1 d g s b dt nfet {self._instance_geometry()}
.temp {temperature - 273.15:.12g}
.control
pre_osdi ../asmhemt.osdi
set numdgt=15
set wr_vecnames
set wr_singlescale
dc vd {vds_start:.12g} {sweep_stop:.12g} {vds_step:.12g}
wrdata result.csv -i(vd)
quit
.endc
.end
"""

    def _render_sp_netlist(
        self, card, vgs, vds, temperature, frequencies, *, width=200e-6, fingers=1.0
    ) -> str:
        # Independent ideal voltage sources hold the DUT at the requested DC
        # bias. ngspice's portnum/z0 source adds resistance to the DC circuit.
        controls = []
        for index, frequency in enumerate(frequencies):
            controls.extend(
                [
                    f"ac lin 1 {frequency:.15g} {frequency:.15g}",
                    "wrdata result.csv i(vg1) i(vd1) i(vg2) i(vd2)",
                ]
            )
            if index == 0:
                controls.append("set appendwrite")
        params = self._model_parameters(card, "rf")
        controls_text = "\n".join(controls)
        return f"""ASM-HEMT independent AC ports at fixed DC bias
.model nfet asmhemt
+ {params}
vg1 g1 0 dc={vgs:.15g} ac=1
vd1 d1 0 dc={vds:.15g} ac=0
vg2 g2 0 dc={vgs:.15g} ac=0
vd2 d2 0 dc={vds:.15g} ac=1
N1 d1 g1 0 0 dt1 nfet w={width:.15g} nf={fingers:.15g} l={self._simulation_geometry['l_um'] * 1e-6:.15g}
N2 d2 g2 0 0 dt2 nfet w={width:.15g} nf={fingers:.15g} l={self._simulation_geometry['l_um'] * 1e-6:.15g}
.temp {temperature - 273.15:.15g}
.control
pre_osdi ../asmhemt.osdi
set numdgt=15
set wr_vecnames
set wr_singlescale
{controls_text}
quit
.endc
.end
"""

    def _render_cv_netlist(
        self,
        card: ModelCard,
        vds: float,
        vgs_values: np.ndarray,
        temperature: float,
        width: float,
        fingers: float,
    ) -> str:
        params = self._model_parameters(card, "static")
        outputs = " ".join(f"@n1[{name}]" for name in _CV_OP_COLUMNS)
        op_commands: list[str] = []
        for index, vgs in enumerate(vgs_values):
            op_commands.extend(
                [
                    f"alter vg = {float(vgs):.12g}",
                    "op",
                    f"wrdata result.csv v(g) {outputs}",
                ]
            )
            if index == 0:
                op_commands.append("set appendwrite")
        controls = "\n".join(op_commands)
        return f"""ASMHEMT direct operating-point capacitances
.model nfet asmhemt
+ {params}
vd d 0 dc={vds:.12g}
vg g 0 dc={float(vgs_values[0]):.12g}
vs s 0 dc=0
vb b 0 dc=0
N1 d g s b dt nfet w={width:.12g} nf={fingers:.12g}
.temp {temperature - 273.15:.12g}
.control
pre_osdi ../asmhemt.osdi
set numdgt=15
set wr_vecnames
set wr_singlescale
{controls}
quit
.endc
.end
"""

    def _render_pulse_netlist(
        self,
        card: ModelCard,
        vgs: float,
        vds: float,
        temperature: float,
        pre_time: float,
        max_time: float,
        step: float,
        options: dict[str, Any],
        robust: bool = False,
        *,
        integration_order: int = 2,
        max_step_override: float | None = None,
        relative_tolerance: float = 1e-7,
    ) -> str:
        params = self._model_parameters(card, options.get("controller_profile", "pulse_iv"))
        pre_vgs = float(options.get("stress_vgs", -3.0))
        pre_vds = float(options.get("stress_vds", vds))
        rise = float(options.get("rise_time", 1e-9))
        transition_time = pre_time + rise
        stop = transition_time + max_time + 2 * step
        # TSTART controls output only. Include the rising edge so every window,
        # including the earliest low-current points, has a left interpolation
        # bracket even when adaptive integration steps exceed the output step.
        acquisition_start = min(
            pre_time, max(transition_time + float(options.get("min_time", 0)) - step, 0)
        )
        max_step = max(pre_time / 100, max_time / 200)
        if self.pulse_max_step is not None:
            max_step = min(max_step, self.pulse_max_step)
        if max_step_override is not None:
            max_step = min(max_step, max_step_override)
        if integration_order not in (1, 2) or max_step <= 0:
            raise ValueError("Invalid transient integration settings")
        source_element = (
            "rs s 0 1u" if robust or self.regularized_pulse_source else "vs s 0 dc=0"
        )
        gate_source = (
            f"vg g 0 PWL(0 {pre_vgs:.12g} {pre_time:.12g} {pre_vgs:.12g} "
            f"{transition_time:.12g} {vgs:.12g})"
        )
        drain_source = (
            f"vd d 0 PWL(0 {pre_vds:.12g} {pre_time:.12g} {pre_vds:.12g} "
            f"{transition_time:.12g} {vds:.12g})"
        )
        if self.pulse_waveform == "pulse":
            if rise <= 0:
                raise ValueError("An equivalent PULSE source requires a positive rise_time")
            # Match the original linear ramp throughout the simulated interval.
            # The fall and repeat edges are placed beyond the acquisition stop.
            width = max(stop, rise, step)
            period = 2 * (pre_time + 2 * rise + width)
            gate_source = (
                f"vg g 0 PULSE({pre_vgs:.12g} {vgs:.12g} {pre_time:.12g} "
                f"{rise:.12g} {rise:.12g} {width:.15g} {period:.15g})"
            )
            drain_source = (
                f"vd d 0 PULSE({pre_vds:.12g} {vds:.12g} {pre_time:.12g} "
                f"{rise:.12g} {rise:.12g} {width:.15g} {period:.15g})"
            )
        # Trap-induced subthreshold current is sensitive to small state errors.
        # Preserve accuracy and the physical ramp. Bounded retries refine the
        # integration and regularize the ideal source with a micro-ohm resistor.
        reltol = f"{relative_tolerance:.0e}".replace("e-0", "e-")
        options_line = (f".options method=gear maxord={integration_order} reltol={reltol} "
                        "abstol=1e-14 vntol=1e-8 gmin=1e-10")
        if robust:
            options_line += " itl4=200 itl1=500 trtol=1"
        control_method = "option method=gear"
        return f"""ASMHEMT automated pulsed-IV transient
.model nfet asmhemt
+ {params}
{gate_source}
{drain_source}
{source_element}
vb b 0 dc=0
N1 d g s b dt nfet {self._instance_geometry()}
.temp {temperature - 273.15:.12g}
{options_line}
.control
pre_osdi ../asmhemt.osdi
set numdgt=15
set wr_vecnames
set wr_singlescale
{control_method}
tran {step:.15g} {stop:.15g} {acquisition_start:.15g} {max_step:.15g}
wrdata result.csv -i(vd)
quit
.endc
.end
"""

    @staticmethod
    def _validate_card(card: ModelCard) -> str | None:
        """Reject invalid candidates before invoking the external simulator."""

        try:
            validate_card_version(card)
        except ValueError as exc:
            return str(exc)

        for name, spec in card.parameters.items():
            if not np.isfinite(spec.value):
                return f"Parameter {name} is not finite"
            if spec.value < spec.lower or spec.value > spec.upper:
                return (
                    f"Parameter {name}={spec.value:.12g} is outside declared bounds "
                    f"[{spec.lower:.12g}, {spec.upper:.12g}]"
                )
        safe_open_upper = {"MZ": 1.0, "DJ": 2.0}
        for name, upper in safe_open_upper.items():
            spec = card.parameters.get(name)
            if spec is not None and not (0.0 <= spec.value < upper):
                return (
                    f"Parameter {name}={spec.value:.12g} violates ASM-HEMT safe range "
                    f"[0, {upper:.12g})"
                )
        return None

    @staticmethod
    def _model_parameters(card: ModelCard, profile: str) -> str:
        overrides = controller_switches(profile)
        parameters = dict(card.metadata.get("fixed_context_parameters", {}))
        parameters.update({name: spec.value for name, spec in card.parameters.items()})
        values = [f"{name.lower()}={value:.12g}" for name, value in parameters.items()]
        values.extend(f"{name}={value}" for name, value in overrides.items())
        return "\n+ ".join(values)

    @staticmethod
    def _parse_wrdata(
        path: Path, dataset_id: str, vds: float, temperature: float
    ) -> list[dict[str, float]]:
        records: list[dict[str, float]] = []
        with path.open(encoding="utf-8", errors="replace") as stream:
            rows = list(csv.reader(stream, delimiter=" "))
        cleaned = [[item for item in row if item] for row in rows if any(item for item in row)]
        start = 1 if cleaned and not _is_number(cleaned[0][0]) else 0
        for row in cleaned[start:]:
            numbers = [float(item) for item in row if _is_number(item)]
            if len(numbers) >= 2:
                records.append(
                    {
                        "dataset_id": dataset_id,
                        "vgs": numbers[-2],
                        "vds": vds,
                        "temperature": temperature,
                        "id": numbers[-1],
                    }
                )
        return records

    @staticmethod
    def _numeric_rows(path: Path) -> list[list[float]]:
        rows: list[list[float]] = []
        with path.open(encoding="utf-8", errors="replace") as stream:
            for raw in stream:
                numbers = [
                    float(item) for item in raw.replace(",", " ").split() if _is_number(item)
                ]
                if numbers:
                    rows.append(numbers)
        return rows

    @classmethod
    def _parse_output(
        cls, path: Path, dataset_id: str, vgs: float, temperature: float
    ) -> list[dict[str, float]]:
        return [
            {
                "dataset_id": dataset_id,
                "vgs": vgs,
                "vds": row[-2],
                "temperature": temperature,
                "id": row[-1],
            }
            for row in cls._numeric_rows(path)
            if len(row) >= 2
        ]

    @classmethod
    def _parse_sp(cls, path: Path) -> list[dict[str, float]]:
        output: list[dict[str, float]] = []
        for values in cls._numeric_rows(path):
            # wrdata with wr_singlescale writes frequency then real/imag for each vector.
            if len(values) < 9:
                continue
            row: dict[str, float] = {"frequency": values[0]}
            for index, prefix in enumerate(("s11", "s12", "s21", "s22")):
                row[f"{prefix}_re"] = values[1 + 2 * index]
                row[f"{prefix}_im"] = values[2 + 2 * index]
            output.append(row)
        return output

    @classmethod
    def _parse_cv_op(cls, path: Path) -> list[dict[str, float]]:
        output: list[dict[str, float]] = []
        expected = 2 + len(_CV_OP_COLUMNS)
        for values in cls._numeric_rows(path):
            if len(values) < expected:
                continue
            values = values[-expected:]
            output.append(
                {
                    "vgs": values[1],
                    **{name: values[2 + index] for index, name in enumerate(_CV_OP_COLUMNS)},
                }
            )
        return output

    @classmethod
    def _parse_pulse(cls, path: Path, pre_time: float) -> list[dict[str, float]]:
        records = []
        with path.open(encoding="utf-8", errors="replace") as stream:
            for index, line in enumerate(stream):
                if not line.strip():
                    continue
                try:
                    row = [float(value) for value in line.split()]
                except ValueError:
                    if index == 0:
                        continue  # wr_vecnames header
                    raise RuntimeError("Malformed transient output") from None
                if len(row) != 2 or not np.isfinite(row).all():
                    raise RuntimeError("Malformed or non-finite transient output")
                records.append({"time": row[0] - pre_time, "id": row[1]})
        return records

    def save_checkpoint(self, card: ModelCard, path: Path) -> None:
        from gan_hemt_agent.extraction.rth_guard import validate_rth0_card
        validate_rth0_card(card)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(card.model_dump_json(indent=2), encoding="utf-8")
        self._log("tool.save_checkpoint", device_id=card.device_id, path=str(path))

    def export_card(self, card: ModelCard, path: Path) -> None:
        from gan_hemt_agent.extraction.rth_guard import validate_rth0_card
        validate_rth0_card(card)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(card.model_dump_json(indent=2), encoding="utf-8")
        params = self._model_parameters(card, "static")
        path.with_suffix(".model").write_text(
            f".model {card.device_id} asmhemt\n+ {params}\n", encoding="ascii"
        )
        self._log("tool.export_card", device_id=card.device_id, path=str(path))

    def close_session(self) -> None:
        if not self.keep_work_files:
            for work in list(self._owned_workspaces):
                self._dispose_workspace(work)
            if self._copied_model is not None:
                self._copied_model.unlink(missing_ok=True)
                self._copied_model = None
            if self.run_dir is not None:
                try:
                    self.run_dir.rmdir()  # Only an empty session root; never recursive here.
                except OSError:
                    pass
        self._log("tool.close_session", session_id=self.session_id)
        self.session_id = None
        self._simulation_cache.clear()

    def _log(self, event: str, **details: Any) -> None:
        if self.audit:
            self.audit.log(event, backend=self.name, **details)


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


_S_COLUMNS = [
    "s11_re",
    "s11_im",
    "s12_re",
    "s12_im",
    "s21_re",
    "s21_im",
    "s22_re",
    "s22_im",
]
