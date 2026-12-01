"""Shared GaN ngspice sweeps using the existing public ASM-HEMT 101.0.0 OSDI.

Evaluates device responses directly in ngspice. Currents are total terminal amperes;
W is the width per finger and NF is passed directly to the model.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from task_profile import fixed_parameters
from gan_agent.runtime_config import (RuntimeConfig, file_digest, implementation_identity,
                                      load_runtime_config, verify_saved_implementation)


_CODE_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CATALOG = _CODE_ROOT / "shared/gan_config/data/model_parameters.json"
_FIXED = fixed_parameters()  # Legacy Case1 imports; evaluators bind their own task controls.
_DC_FAMILIES = {"id_vd", "id_vg", "ig_vg"}
_CV_FAMILIES = {"cv_cgs", "cv_cgd", "cv_cds"}
_CV_DEFINITION = "meqlab_pei_mosfet_terminal_cv_v1"
_SUPPORTED = _DC_FAMILIES | _CV_FAMILIES | {"sparameters", "pulse"}
_NUMERICAL = {"reltol": 1e-6, "abstol": 1e-14, "vntol": 1e-9, "gmin": 1e-15,
              "num_threads": 1,
              "pulse_maxstep_fraction": .1, "s_port_order": ["g", "d"],
              "pulse": {"reltol": 1e-4, "abstol": 1e-12, "vntol": 1e-6,
                        "gmin": 1e-12, "method": "gear", "maxord": 2, "itl4": 200}}


class CandidateSimulationFailure(RuntimeError):
    """The simulator explicitly failed to converge or returned an incomplete trace."""

    simulation_context: dict[str, object] | None = None


class NgspiceBackend:
    """Evaluate immutable manifest views and retain exact raw simulation evidence.

    run_root is the overall task run directory. Results are cached under its
    ngspice subdirectory by effective parameters and requested simulation points.
    """

    def __init__(self, run_root: Path, workers: int = 4, timeout: float = 60, *,
                 manifest: dict | None = None, runtime_config: RuntimeConfig | None = None):
        self.run_root = Path(run_root)
        self.runtime_config = runtime_config or load_runtime_config()
        self.executable = self.runtime_config.ngspice_executable
        self.fixed_parameters = fixed_parameters(manifest)
        self.last_parameter_changes: dict = {}
        self.work = self.run_root / "ngspice"
        self.work.mkdir(parents=True, exist_ok=True)
        self.workers = max(1, min(8, int(workers)))
        self.timeout = float(timeout)
        self.deadline: float | None = None
        rows = json.loads(_DEFAULT_CATALOG.read_text())["parameters"]
        self.defaults = {row["name"]: float(row["default"]) for row in rows}
        self.instance_names = {row["name"] for row in rows if row["scope"] == "instance"}
        model = self.runtime_config.osdi_model
        if not model.is_file() or not self.executable.is_file():
            raise FileNotFoundError("Configured ngspice executable and ASM101 OSDI must exist")
        identity = implementation_identity(self.runtime_config)
        provenance_path = self.work / "provenance.json"
        if provenance_path.is_file():
            verify_saved_implementation(json.loads(provenance_path.read_text()),
                                        provenance_path, self.runtime_config)
        self.osdi = self.work / "asmhemt_1010.osdi"
        if self.osdi.is_symlink() and self.osdi.resolve() != model.resolve():
            if self.osdi.exists() and file_digest(self.osdi) != identity["osdi_sha256"]:
                raise ValueError("Existing task OSDI differs from the configured model")
            self.osdi.unlink()
        if not self.osdi.exists():
            self.osdi.symlink_to(model)
        elif file_digest(self.osdi) != identity["osdi_sha256"]:
            raise ValueError("Existing task OSDI differs from the configured model")
        provenance_path.write_text(json.dumps({
            "model_version": "101.0.0", "osdi_source": str(model),
            "build_receipt": str(model.parent / "build_receipt.json"),
            "ngspice": str(self.executable), "default_catalog": str(_DEFAULT_CATALOG),
            "implementation_identity": identity,
            "geometry": "W per finger in metres; NF actual; output terminal amperes",
            "controls": "Fixed parameters from task; TRAPMOD/SHMOD and geometry from each manifest view",
            "fixed_parameters": self.fixed_parameters,
            "numeric_settings": _NUMERICAL,
            "cv_definition": _CV_DEFINITION,
            "cv_convention": "MeQLab ordinary MOSFET CV: source drive for Cgs/Cds, drain drive for Cgd, fixed bulk; default 10kHz",
            "s_convention": "Default gate port 1, drain port 2 and 50 ohm; task assumptions overridable in simulation.sparameters",
            "pulse_convention": "Explicit PULSE source from manifest protocol; DC operating-point start; interpolated at requested times",
            "source_equivalence": "Repo nano31/models/asmhemt_101_0/asmhemt.va equals archived CMC101 official source (line comparison)"
        }, indent=2) + "\n")
        self.last_evaluation_dir: Path | None = None
        self.last_elapsed_seconds = 0.0
        self._seeds: list[dict] = []

    def _request(self, parameters: dict[str, float], views: list[dict]):
        values = dict(self.defaults)
        unknown = set(parameters) - set(values)
        if unknown:
            raise ValueError(f"Unknown ASM101 parameters: {sorted(unknown)}")
        values.update({name: float(value) for name, value in parameters.items()})
        self.last_parameter_changes = {
            name: {"supplied_or_default": values[name], "effective": value}
            for name, value in self.fixed_parameters.items()
            if name in values and values[name] != value}
        values.update(self.fixed_parameters)
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError("All model parameter values must be finite")
        signatures = []
        for view in views:
            if view["family"] not in _SUPPORTED:
                raise NotImplementedError(f"Unsupported task family: {view['family']}")
            matrix = np.asarray(view["rows"], dtype=float)
            if matrix.ndim != 2 or not len(matrix) or not np.isfinite(matrix[:, 0]).all():
                raise ValueError(f"Invalid rows for {view['id']}")
            signatures.append({
                "id": view["id"], "family": view["family"], "x": matrix[:, 0].tolist(),
                "shape": matrix.shape, "numeric_settings": _NUMERICAL, "simulation": {
                    key: value for key, value in view["simulation"].items() if key != "axis"
                }, "columns": view["columns"],
                "task_conventions": {"cv_frequency_Hz": self._cv_frequency(view),
                    "s_reference_impedance_ohm": self._s_impedance(view),
                    "s_port_order": self._s_ports(view)}
            })
            if view["family"] in _CV_FAMILIES:
                signatures[-1]["task_conventions"]["cv_definition"] = _CV_DEFINITION
        payload = json.dumps({"parameters": values, "views": signatures},
                             sort_keys=True, separators=(",", ":"))
        digest = hashlib.blake2b(payload.encode(), digest_size=12).hexdigest()
        destination = self.work / ("evaluation-" + digest)
        return values, signatures, destination

    def seed_cache(self, card: dict, views: list, predictions: dict, *, source: str) -> dict:
        """Import verified same-model/protocol responses; never launch a simulation.

        The caller establishes provenance. This adapter verifies matrices and
        uses each view's effective stimulus, columns and numerical settings when
        reusing full or strided selections.
        """
        values, signatures, destination = self._request(card, views)
        arrays = {}
        for view, signature in zip(views, signatures):
            predicted = np.asarray(predictions[view["id"]], dtype=float)
            if predicted.shape != tuple(signature["shape"]) or not np.isfinite(predicted).all():
                raise ValueError("Invalid cached response matrix: " + view["id"])
            if not np.allclose(predicted[:, 0], signature["x"], rtol=5e-7, atol=1e-12):
                raise ValueError("Cached response axis differs: " + view["id"])
            arrays[view["id"]] = predicted.copy()
        self._seeds.append({
            "parameters": values, "views": {item["id"]: item for item in signatures},
            "predictions": arrays, "source": source,
        })
        destination.mkdir(parents=True, exist_ok=True)
        if not (destination / "results.npz").exists():
            (destination / "request.json").write_text(json.dumps({
                "parameters": values, "views": signatures,
                "task_control_changes": self.last_parameter_changes}, indent=2) + "\n")
            np.savez_compressed(destination / "results.npz", **{
                f"view{index}": arrays[view["id"]] for index, view in enumerate(views)})
            (destination / "summary.json").write_text(json.dumps({
                "views": len(views), "groups": 0, "reused_views": len(views),
                "source": source, "elapsed_seconds": 0.0}, indent=2) + "\n")
        return {"seeded_views": len(views), "source": source,
                "evaluation_dir": str(destination), "new_simulation_groups": 0}

    def _seed_results(self, values: dict, signatures: list[dict]) -> dict[str, np.ndarray]:
        results = {}
        for requested in signatures:
            view_id = requested["id"]
            for seed in reversed(self._seeds):
                if seed["parameters"] != values or view_id not in seed["views"]:
                    continue
                original = seed["views"][view_id]
                if any(original[key] != value for key, value in requested.items()
                       if key not in {"x", "shape"}):
                    continue
                if original["shape"][1] != requested["shape"][1]:
                    continue
                row_indices = {value: index for index, value in enumerate(original["x"])}
                if not all(value in row_indices for value in requested["x"]):
                    continue
                indices = [row_indices[value] for value in requested["x"]]
                results[view_id] = seed["predictions"][view_id][indices].copy()
                break
        return results

    def evaluate(self, parameters: dict[str, float],
                 views: list[dict]) -> dict[str, np.ndarray]:
        """Return one full numeric matrix per view ID, preserving row/column order."""
        started = time.perf_counter()
        values, signatures, destination = self._request(parameters, views)
        self.last_evaluation_dir = destination
        archive = destination / "results.npz"
        if archive.exists():
            with np.load(archive) as saved:
                result = {view["id"]: saved[f"view{index}"].copy()
                          for index, view in enumerate(views)}
            self.last_elapsed_seconds = time.perf_counter() - started
            return result
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "request.json").write_text(json.dumps({
            "parameters": values, "views": signatures,
            "task_control_changes": self.last_parameter_changes}, indent=2) + "\n")
        results = self._seed_results(values, signatures)
        reused_views = len(results)
        groups = {}
        for view in views:
            if view["id"] in results:
                continue
            matrix = np.asarray(view["rows"], dtype=float)
            output = np.full(matrix.shape, np.nan, dtype=float)
            output[:, 0] = matrix[:, 0]
            results[view["id"]] = output
            sim = view["simulation"]
            flags = tuple(sorted((key, float(value)) for key, value in sim["model_flags"].items()))
            temperature = float(sim["device"]["temperature_C"])
            xs = tuple(float(value) for value in matrix[:, 0])
            if view["family"] in _DC_FAMILIES:
                axis = "vd" if view["family"] == "id_vd" else "vg"
                key = (temperature, flags, axis, xs)
            elif view["family"] in _CV_FAMILIES:
                key = ("cv", temperature, flags, (self._cv_frequency(view),))
            elif view["family"] == "sparameters":
                key = ("sparameters", temperature, flags, xs)
            else:
                key = ("pulse", temperature, flags, ())
            groups.setdefault(key, []).append(view)
        jobs = [(destination / f"group-{index:03d}", key, group)
                for index, (key, group) in enumerate(groups.items())]
        def run(job):
            path, key, group = job
            try:
                if key[0] in ("cv", "sparameters"):
                    return self._ac_group(values, path, key, group)
                if key[0] == "pulse":
                    return self._pulse_group(values, path, key, group)
                return self._dc_group(values, path, key, group)
            except CandidateSimulationFailure as error:
                error.simulation_context = self._failure_context(path, key, group, values)
                raise
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for updates in pool.map(run, jobs):
                for view_id, column, predicted in updates:
                    results[view_id][:, column] = predicted
        for view_id, matrix in results.items():
            if not np.isfinite(matrix).all():
                raise RuntimeError(f"Incomplete or nonfinite ngspice output for {view_id}")
        np.savez_compressed(archive, **{f"view{index}": results[view["id"]]
                                      for index, view in enumerate(views)})
        self.last_elapsed_seconds = time.perf_counter() - started
        (destination / "summary.json").write_text(json.dumps({
            "views": len(views), "groups": len(groups), "reused_views": reused_views,
            "elapsed_seconds": self.last_elapsed_seconds}, indent=2) + "\n")
        return results

    def evaluate_batch(self, candidates: list[dict[str, float]], views: list[dict]) -> list[dict]:
        # 副本隔离最近响应目录及 Case2 电感状态；缓存和种子只读共享。
        # 每个候选只启用一个工况 worker，避免两层并发相乘。
        prepared = []
        unique = {}
        for card in candidates:
            evaluator = copy.copy(self)
            evaluator.workers = 1
            _, _, destination = evaluator._request(card, views)
            prepared.append(destination)
            unique.setdefault(destination, (evaluator, card))

        def run(item):
            evaluator, card = item
            started = time.monotonic()
            error, predictions = None, None
            try:
                predictions = evaluator.evaluate(card, views)
            except (CandidateSimulationFailure, subprocess.TimeoutExpired) as failure:
                error = failure
            return {"predictions": predictions, "error": error,
                    "raw_evaluation_dir": evaluator.last_evaluation_dir,
                    "simulation_s": time.monotonic() - started}

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results = dict(zip(unique, pool.map(run, unique.values())))
        return [results[destination] for destination in prepared]

    def _failure_context(self, path, key, group, values):
        """Describe the actual failed job; group membership is not per-view failure."""
        views = []
        for view in group:
            sim = view["simulation"]
            xs = [float(row[0]) for row in view["rows"]]
            item = {
                "id": view["id"], "family": view["family"],
                "simulation": {name: sim[name] for name in (
                    "device", "model_flags", "conditions_raw_numeric", "cv",
                    "sparameters", "pulse_protocol") if name in sim},
                "sweep": {"name": sim["axis"].get("name"), "points": len(xs),
                          "min": min(xs), "max": max(xs)},
            }
            if view["family"] in _CV_FAMILIES:
                item["cv_frequency_Hz"] = self._cv_frequency(view)
            if view["family"] in _DC_FAMILIES:
                item["fixed_curve_biases"] = [
                    {"parameter": curve["parameter_name_raw"],
                     "value": curve["parameter_value_raw"]}
                    for curve in view["curves"] if curve["role"] == "response"]
            views.append(item)
        flags = {name: value for name, value in values.items() if name.endswith("MOD")}
        flags.update(group[0]["simulation"]["model_flags"])
        return {
            "backend": "ngspice", "scope": "failed_group_members",
            "analysis": "ac" if key[0] in ("cv", "sparameters") else (
                "tran" if key[0] == "pulse" else "dc"),
            "temperature_C": float(group[0]["simulation"]["device"]["temperature_C"]),
            "model_flags": flags, "view_ids": [view["id"] for view in group], "views": views,
            "evidence": {"request": str(path.parent / "request.json"),
                         "netlist": str(path / "simulation.cir"), "log": str(path / "ngspice.log")},
        }

    def _dc_group(self, parameters, path, key, views):
        temperature, flags, axis, xs = key
        axis_values = np.asarray(xs)
        path.mkdir(parents=True, exist_ok=True)
        effective, lines = self._model_header(
            parameters, temperature, flags, "Case1 direct terminal-current sweep")
        lines.append("Vsw sweep 0 0")
        branch_indices = {}
        mappings = []
        for view in views:
            device = view["simulation"]["device"]
            geometry = (float(device["width_per_finger_m"]),
                        float(device["length_m"]), float(device["fingers"]))
            for column in view["columns"]:
                if column["role"] != "response":
                    continue
                fixed_bias = float(column["parameter_value_raw"])
                branch_key = geometry + (fixed_bias,)
                if branch_key not in branch_indices:
                    index = len(branch_indices)
                    branch_indices[branch_key] = index
                    if axis == "vg":
                        lines.extend([f"Egate{index} gb{index} 0 sweep 0 1",
                                      f"Vg{index} g{index} gb{index} 0",
                                      f"Vd{index} d{index} 0 {fixed_bias:.16g}"])
                    else:
                        lines.extend([f"Edrain{index} db{index} 0 sweep 0 1",
                                      f"Vd{index} d{index} db{index} 0",
                                      f"Vg{index} g{index} 0 {fixed_bias:.16g}"])
                    lines.append(self._instance(index, device, effective, f"d{index}", f"g{index}"))
                index = branch_indices[branch_key]
                current_offset = 1 if column["name"].lower() == "ig" else 0
                mappings.append((view["id"], int(column["index"]), 1 + 2*index + current_offset))
        expressions = " ".join(f"i(vd{index}) i(vg{index})"
                               for index in range(len(branch_indices)))
        lines.extend([".control", f"pre_osdi {self.osdi}",
                      "set numdgt=16", "set wr_vecnames", "set wr_singlescale"])
        differences = np.diff(axis_values)
        uniform = (len(axis_values) < 3 or np.allclose(
            differences, differences[0], rtol=1e-7, atol=1e-11))
        if len(axis_values) == 1:
            lines.extend([f"dc Vsw {xs[0]:.16g} {xs[0]:.16g} 1",
                          f"wrdata result.txt {expressions}"])
        elif uniform and np.all(differences > 0):
            step = float(differences[0])
            lines.extend([f"dc Vsw {xs[0]:.16g} {xs[-1]+step*.1:.16g} {step:.16g}",
                          f"wrdata result.txt {expressions}"])
        else:
            for index, x in enumerate(xs):
                lines.extend([f"dc Vsw {x:.16g} {x:.16g} 1",
                              f"wrdata result.txt {expressions}"])
                if index == 0:
                    lines.extend(["set appendwrite", "unset wr_vecnames"])
        data = self._execute_matrix(path, lines)
        if data.shape != (len(xs), 1 + 2 * len(branch_indices)):
            raise RuntimeError(f"Unexpected output shape {data.shape} at {path}")
        if not np.allclose(data[:, 0], axis_values, rtol=1e-7, atol=1e-9):
            raise RuntimeError(f"ngspice sweep axis mismatch at {path}")
        return [(view_id, column, -data[:, output_column])
                for view_id, column, output_column in mappings]

    @staticmethod
    def _cv_frequency(view):
        cv = view["simulation"].get("cv", {})
        return float(cv.get("task_frequency_Hz") or cv.get("frequency_Hz") or 1e4)

    @staticmethod
    def _s_impedance(view):
        sp = view["simulation"].get("sparameters", {})
        return float(sp.get("task_reference_impedance_ohm") or sp.get("reference_impedance_ohm") or 50.0)

    @staticmethod
    def _s_ports(view):
        return view["simulation"].get("sparameters", {}).get("task_port_order", ["g", "d"])


    def _model_header(self, parameters, temperature, flags, title):
        effective = dict(parameters)
        effective.update(dict(flags))
        lines = [title, ".model nfet asmhemt"]
        lines.extend(f"+ {name.lower()}={value:.16g}"
                     for name, value in sorted(effective.items())
                     if name not in self.instance_names)
        lines.extend([f".temp {temperature:.16g}",
                      ".options reltol=1e-6 abstol=1e-14 vntol=1e-9 gmin=1e-15 num_threads=1"])
        return effective, lines

    def _instance(self, index, device, effective, drain, gate, source="0"):
        extra = " ".join(f"{name.lower()}={effective[name]:.16g}"
                         for name in sorted(self.instance_names - {"W", "L", "NF"}))
        thermal = "0" if effective["SHMOD"] == 0 else f"dt{index}"
        return (f"N{index} {drain} {gate} {source} 0 {thermal} nfet "
                f"w={device['width_per_finger_m']:.16g} "
                f"l={device['length_m']:.16g} nf={device['fingers']:.16g} {extra}")

    def _execute_matrix(self, path, lines):
        path.mkdir(parents=True, exist_ok=True)
        netlist = path / "simulation.cir"
        netlist.write_text("\n".join(lines + ["quit", ".endc", ".end", ""]))
        environment = dict(os.environ)
        environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        command = [str(self.executable), "-b", "-o", str(path / "ngspice.log"), str(netlist)]
        timeout = self.timeout
        if self.deadline is not None:
            # Queued groups share one monotonic deadline, not a fresh window per process.
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, 0.)
            timeout = min(timeout, remaining)
        completed = subprocess.run(
            command, cwd=path, text=True, capture_output=True, timeout=timeout,
            env=environment, check=False)
        (path / "process.txt").write_text(completed.stdout + "\n" + completed.stderr)
        output = path / "result.txt"
        log = (path / "ngspice.log").read_text(errors="replace")
        if "simulation(s) aborted" in log or "Timestep too small" in log:
            raise CandidateSimulationFailure(f"ngspice nonconvergence at {path}: {log[-1600:]}")
        if completed.returncode != 0 or not output.is_file():
            log = (path / "ngspice.log").read_text(errors="replace")
            raise RuntimeError(f"ngspice failed at {path}: {log[-5000:]}")
        matrix = np.loadtxt(output, skiprows=1, ndmin=2)
        if not np.isfinite(matrix).all():
            raise CandidateSimulationFailure(f"ngspice nonfinite response at {path}")
        return matrix

    def _ac_group(self, parameters, path, key, views):
        category, temperature, flags, frequencies = key
        effective, lines = self._model_header(
            parameters, temperature, flags, "Case1 independent AC ports")
        branches = {}
        mapping = []
        for view in views:
            sim = view["simulation"]
            device = sim["device"]
            geometry = (float(device["width_per_finger_m"]),
                        float(device["length_m"]), float(device["fingers"]))
            if category == "cv":
                biases = [(float(row[0]), float(sim["cv"]["Vgs_V"]))
                          for row in view["rows"]]
            else:
                condition = sim["conditions_raw_numeric"]
                biases = [(float(condition["vds"]), float(condition["vgs"]))]
            for row_index, (vds, vgs) in enumerate(biases):
                branch_key = geometry + (vds, vgs)
                if branch_key not in branches:
                    index = len(branches)
                    branches[branch_key] = index
                    for excitation in (0, 1):
                        label = f"a{index}_{excitation}"
                        if category == "cv":
                            # Installed pei.xml ordinary MOSFET CV uses source/drain
                            # series drives and terminal-current readout, with fixed bulk.
                            lines.extend([
                                f"Vg{label} gb{label} 0 dc={vgs:.16g} ac=0",
                                f"Vg0{label} gb{label} g{label} dc=0 ac=0",
                                f"Vd{label} db{label} 0 dc={vds:.16g} ac=0",
                                f"Vd0{label} db{label} d{label} dc=0 ac={excitation}",
                                f"Vs0{label} 0 s{label} dc=0 ac={1-excitation}",
                                self._instance(label, device, effective,
                                               f"d{label}", f"g{label}", f"s{label}")])
                        else:
                            # RF keeps the gate/drain Y-matrix excitations.
                            lines.extend([
                                f"Vg{label} g{label} 0 dc={vgs:.16g} ac={1-excitation}",
                                f"Vd{label} d{label} 0 dc={vds:.16g} ac={excitation}",
                                self._instance(label, device, effective,
                                               f"d{label}", f"g{label}")])
                mapping.append((view, row_index, branches[branch_key]))
        sense = "0" if category == "cv" else ""
        expressions = " ".join(
            f"i(vg{sense}a{index}_0) i(vd{sense}a{index}_0) "
            f"i(vg{sense}a{index}_1) i(vd{sense}a{index}_1)"
            for index in range(len(branches)))
        lines.extend([".control", f"pre_osdi {self.osdi}",
                      "set numdgt=16", "set wr_vecnames", "set wr_singlescale"])
        freq = np.asarray(frequencies, dtype=float)
        if len(freq) > 1 and np.allclose(np.diff(freq), freq[1]-freq[0], rtol=1e-7):
            lines.extend([f"ac lin {len(freq)} {freq[0]:.16g} {freq[-1]:.16g}",
                          f"wrdata result.txt {expressions}"])
        else:
            for index, frequency in enumerate(freq):
                lines.extend([f"ac lin 1 {frequency:.16g} {frequency:.16g}",
                              f"wrdata result.txt {expressions}"])
                if index == 0:
                    lines.extend(["set appendwrite", "unset wr_vecnames"])
        data = self._execute_matrix(path, lines)
        if data.shape != (len(freq), 1 + 8*len(branches)):
            raise RuntimeError(f"Unexpected AC shape {data.shape} at {path}")
        if not np.allclose(data[:, 0], freq, rtol=1e-8):
            raise RuntimeError(f"Wrong AC frequency grid at {path}")
        updates = []
        cv_values = {}
        for view, row_index, branch_index in mapping:
            current = data[:, 1+8*branch_index:1+8*(branch_index+1)]
            current = current[:, 0::2] + 1j*current[:, 1::2]
            if category == "cv":
                omega = 2*np.pi*freq[0]
                caps = {"cv_cgd": current[0, 2].imag/omega,
                        "cv_cgs": current[0, 0].imag/omega,
                        "cv_cds": current[0, 1].imag/omega}
                values = cv_values.setdefault(view["id"], np.empty(len(view["rows"])))
                values[row_index] = caps[view["family"]]
            else:
                y = -current.reshape(len(freq), 2, 2).transpose(0, 2, 1)
                z0 = self._s_impedance(view)
                ports = self._s_ports(view)
                if ports == ["d", "g"]:
                    y = y[:, ::-1, ::-1]
                elif ports != ["g", "d"]:
                    raise ValueError(f"Unsupported S port order: {ports}")
                identity = np.eye(2)[None, :, :]
                s = np.linalg.solve((identity + z0*y).transpose(0, 2, 1),
                                    (identity - z0*y).transpose(0, 2, 1)).transpose(0, 2, 1)
                pairs = view["simulation"]["sparameters"]["complex_column_pairs"]
                for name, (real_column, imaginary_column) in pairs.items():
                    i, j = int(name[1])-1, int(name[2])-1
                    updates.append((view["id"], real_column, s[:, i, j].real))
                    updates.append((view["id"], imaginary_column, s[:, i, j].imag))
        updates.extend((view_id, 1, values) for view_id, values in cv_values.items())
        return updates

    def _pulse_group(self, parameters, path, key, views):
        _, temperature, flags, _ = key
        effective, lines = self._model_header(
            parameters, temperature, flags, "Case1 explicit drain pulse")
        lines[-1] = (".options reltol=1e-4 abstol=1e-12 vntol=1e-6 gmin=1e-12 "
                     "method=gear maxord=2 itl4=200 num_threads=1")
        stop = 0.0
        output_step = 1e-6
        for index, view in enumerate(views):
            device = view["simulation"]["device"]
            protocol = view["simulation"]["pulse_protocol"]
            pulse_names = ("initial_V", "pulsed_V", "delay_s", "first_edge_s",
                           "second_edge_s", "pulse_width_s", "period_s")
            waveform = " ".join(f"{float(protocol[name]):.16g}" for name in pulse_names)
            lines.extend([
                f"Vd{index} d{index} 0 dc={protocol['initial_V']:.16g} PULSE({waveform})",
                f"Vg{index} g{index} 0 {protocol['gate_V']:.16g}",
                self._instance(index, device, effective, f"d{index}", f"g{index}")])
            stop = max(stop, float(protocol["stop_s"]),
                       float(np.asarray(view["rows"])[-1, 0]))
            output_step = min(output_step, float(protocol["output_step_s"]))
        expressions = " ".join(f"i(vd{index}) v(d{index}) v(g{index})"
                               for index in range(len(views)))
        lines.extend([".control", f"pre_osdi {self.osdi}",
                      "set numdgt=16", "set wr_vecnames", "set wr_singlescale",
                      f"tran {output_step:.16g} {stop:.16g} 0 {output_step*.1:.16g}",
                      f"wrdata result.txt {expressions}"])
        data = self._execute_matrix(path, lines)
        if data.shape[1] != 1+3*len(views) or not np.isfinite(data).all():
            raise RuntimeError(f"Unexpected transient output shape {data.shape} at {path}")
        updates = []
        for index, view in enumerate(views):
            times = np.asarray(view["rows"], dtype=float)[:, 0]
            if times[0] < data[0, 0]-1e-15 or times[-1] > data[-1, 0]+1e-15:
                raise CandidateSimulationFailure(f"Transient does not cover view time grid at {path}")
            predicted = {
                "id": -np.interp(times, data[:, 0], data[:, 1+3*index]),
                "vdq": np.interp(times, data[:, 0], data[:, 2+3*index]),
                "vgq": np.interp(times, data[:, 0], data[:, 3+3*index])}
            for column in view["columns"]:
                if column["role"] != "axis":
                    updates.append((view["id"], column["index"],
                                    predicted[column["name"].lower()]))
        return updates


# Keep imports from previously published task entry points compatible.
Case1Ngspice = NgspiceBackend
