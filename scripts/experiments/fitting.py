#!/usr/bin/env python3
"""Shared GaN single-plan numerical fitting with graph-level RMS objective."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import least_squares

from metrics import (AGGREGATION, SCORING_PROFILE, SOURCE_HEADERS_IDVG_LOG_PROFILE,
                           residual_size, residuals as metric_residuals, score as metric_score,
                           scoring_view_metadata, scoring_profile as resolve_scoring_profile)
from solvers import ProgressWindow, ViewRMSLayout, bounded_irls

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def select_views(manifest, selection):
    known_families = {view["family"] for view in manifest["views"]}
    unknown_families = set(selection.get("families", [])) - known_families
    if unknown_families:
        raise ValueError("Unknown simulation families: " + ", ".join(sorted(unknown_families))
                         + ". Select id_vg to include both its linear and derived log scoring views.")
    requested_ids = selection.get("view_ids", [])
    unknown = set(requested_ids) - {view["id"] for view in manifest["views"]}
    if unknown:
        raise ValueError("Unknown requested view IDs: " + ", ".join(sorted(unknown)))
    views = []
    for original in manifest["views"]:
        if selection.get("view_ids") and original["id"] not in selection["view_ids"]:
            continue
        if selection.get("auxiliary") is not None and original["auxiliary"] != selection["auxiliary"]:
            continue
        if selection.get("families") and original["family"] not in selection["families"]:
            continue
        device = original["simulation"]["device"]
        if any(not math.isclose(device[k], float(v), rel_tol=1e-9, abs_tol=1e-15)
               for k, v in selection.get("device", {}).items()):
            continue
        view = copy.deepcopy(original)
        stride = selection.get("strides", {}).get(view["family"], selection.get("stride", 1))
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("Selection stride must be a positive integer")
        rows = view["rows"][::stride]
        if selection.get("x_bounds") and view["family"] in selection["x_bounds"]:
            lo, hi = selection["x_bounds"][view["family"]]
            rows = [row for row in rows if lo <= row[0] <= hi]
        if not rows:
            raise ValueError("Selection made an empty measured sweep")
        view["rows"] = rows
        view["simulation"]["axis"]["values"] = [row[0] for row in rows]
        views.append(view)
    omitted = set(requested_ids) - {view["id"] for view in views}
    if omitted:
        raise ValueError("Explicit view_ids conflict with selection filters; remove the conflicting filters or revise the IDs: "
                         + ", ".join(sorted(omitted)))
    if not views:
        raise ValueError("No measured views selected")
    return views


def resolved_selection(manifest, views):
    """Disclose the effective fit scope after filters, strides and row bounds."""
    profile = resolve_scoring_profile(manifest)
    scoring_views = scoring_view_metadata(views, profile=profile)
    formal = {view["id"]: view for view in manifest["views"] if not view["auxiliary"]}
    selected_formal = {view["id"]: view for view in views if not view["auxiliary"]}
    covers_formal_ids = bool(formal) and set(formal) <= set(selected_formal)
    # Matching source IDs alone does not make a strided or cropped fit full coverage.
    covers_full_formal = covers_formal_ids and all(
        np.array_equal(selected_formal[name]["rows"], view["rows"])
        for name, view in formal.items()
    )
    known = {view["id"]: view for view in manifest["views"]}
    selected_known = {view["id"]: view for view in views}
    covers_full_known = set(known) == set(selected_known) and all(
        np.array_equal(selected_known[name]["rows"], view["rows"])
        for name, view in known.items())
    auxiliary_sources = sum(view["auxiliary"] for view in views)
    return {
        "scoring_profile": profile,
        "source_views": len(views),
        "formal_sources": len(selected_formal),
        "auxiliary_sources": auxiliary_sources,
        "derived_log_views": sum(view["transform"] == "log10_floor" for view in scoring_views),
        "formal_scoring_views": sum(not view["auxiliary"] for view in scoring_views),
        "auxiliary_scoring_views": sum(view["auxiliary"] for view in scoring_views),
        "selected_scoring_views": len(scoring_views),
        "manifest_formal_sources": len(formal),
        "manifest_formal_scoring_views": len(scoring_view_metadata(list(formal.values()), profile=profile)) if formal else 0,
        "covers_all_formal_sources": covers_formal_ids,
        "covers_full_formal": covers_full_formal,
        "covers_full_known": covers_full_known,
        "selected_fit_mean_is_full_joint": covers_full_known,
        "selected_fit_mean_is_full_formal": covers_full_formal and not auxiliary_sources,
        "mean_label": "selected_fit_mean",
        "mean_unit": "fraction",
        "mean_definition": (
            ("equal mean RMS-MAXY over selected linear and derived log views, including "
             if profile in (SCORING_PROFILE, SOURCE_HEADERS_IDVG_LOG_PROFILE) else
             "equal mean RMS-MAXY over selected source headers, including ")
            + "selected auxiliary views; excludes signed-asinh search loss; full formal "
            "acceptance is reported separately in score.scored"
        ),
    }


def validate_residual_options(options=None):
    """Validate the one optional search auxiliary; formal scoring stays fixed."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("Task residual options must be an object")
    if "weights" in options:
        raise ValueError("Graph RMS objective cannot include family weights")
    unknown = set(options) - {"aggregation", "asinh"}
    if unknown:
        raise ValueError("Unknown Task residual options: " + ", ".join(sorted(unknown)))
    if options.get("aggregation", AGGREGATION) != AGGREGATION:
        raise ValueError("Use the current pooled-per-view RMS objective")
    validated = {"aggregation": AGGREGATION}
    if "asinh" not in options:
        return validated
    asinh = options["asinh"]
    if not isinstance(asinh, dict) or set(asinh) != {"id_vg"}:
        raise ValueError("Signed asinh supports only an explicit id_vg configuration")
    config = asinh["id_vg"]
    if not isinstance(config, dict) or set(config) != {"weight", "floor_ratio"}:
        raise ValueError("Id-Vg asinh requires exactly weight and floor_ratio")
    for name, value in config.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Asinh {name} must be a finite real number")
    if config["weight"] <= 0:
        raise ValueError("Asinh weight must be positive")
    if not 0 < config["floor_ratio"] <= 1:
        raise ValueError("Asinh floor_ratio must be in (0, 1]")
    validated["asinh"] = {"id_vg": {key: float(config[key]) for key in ("weight", "floor_ratio")}}
    return validated


def residual_definition(views, options=None, *, profile=None):
    """Describe fixed reference scales and residual size before any prediction."""
    options = validate_residual_options(options)
    profile = resolve_scoring_profile(views, profile)
    base_size = residual_size(views, profile=profile)
    definition = {
        "aggregation": AGGREGATION,
        "scoring_profile": profile,
        "base_definition": ("mean RMS-MAXY over the selected linear and derived log views"
                            if profile in (SCORING_PROFILE, SOURCE_HEADERS_IDVG_LOG_PROFILE) else
                            "mean RMS-MAXY over the selected source headers"),
        "base_residual_size": base_size,
        "auxiliary_residual_size": 0,
        "residual_size": base_size,
        "asinh": None,
    }
    if "asinh" not in options:
        return definition
    config = options["asinh"]["id_vg"]
    curves = []
    for view in views["views"] if isinstance(views, dict) else views:
        if view["family"] != "id_vg":
            continue
        measured = np.asarray(view["rows"], dtype=float)
        for curve in view["curves"]:
            if curve["role"] != "response":
                continue
            reference = measured[:, curve["column_index"]]
            peak = float(np.max(np.abs(reference)))
            scale = peak * config["floor_ratio"]
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("Signed asinh requires a positive finite reference-curve scale: " + curve["id"])
            curves.append({
                "source_view_id": view["id"], "curve_id": curve["id"],
                "column_index": curve["column_index"], "point_count": len(reference),
                "reference_peak_A": peak, "scale_A": scale,
            })
    if not curves:
        raise ValueError("Signed asinh requires an actually selected Id-Vg source view")
    extra_size = sum(curve["point_count"] for curve in curves)
    definition.update({
        "aggregation": "pooled_view_rms_plus_signed_asinh_mean_curve_mse",
        "auxiliary_residual_size": extra_size,
        "residual_size": base_size + extra_size,
        "asinh": {
            "family": "id_vg", **config, "current_unit": "A",
            "transform": "asinh(Id_A / scale_A)",
            "scale_definition": "MAXABS(reference curve in A) * floor_ratio; a soft scale, not a current clamp",
            "support": "all response samples of actually selected Id-Vg source views",
            "mask_depends_on_prediction": False,
            "loss_definition": "weight * mean_selected_IdVg_curves(mean_samples((asinh(prediction/scale_A) - asinh(reference/scale_A))^2))",
            "curve_count": len(curves), "point_count": extra_size, "curves": curves,
        },
    })
    return definition


def residual_vector(views, predictions, options=None, *, profile=None):
    profile = resolve_scoring_profile(views, profile)
    definition = residual_definition(views, options, profile=profile)
    base = np.asarray(metric_residuals(views, predictions, profile=profile), dtype=float)
    auxiliary = definition["asinh"]
    if auxiliary is None:
        return base
    selected = views["views"] if isinstance(views, dict) else views
    reference = {view["id"]: np.asarray(view["rows"], dtype=float) for view in selected}
    predicted = {view["id"]: np.asarray(predictions[view["id"]], dtype=float) for view in selected}
    blocks = [base]
    # Keep the historical signed, per-curve reference-scale transform. Average
    # its MSE across selected curves so weight does not depend on curve count.
    for curve in auxiliary["curves"]:
        name, column, scale = curve["source_view_id"], curve["column_index"], curve["scale_A"]
        delta = (np.arcsinh(predicted[name][:, column] / scale)
                 - np.arcsinh(reference[name][:, column] / scale))
        factor = math.sqrt(auxiliary["weight"] / (auxiliary["curve_count"] * curve["point_count"]))
        blocks.append(factor * delta)
    result = np.concatenate(blocks)
    if not np.isfinite(result).all():
        raise ValueError("Signed asinh search residual is nonfinite")
    return result


def _residual_loss_components(vector, definition):
    base_size = definition["base_residual_size"]
    base = float(np.dot(vector[:base_size], vector[:base_size]))
    weighted = float(np.dot(vector[base_size:], vector[base_size:]))
    auxiliary = definition["asinh"]
    return {
        "base_selected_view_mean_rms": base,
        "signed_asinh_mean_curve_mse": weighted / auxiliary["weight"] if auxiliary else None,
        "weighted_signed_asinh_mse": weighted,
        "search_loss": float(np.dot(vector, vector)),
    }


def residual_loss_components(views, predictions, options=None, *, profile=None):
    """Pure saved-response analysis for choosing a declared auxiliary weight."""
    definition = residual_definition(views, options, profile=profile)
    vector = residual_vector(views, predictions, options, profile=profile)
    return _residual_loss_components(vector, definition)


def quick_score(views, predictions, *, profile=None):
    """Summarize the selected views; per-curve values remain diagnostics only."""
    report = metric_score(views, predictions, profile=profile)
    per_view = report["per_view"]
    errors = [view["rms_maxy"] for view in per_view]
    domains = {}
    for view in per_view:
        key = ("aux_" if view["auxiliary"] else "") + view["family"]
        domains.setdefault(key, []).append(view["rms_maxy"])
    return {
        "aggregation": AGGREGATION, "scoring_profile": report["metric_version"], "view_count": len(per_view),
        "curve_count": len(report["per_curve"]),
        "mean": math.fsum(errors) / len(errors), "worst": max(errors),
        "selected_fit_mean": math.fsum(errors) / len(errors),
        "domains": {name: {"count": len(values), "mean": math.fsum(values) / len(values),
                            "worst": max(values)} for name, values in domains.items()},
        "views": per_view, "curve_diagnostics": report["curve_diagnostics"],
        "formal": report["scored"], "auxiliary": report["auxiliary"], "joint": report["joint"],
    }


class PhaseDeadline(Exception):
    pass


class FiniteDifferenceUnavailable(Exception):
    pass


class LowYieldStop(Exception):
    pass


def validate_solver_options(plan):
    solver = plan.get("solver", "least_squares")
    mode = plan.get("difference_mode", "fixed")
    if solver not in {"least_squares", "bounded_irls", "auto"}:
        raise ValueError("solver must be least_squares, bounded_irls or auto")
    if mode not in {"fixed", "response_scaled"}:
        raise ValueError("difference_mode must be fixed or response_scaled")
    limit = plan.get("max_nfev", 60)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("max_nfev must be a positive integer")
    parallel = plan.get("parallel_differences", True)
    if not isinstance(parallel, bool):
        raise ValueError("parallel_differences must be a boolean")
    progress = {"window_seconds": 300.0, "relative_gain": 1e-3, "absolute_gain": 1e-8}
    supplied = plan.get("progress", {})
    if not isinstance(supplied, dict) or set(supplied) - progress.keys():
        raise ValueError("progress accepts window_seconds, relative_gain and absolute_gain")
    progress.update(supplied)
    for name, value in progress.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("progress values must be finite and positive: " + name)
    return {"solver": solver, "difference_mode": mode,
            "parallel_differences": parallel, "progress": progress}


def run_fit(root, phase, card, evaluator):
    from ngspice_backend import CandidateSimulationFailure
    folder = root / "phases" / phase["name"]
    folder.mkdir(parents=True, exist_ok=False)
    manifest = read(root / "input/manifest.json")
    profile = resolve_scoring_profile(manifest)
    phase = {**phase, **validate_solver_options(phase),
             "residual": validate_residual_options(phase.get("residual"))}
    views = select_views(manifest, phase["selection"])
    phase["resolved_selection"] = resolved_selection(manifest, views)
    objective_definition = residual_definition(views, phase["residual"], profile=profile)
    source_sizes = {view["id"]: len(view["rows"]) * sum(
        curve["role"] == "response" for curve in view["curves"]) for view in views}
    scoring_views = scoring_view_metadata(views, profile=profile)
    layout = ViewRMSLayout([source_sizes[view["source_view_id"]] for view in scoring_views])
    full_formal = phase["resolved_selection"]["covers_full_formal"]
    full_joint = phase["resolved_selection"]["covers_full_known"]
    formal_blocks, offset = [], 0
    for view, size in zip(scoring_views, layout.sizes):
        if not view["auxiliary"]:
            formal_blocks.append((offset, offset + size))
        offset += size
    if objective_definition["asinh"] is not None:
        phase["search_objective"] = objective_definition
    names = phase["parameters"]
    if not names or len(set(names)) != len(names):
        raise ValueError("A fit requires distinct, explicitly selected parameters")
    supplied_bounds = phase.get("bounds", {})
    if set(supplied_bounds) != set(names):
        raise ValueError("Explicit bounds are required for every selected parameter")
    space = {name: {"lower": limits[0], "upper": limits[1]}
             for name, limits in supplied_bounds.items()}
    transforms, bounds = [], []
    for name in names:
        spec = space[name]
        lo, hi = float(spec["lower"]), float(spec["upper"])
        if not math.isfinite(lo) or not math.isfinite(hi) or not lo < hi:
            raise ValueError("Invalid finite search bounds: " + name)
        explicit_log = name in phase.get("log_parameters", [])
        explicit_linear = name in phase.get("linear_parameters", [])
        if explicit_log and (lo <= 0 or explicit_linear):
            raise ValueError("Log coordinates require a positive, unambiguous range: " + name)
        use_log = explicit_log or (not explicit_linear and lo > 0 and hi / lo > 20)
        transforms.append(use_log)
        bounds.append((math.log(lo), math.log(hi)) if use_log else (lo, hi))
    def encode(values):
        return np.array([(math.log(max(values[n], math.exp(lo))) - lo) / (hi - lo) if log
                         else (values[n] - lo) / (hi - lo)
                         for n, log, (lo, hi) in zip(names, transforms, bounds)])
    def decode(x):
        return {n: float(math.exp(lo + v * (hi - lo)) if log else lo + v * (hi - lo))
                for n, log, (lo, hi), v in zip(names, transforms, bounds, x)}
    encoded_initial = encode(card)
    # Evaluate the exact decoded seed before SciPy applies its feasibility inset.
    initial = np.clip(encoded_initial, 0.0, 1.0)
    default_step = float(phase.get("diff_step", 1e-4))
    steps = {name: float(phase.get("diff_steps", {}).get(name, default_step)) for name in names}
    if any(not math.isfinite(step) or not 0 < step <= .5 for step in steps.values()):
        raise ValueError("Normalized finite-difference steps must be finite and in (0, 0.5]")
    decoded_initial = decode(initial)
    for name in names:
        if space[name]["lower"] <= card[name] <= space[name]["upper"]:
            # Preserve the exact supplied physical value, including log roundoff.
            decoded_initial[name] = float(card[name])
    def physical_values(x):
        values = decode(x)
        # A probe changes one coordinate. Preserve every unchanged coordinate
        # exactly, rather than round-tripping its physical value through log().
        for j, name in enumerate(names):
            if x[j] == initial[j]:
                values[name] = decoded_initial[name]
        return values
    clipped_parameters = [name for name in names
                          if not math.isclose(card[name], decoded_initial[name], rel_tol=1e-12, abs_tol=0.0)]
    started = time.monotonic()
    counter = 0
    cache = {}
    prefetched = {}
    failed_keys = {}
    failure_counts = {}
    jacobian_stats = {"calls": 0, "completed_calls": 0, "valid_columns": 0, "rejected_probes": 0,
                      "reversed_columns": 0, "reduced_columns": 0, "zero_columns": 0}
    last_columns = {}
    best = {"loss": math.inf}
    progress = ProgressWindow(phase["progress"]["window_seconds"],
                              phase["progress"]["relative_gain"], phase["progress"]["absolute_gain"])
    progress_boundaries = {"optimizer_candidates": 0, "irls_iterations": 0}
    parallel_capacity = getattr(evaluator, "workers", 1) if (
        phase["parallel_differences"] and callable(getattr(evaluator, "evaluate_batch", None))) else 1
    parallel_stats = {"capacity": parallel_capacity, "batches": 0, "prefetched_evaluations": 0}
    best_x = initial.copy()
    formal_best = None
    joint_best = None
    formal_responses = folder / ("formal-best-responses.npz" if objective_definition["asinh"] or
                                 phase["resolved_selection"]["auxiliary_sources"]
                                 else "best_responses.npz")
    joint_responses = folder / ("joint-best-responses.npz" if objective_definition["asinh"]
                                else "best_responses.npz")
    write(folder / "phase.json", {**phase, "initial_parameters": card, "actual_bounds": {n: space[n] for n in names},
                                 "selected_view_ids": [view["id"] for view in views],
                                 "selected_view_count": len(views),
                                 "decoded_initial": decoded_initial, "initial_clipped": bool(clipped_parameters),
                                 "actual_coordinates": {name: "log" if use_log else "linear" for name, use_log in zip(names, transforms)},
                                 "clipped_parameters": clipped_parameters,
                                 "requested_diff_steps": steps,
                                 "actual_diff_steps": steps if phase["difference_mode"] == "fixed" else None})
    def check_progress(boundary):
        elapsed = time.monotonic() - started
        expired = progress.expired(elapsed)
        with (folder / "progress-boundaries.jsonl").open("a") as stream:
            stream.write(json.dumps({"boundary": boundary, "elapsed_s": elapsed,
                "completed_jacobians": jacobian_stats["completed_calls"],
                **progress_boundaries, "best_loss": best["loss"], "expired": expired}) + "\n")
        if expired:
            raise LowYieldStop()

    def completed_optimizer_candidate(role):
        # 首评和可行性微移不算联合优化步；求导内部只受总硬截止约束。
        if role == "optimizer" and jacobian_stats["completed_calls"] > 0:
            progress_boundaries["optimizer_candidates"] += 1
            check_progress("completed_optimizer_candidate")

    def objective(x, *, role="optimizer"):
        nonlocal counter, best, best_x, formal_best, joint_best
        key = tuple(float(value) for value in x)
        # 已完成的批量响应必须全部记账并留优，再检查是否继续计算。
        if key not in prefetched:
            elapsed = time.monotonic() - started
            if elapsed > phase.get("seconds", 900) and best["loss"] < math.inf:
                raise PhaseDeadline()
        if key in cache:
            return cache[key]
        selected_values = physical_values(x)
        candidate = {**card, **selected_values}
        at = time.monotonic()
        saved = prefetched.pop(key, None)
        raw_path = None
        try:
            if saved is None:
                predictions = evaluator.evaluate(candidate, views)
                raw_path = getattr(evaluator, "last_evaluation_dir", None)
            else:
                raw_path = saved["raw_evaluation_dir"]
                if saved["error"] is not None:
                    raise saved["error"]
                predictions = saved["predictions"]
        except (CandidateSimulationFailure, subprocess.TimeoutExpired) as error:
            counter += 1
            status = "candidate_timeout" if isinstance(error, subprocess.TimeoutExpired) else "candidate_simulation_failed"
            failed_keys[key] = status
            failure_counts[status] = failure_counts.get(status, 0) + 1
            entry = {"evaluation": counter, "status": status, "error": str(error), "evaluation_role": role,
                     "elapsed_s": time.monotonic() - started, "parameters": selected_values}
            with (folder / "trajectory.jsonl").open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            # Derived log and opt-in asinh blocks share one fixed reference support.
            size = objective_definition["residual_size"]
            # This is only a search penalty; failed responses never enter a score or saved best card.
            penalty = np.full(size, 1000 / math.sqrt(size))
            cache[key] = penalty
            if len(cache) > 256:
                failed_keys.pop(next(iter(cache)), None)
                cache.pop(next(iter(cache)))
            completed_optimizer_candidate(role)
            return penalty
        failed_keys.pop(key, None)
        residual = residual_vector(views, predictions, phase.get("residual"), profile=profile)
        loss = float(np.dot(residual, residual))
        base_size = objective_definition["base_residual_size"]
        base_mean = float(np.dot(residual[:base_size], residual[:base_size]))
        counter += 1
        entry = {"evaluation": counter, "loss": loss, "evaluation_role": role,
                 "base_selected_view_mean_rms": base_mean,
                 "elapsed_s": time.monotonic() - started,
                 "simulation_s": saved["simulation_s"] if saved else time.monotonic() - at,
                 "parameters": selected_values}
        if raw_path is not None:
            entry["raw_evaluation_dir"] = str(raw_path)
        if objective_definition["asinh"] is not None:
            entry["loss_components"] = _residual_loss_components(residual, objective_definition)
        with (folder / "trajectory.jsonl").open("a") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        search_improved = loss < best["loss"]
        formal_mean = (math.fsum(float(np.dot(residual[start:end], residual[start:end]))
                                 for start, end in formal_blocks) * len(scoring_views) / len(formal_blocks)
                       if formal_blocks else None)
        if not phase["resolved_selection"]["auxiliary_sources"]:
            formal_mean = base_mean
        formal_improved = full_formal and (
            formal_best is None or formal_mean < formal_best["formal_selection_loss"])
        joint_improved = full_joint and (
            joint_best is None or base_mean < joint_best["base_selected_view_mean_rms"])
        scored = quick_score(views, predictions, profile=profile) if (
            search_improved or formal_improved or joint_improved) else None
        if search_improved:
            best = {**entry, "parameters": candidate, "score": scored}
            best_x = np.array(x, copy=True)
            write(folder / "best.json", best)
            np.savez_compressed(folder / "best_responses.npz", **{k: np.asarray(v) for k, v in predictions.items()})
            print(json.dumps({"phase": phase["name"], "evaluation": counter, "loss": loss,
                              "mean_pct": best["score"]["mean"] * 100,
                              "selected_fit_mean": best["score"]["selected_fit_mean"],
                              "selected_scoring_views": phase["resolved_selection"]["selected_scoring_views"],
                              "selected_fit_mean_is_full_formal": phase["resolved_selection"]["selected_fit_mean_is_full_formal"],
                              "formal_mean_pct": scored["formal"]["mean_rms_maxy"] * 100 if scored["formal"]["view_count"] else None,
                              "auxiliary_mean_pct": scored["auxiliary"]["mean_rms_maxy"] * 100 if scored["auxiliary"]["view_count"] else None,
                              "joint_mean_pct": scored["joint"]["mean_rms_maxy"] * 100,
                              "selected_fit_mean_is_full_joint": full_joint,
                              "worst_pct": best["score"]["worst"] * 100,
                              "elapsed_s": entry["elapsed_s"]}), flush=True)
        if formal_improved:
            formal_best = {**entry, "parameters": candidate, "score": scored,
                           "formal_mean_rms": scored["formal"]["mean_rms_maxy"], "mean_unit": "fraction",
                           "formal_selection_loss": formal_mean, "full_formal": True}
            write(folder / "formal-best.json", formal_best)
            if formal_responses.name != "best_responses.npz":
                np.savez_compressed(formal_responses, **{k: np.asarray(v) for k, v in predictions.items()})
        if joint_improved:
            joint_best = {**entry, "parameters": candidate, "score": scored,
                          "joint_mean_rms": scored["joint"]["mean_rms_maxy"],
                          "mean_unit": "fraction", "full_joint": True}
            write(folder / "joint-best.json", joint_best)
            if joint_responses.name != "best_responses.npz":
                np.savez_compressed(joint_responses, **{k: np.asarray(v) for k, v in predictions.items()})
        progress.observe(best["loss"], time.monotonic() - started)
        cache[key] = residual
        if len(cache) > 256:
            failed_keys.pop(next(iter(cache)), None)
            cache.pop(next(iter(cache)))
        completed_optimizer_candidate(role)
        return residual
    def jacobian(x, *, transform=None, step_scale=1.0):
        base = objective(x, role="jacobian_base")
        base_values = physical_values(x)
        if tuple(float(value) for value in x) in failed_keys:
            raise FiniteDifferenceUnavailable("Cannot differentiate an invalid candidate")
        if transform is not None:
            base = transform(base)
        jacobian_stats["calls"] += 1
        def first_step(j, name):
            step = steps[name] * step_scale
            if phase["difference_mode"] == "response_scaled":
                lo, hi = bounds[j]
                if transforms[j]:
                    step = min(step, math.log1p(0.05) / (hi - lo))
                else:
                    local_scale = max(abs(base_values[name]), (hi - lo) * 1e-6)
                    step = min(step, 0.05 * local_scale / (hi - lo))
            return step

        if parallel_capacity > 1:
            probes = {}
            for j, name in enumerate(names):
                step = first_step(j, name)
                shifted = np.array(x, copy=True)
                shifted[j] += step if x[j] + step <= 1 else -step
                key = tuple(float(value) for value in shifted)
                if 0 <= shifted[j] <= 1 and shifted[j] != x[j] and key not in cache:
                    probes[key] = shifted
            if probes:
                cards = [{**card, **physical_values(probe)} for probe in probes.values()]
                prefetched.update(zip(probes, evaluator.evaluate_batch(cards, views)))
                parallel_stats["batches"] += 1
                parallel_stats["prefetched_evaluations"] += len(probes)
                for probe in probes.values():
                    objective(probe, role="jacobian_probe")
        columns = []
        for j, name in enumerate(names):
            requested_step = steps[name] * step_scale
            step = first_step(j, name)
            responsive = phase["difference_mode"] == "response_scaled"
            preferred = 1 if x[j] + step <= 1 else -1
            rejected = []
            chosen, agreement, checks = None, None, 0

            def probe(delta):
                shifted = np.array(x, copy=True)
                shifted[j] += delta
                delta = float(shifted[j] - x[j])
                if not 0 <= shifted[j] <= 1 or delta == 0:
                    return None
                value = objective(shifted, role="jacobian_probe")
                failure = failed_keys.get(tuple(float(value) for value in shifted))
                if failure:
                    rejected.append({"delta": delta, "reason": failure})
                    jacobian_stats["rejected_probes"] += 1
                    return None
                if transform is not None:
                    value = transform(value)
                # Failed-candidate penalties never become derivative columns.
                return {"column": (value - base) / delta, "shifted": shifted,
                        "delta": delta, "change": float(np.linalg.norm(value - base))}

            for reduction in range(8):
                stable = False
                for direction in (preferred, -preferred):
                    candidate = probe(direction * step * 0.5 ** reduction)
                    if candidate is None:
                        continue
                    if not responsive:
                        chosen, stable = candidate, True
                        break
                    # If the scale cap made an exactly invisible probe, expand
                    # toward the requested scale before calling it unresponsive.
                    if candidate["change"] == 0 and reduction == 0:
                        for multiplier in (4.0, 16.0, requested_step / step):
                            expanded = min(requested_step, step * multiplier)
                            if expanded <= abs(candidate["delta"]):
                                continue
                            larger = probe(direction * expanded)
                            if larger is not None:
                                candidate = larger
                            if candidate["change"] > 0:
                                break
                    half = probe(candidate["delta"] * 0.5)
                    if half is None:
                        if chosen is None:
                            chosen = candidate
                        continue
                    checks += 1
                    denominator = max(float(np.linalg.norm(candidate["column"])),
                                      float(np.linalg.norm(half["column"])), np.finfo(float).tiny)
                    mismatch = float(np.linalg.norm(candidate["column"] - half["column"])) / denominator
                    if agreement is None or mismatch < agreement:
                        chosen, agreement = half, mismatch
                    if mismatch <= 0.25:
                        stable = True
                        break
                if stable:
                    break
            column = chosen["column"] if chosen is not None else None
            if chosen is not None:
                delta = chosen["delta"]
                probe_values = physical_values(chosen["shifted"])
                physical_delta = probe_values[name] - base_values[name]
                jacobian_stats["valid_columns"] += 1
                jacobian_stats["reversed_columns"] += (delta > 0) != (preferred > 0)
                jacobian_stats["reduced_columns"] += abs(delta) < requested_step * (1 - 1e-10)
                jacobian_stats["zero_columns"] += not np.any(column)
                last_columns[name] = {"signed_step": delta, "requested_step": requested_step,
                                      "difference_mode": phase["difference_mode"],
                                      "residual_basis": "raw_normalized_view_errors" if transform is not None else "mean_rms_objective",
                                      "physical_before": base_values[name],
                                      "physical_after": probe_values[name],
                                      "physical_delta": physical_delta,
                                      "physical_relative_delta": (abs(physical_delta / base_values[name])
                                                                  if base_values[name] else None),
                                      "unchanged_coordinates_preserved": all(
                                          probe_values[other] == base_values[other]
                                          for other in names if other != name),
                                      "residual_change_norm": chosen["change"],
                                      "derivative_norm": float(np.linalg.norm(column)),
                                      "scale_checks": checks, "relative_derivative_disagreement": agreement,
                                      "difference_quality": ("fixed_requested_scale" if not responsive else
                                                             "consistent_scales" if agreement is not None and agreement <= 0.25
                                                             else "unresolved_scale_dependence")}
            with (folder / "jacobian-probes.jsonl").open("a") as stream:
                stream.write(json.dumps({"parameter": name, "evaluation": counter,
                                         "accepted": last_columns.get(name) if column is not None else None,
                                         "rejected": rejected}) + "\n")
            if column is None:
                raise FiniteDifferenceUnavailable("No feasible finite difference for " + name)
            columns.append(column)
        matrix = np.stack(columns, axis=1)
        jacobian_stats["completed_calls"] += 1
        return matrix
    stop = "completed"
    optimizer = None
    derivative_failure = None
    applied_solvers, optimizer_runs, stagnation_evidence = [], [], []

    def run_irls():
        before, before_jacobian = counter, jacobian_stats["calls"]
        applied_solvers.append("bounded_irls")

        def record_iteration(entry):
            with (folder / "irls-iterations.jsonl").open("a") as stream:
                stream.write(json.dumps({**entry, "evaluation": counter,
                                         "elapsed_s": time.monotonic() - started}, allow_nan=False) + "\n")
            progress_boundaries["irls_iterations"] += 1
            check_progress("completed_irls_iteration")

        result = bounded_irls(objective, jacobian, lambda: (best_x.copy(), best["loss"]), layout,
                              max_iterations=phase.get("max_nfev", 60), record=record_iteration,
                              relative_gain=phase["progress"]["relative_gain"],
                              absolute_gain=phase["progress"]["absolute_gain"])
        result.update(nfev=counter - before, njev=jacobian_stats["calls"] - before_jacobian,
                      evaluation_limit_semantics="max_nfev limits IRLS major iterations; phase seconds limits all probes and trials")
        optimizer_runs.append({"solver": "bounded_irls", **result})
        return result

    try:
        initial_residual = objective(initial, role="initial")
        if not math.isfinite(best["loss"]):
            raise RuntimeError("No successful candidate: initial card evaluation failed")
        initial_loss = float(np.dot(initial_residual, initial_residual))
        if phase["solver"] == "bounded_irls":
            optimizer = run_irls()
            stop = optimizer["message"]
        else:
            applied_solvers.append("least_squares")
            result = least_squares(objective, initial, jac=jacobian, bounds=(np.zeros(len(names)), np.ones(len(names))),
                                   max_nfev=phase.get("max_nfev", 60), x_scale="jac", ftol=phase.get("ftol", 1e-7),
                                   xtol=phase.get("xtol", 1e-7), gtol=phase.get("gtol", 1e-7))
            stop = str(result.message)
            optimizer = {"status": int(result.status), "success": bool(result.success),
                         "nfev": int(result.nfev), "njev": int(result.njev),
                         "optimality": float(result.optimality)}
            optimizer_runs.append({"solver": "least_squares", "message": stop, **optimizer})
            if result.status in {2, 3, 4} and result.optimality > phase.get("gtol", 1e-7):
                stagnation_evidence.append({"kind": "step_or_cost_stop_with_remaining_gradient",
                                            "status": int(result.status), "njev": int(result.njev),
                                            "optimality": float(result.optimality),
                                            "scope": "current card, selected views, coordinates and local solver"})
                if phase["solver"] == "auto":
                    optimizer = run_irls()
                    stop = optimizer["message"]
    except PhaseDeadline:
        stop = "phase_time_limit_best_preserved"
    except LowYieldStop:
        stop = "low_yield_window_best_preserved"
    except FiniteDifferenceUnavailable as error:
        stop = "finite_difference_unavailable"
        derivative_failure = str(error)
    if not math.isfinite(best["loss"]):
        raise RuntimeError("No successful candidate")
    best_coordinate = encode(best["parameters"])
    changes = {name: float(best_coordinate[j] - initial[j]) for j, name in enumerate(names)}
    diagnostics = {
        "optimizer": optimizer, "derivative_failure": derivative_failure,
        "requested_solver": phase["solver"], "applied_solvers": applied_solvers,
        "optimizer_runs": optimizer_runs, "difference_mode": phase["difference_mode"],
        "last_started_solver": applied_solvers[-1] if applied_solvers else None,
        "last_completed_solver": optimizer_runs[-1]["solver"] if optimizer_runs else None,
        "optimizer_summary_scope": "last completed solver; an interrupted later method remains in applied_solvers",
        "stagnation_evidence": stagnation_evidence,
        "termination_scope": "local numerical method; this receipt does not establish a physical model limit",
        "candidate_evaluations": {"successful": counter - sum(failure_counts.values()),
                                  "failed": sum(failure_counts.values()), **failure_counts},
        "jacobian": {**jacobian_stats, "last_columns": last_columns},
        "parallel_differences": parallel_stats,
        "progress": {**phase["progress"], "last_material_elapsed_s": progress.anchor_time,
                     "anchor_loss": progress.anchor_loss, **progress_boundaries,
                     "check_scope": "completed optimizer candidate after a full Jacobian, or complete IRLS iteration"},
        "initial_loss": initial_loss, "best_loss_reduction": initial_loss - best["loss"],
        "best_evaluation_role": best["evaluation_role"],
        "best_candidate_scope": "search objective best; normalized changes and loss reductions refer to this card",
        "normalized_parameter_changes": changes,
        "max_normalized_parameter_change": max(abs(value) for value in changes.values()),
        "within_one_difference_step_of_bound": [name for j, name in enumerate(names)
                                                if min(best_coordinate[j], 1 - best_coordinate[j]) <= steps[name]],
    }
    if stop == "phase_time_limit_best_preserved":
        diagnostics["numerical_status"] = "phase_budget_exhausted"
    elif derivative_failure:
        diagnostics["numerical_status"] = "derivative_unavailable"
    elif last_columns and not any(column["derivative_norm"] for column in last_columns.values()):
        diagnostics["numerical_status"] = "no_observable_response_at_probe_scale"
    elif stop in {"irls_no_accepted_progress", "low_yield_window_best_preserved"} or (stagnation_evidence and phase["solver"] != "auto"):
        diagnostics["numerical_status"] = "local_stagnation"
    else:
        diagnostics["numerical_status"] = "local_solver_completed"
    if best["evaluation_role"] == "jacobian_probe":
        diagnostics["stagnation_evidence"].append({"kind": "best_is_finite_difference_probe",
                                                  "max_normalized_parameter_change": diagnostics["max_normalized_parameter_change"],
                                                  "scope": "probe improvement is not proof of a fully optimized coupled block"})
    if objective_definition["asinh"] is not None:
        diagnostics["search_objective"] = {
            "aggregation": objective_definition["aggregation"],
            "asinh_weight": objective_definition["asinh"]["weight"],
            "asinh_floor_ratio": objective_definition["asinh"]["floor_ratio"],
            "definition_and_reference_scales": str(folder / "phase.json"),
        }
    receipt = {"phase": phase["name"], "stop": stop, "evaluations": counter,
               "objective_aggregation": objective_definition["aggregation"],
               "elapsed_s": time.monotonic() - started, "best": best,
               "resolved_selection": phase["resolved_selection"],
               "selected_fit_mean": best["score"]["selected_fit_mean"],
               "solver_diagnostics": diagnostics}
    if formal_best is not None:
        receipt["formal_best"] = formal_best
        receipt["formal_best_responses_path"] = str(formal_responses)
        receipt["formal_best_path"] = str(folder / "formal-best.json")
    if joint_best is not None:
        receipt["joint_best"] = joint_best
        receipt["joint_best_responses_path"] = str(joint_responses)
        receipt["joint_best_path"] = str(folder / "joint-best.json")
    if objective_definition["asinh"] is not None:
        receipt["search_objective"] = objective_definition
    applied_phase = read(folder / "phase.json")
    applied_phase["actual_diff_steps"] = {name: abs(column["signed_step"]) for name, column in last_columns.items()}
    applied_phase["actual_diff_steps_scope"] = "last accepted Jacobian columns; jacobian-probes.jsonl preserves earlier scales"
    write(folder / "phase.json", applied_phase)
    write(folder / "result.json", receipt)
    write(root / "current.json", {"phase": phase["name"], "parameters": best["parameters"]})
    return best["parameters"]
