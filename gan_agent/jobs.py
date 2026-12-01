"""Execute one GaN numerical job in a host-owned subprocess."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_CODE / "scripts/experiments"))

from fitting import read, resolved_selection, run_fit, select_views, write
from metrics import score
from task_profile import resolve_task, scoring_profile
from task_model import INDUCTANCE_NAMES, manifest_with_model, model_contract, serialize_card
from ngspice_backend import CandidateSimulationFailure, NgspiceBackend

PROTOCOL = "meqlab_pei_mosfet_terminal_cv_v1"


def _arrays(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name].copy() for name in saved.files}


def _cached_candidates(root: Path, parent: dict) -> list[dict]:
    candidates = read(root / "state.json")["candidates"].values()
    return [parent, *(candidate for candidate in candidates if candidate["id"] != parent["id"])]


def _native_view_validity(response_path: Path, ancestors: frozenset[Path] = frozenset()) -> dict[str, bool]:
    response_path = response_path.resolve()
    if response_path in ancestors:
        raise ValueError(f"Native response provenance contains a cycle: {response_path}")
    result_path = response_path.parent / "result.json"
    if not result_path.is_file():
        return {}
    from native_backend import native_view_accepted

    result = read(result_path)
    validity: dict[str, bool] = {}
    # 按实际复用顺序追溯各视图，防止坏数组经一次复制后丢失失败来源。
    for source in result.get("cache_sources", []):
        for name, valid in _native_view_validity(Path(source), ancestors | {response_path}).items():
            validity.setdefault(name, valid)
    if result.get("native_task"):
        for input_path in Path(result["native_task"]).glob("*/input.json"):
            view = read(input_path)["view"]
            # 本次真实补算的视图覆盖此前来源的状态，其他有效响应继续复用。
            validity[view["id"]] = native_view_accepted(input_path.parent)
    return validity


def _cached_responses(candidate: dict, views: list[dict], backend: str, protocol: str = PROTOCOL,
                      model: dict | None = None):
    if candidate.get("backend") != backend or candidate.get("protocol") != protocol:
        return None
    if model is not None and candidate.get("model", {"kind": "asm101"}) != model:
        return None
    path = candidate.get("responses_path")
    if not path:
        return None
    saved = _arrays(path)
    validity = _native_view_validity(Path(path)) if backend == "native" else {}
    arrays = {view["id"]: saved[view["id"]] for view in views
              if view["id"] in saved and validity.get(view["id"], True)}
    if not arrays:
        return None
    return candidate["parameters"], arrays, str(path)


def _fit_candidate(root, job, card, evaluator, manifest, config, details, cache_sources):
    arguments = job["arguments"]
    phase = {**arguments["plan"], "name": job["id"]}
    native = arguments.get("backend", "ngspice") == "native"
    selected = select_views(manifest, phase["selection"])
    if native and (not selected or any(view["family"] != "pulse" for view in selected)):
        raise ValueError("Native fitting currently requires an explicit Pulse-only selection")
    reserve_key = "native_fit_validation_reserve_seconds" if native else "fit_validation_reserve_seconds"
    validation_reserve = float(config.get(reserve_key, 300. if native else 30.))
    if job.get("execution_deadline") is not None:
        available = job["execution_deadline"] - time.time() - validation_reserve
        if available <= 0:
            raise TimeoutError("Worker startup consumed the fit window; full validation time remains reserved")
        phase["seconds"] = min(float(phase["seconds"]), available)
    details["actual_inputs"]["validation_reserve_seconds"] = validation_reserve
    worker_deadline = evaluator.deadline
    evaluator.deadline = time.monotonic() + phase["seconds"]
    try:
        if phase.get("junction_parameterization") is not None:
            from junction_fit import run_conditioned_fit
            card = run_conditioned_fit(root, phase, card, evaluator)
        else:
            card = run_fit(root, phase, card, evaluator)
    finally:
        evaluator.deadline = worker_deadline
    folder = root / "phases" / job["id"]
    receipt_path = folder / "result.json"
    receipt, actual = read(receipt_path), read(folder / "phase.json")
    best_responses = folder / "best_responses.npz"
    evaluator.seed_cache(card, selected, _arrays(best_responses), source=str(best_responses))
    cache_sources.append(str(best_responses))
    selected_fit_mean = receipt["selected_fit_mean"]
    details["validated_candidate_source"] = "search_best"
    from task_profile import candidate_policy

    for group in ("formal", "joint"):
        retained = receipt.get(group + "_best")
        if retained and retained.get("full_" + group):
            details[group + "_best"] = {
                "card_path": receipt[group + "_best_path"],
                "responses_path": receipt[group + "_best_responses_path"],
                "mean_rms_maxy": retained[group + "_mean_rms"],
            }
    group = candidate_policy(manifest)
    retained = receipt.get(group + "_best")
    if retained and retained.get("full_" + group):
        details["search_best"] = {"card_path": str(folder / "best.json"),
                                  "responses_path": str(best_responses),
                                  "selected_fit_mean": receipt["selected_fit_mean"]}
        search_score = receipt["best"]["score"].get(group, {})
        search_mean = search_score.get("mean_rms_maxy", receipt["selected_fit_mean"])
        if retained[group + "_mean_rms"] < search_mean:
            card = retained["parameters"]
            response_path = receipt[group + "_best_responses_path"]
            evaluator.seed_cache(card, selected, _arrays(response_path), source=response_path)
            cache_sources.append(response_path)
            details["validated_candidate_source"] = group + "_best"
            selected_fit_mean = retained["score"]["selected_fit_mean"]
    write(Path(job["output_dir"]) / "attempted-card.json", serialize_card(card, manifest))
    details.update(fit_receipt=str(receipt_path), evaluations=receipt["evaluations"],
                   fit_stop=receipt["stop"], solver_diagnostics=receipt.get("solver_diagnostics"))
    if receipt.get("junction_parameterization"):
        details["junction_parameterization"] = receipt["junction_parameterization"]
    details["actual_inputs"]["phase"] = actual
    details["resolved_selection"] = resolved_selection(manifest, selected)
    details["selected_fit_mean"] = selected_fit_mean
    details["search_selected_fit_mean"] = receipt["selected_fit_mean"]
    requested = arguments.get("execution_contract")
    solver_sequence = receipt.get("solver_diagnostics", {}).get("applied_solvers", [])
    applied_parameters = actual["parameters"]
    if receipt.get("junction_parameterization"):
        applied_parameters = read(folder / "junction-parameterization.json")["requested_plan"]["parameters"]
    applied = {
        "backend": "native" if native else "ngspice",
        "solver_policy": actual.get("solver", "least_squares"),
        "solver": solver_sequence[-1] if solver_sequence else None,
        "solver_sequence": solver_sequence,
        "difference_mode": actual.get("difference_mode", "fixed"),
        "parallel_differences": actual.get("parallel_differences", True),
        "progress": actual.get("progress"),
        "junction_parameterization": (phase.get("junction_parameterization")
                                      if receipt.get("junction_parameterization") else None),
        "parameters": applied_parameters,
        "optimizer_coordinates": actual["parameters"],
        "resolved_selection": resolved_selection(manifest, select_views(manifest, actual["selection"])),
        "residual": actual.get("residual", {}),
        "result_path": str(receipt_path),
    }
    if requested:
        mismatches = [name for name in ("backend", "difference_mode", "junction_parameterization",
                                       "parameters", "resolved_selection", "residual")
                      if requested[name] != applied[name]]
        if requested["solver"] != applied["solver_policy"]:
            mismatches.append("solver_policy")
        for name in ("progress", "parallel_differences"):
            if name in requested and requested[name] != applied[name]:
                mismatches.append(name)
        if mismatches:
            raise ValueError(f"Requested method was not applied: {mismatches}; inspect {receipt_path}")
    details["execution_contract"] = {"schema_version": 1, "requested": requested,
                                     "applied": applied, "verified": requested is not None}
    return card


def execute(root: Path, job: dict, started: float) -> dict:
    output = Path(job["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    config = read(root / "agent.json")
    manifest = resolve_task(read(root / "input/manifest.json"))
    arguments, parent = job["arguments"], job["parent"]
    parent_model = parent.get("model", model_contract(manifest))
    model = arguments.get("proposed_model", parent_model) if job["tool"] == "gan_structure" else parent_model
    manifest = manifest_with_model(manifest, model)
    complete_model = model_contract(manifest)
    series_l = complete_model["kind"] == "asm101_series_l"
    metric = scoring_profile(manifest)
    protocol = manifest["task"]["protocol"]["cv_definition"]
    if config.get("metric", metric) != metric:
        raise ValueError("Worker scoring profile differs from the prepared task")
    all_views = manifest["views"]
    original = parent["parameters"]
    card = {**original, **arguments.get("overrides", {})}
    tool = job["tool"]
    if tool == "gan_structure":
        if arguments["decision"] == "retain_core":
            result = {"status": "completed", "tool": tool, "model": parent_model,
                      "structure_assessment": arguments,
                      "usage": {"numeric_seconds": time.monotonic() - started}}
            write(output / "result.json", result)
            return result
        # A structural test never changes an ASM core parameter.
        card = {name: value for name, value in original.items() if name not in INDUCTANCE_NAMES}
        card.update(arguments.get("inductances_H", {}))
        # Pair the intervention with the same saved card and actual response evidence.
        baseline_card = read(parent["card_path"])
        baseline_report = read(parent["score_path"])
        if (baseline_card.get("parameters") != original
                or baseline_card.get("model", {"kind": "asm101"}) != parent_model
                or baseline_report.get("model", {"kind": "asm101"}) != parent_model
                or parent.get("backend") != "ngspice" or baseline_report.get("backend") != "ngspice"
                or parent.get("protocol") != protocol or baseline_report.get("protocol") != protocol
                or parent.get("metric") != metric or baseline_report.get("metric_version") != metric):
            raise ValueError("Structural baseline card, model, backend or protocol is inconsistent")
        baseline_score = score(manifest_with_model(manifest, parent_model),
                               _arrays(parent["responses_path"]))["scored"]
        if baseline_score != baseline_report["scored"] or baseline_score != parent["score"]:
            raise ValueError("Structural baseline score differs from its complete saved responses")
    if tool not in {"gan_fit", "gan_evaluate", "gan_finish", "gan_structure"}:
        raise ValueError(f"Unsupported numerical job: {tool}")
    views = select_views(manifest, arguments.get("selection") or {}) if tool == "gan_evaluate" else all_views
    full_evaluation = views == all_views
    candidates = _cached_candidates(root, parent)
    details = {"actual_inputs": {"parent_card": arguments.get("parent_card"),
                                "overrides": arguments.get("overrides", {}),
                                "selection": arguments.get("selection", {})}}
    cache_sources = []
    requested_backend = (config.get("final_backend", "ngspice") if tool == "gan_finish"
                         else arguments.get("backend", "ngspice"))
    if requested_backend == "native":
        # Keep native dependencies out of ngspice and offline jobs.
        from native_backend import NativeBackend
        from finalize_native import native_card_text

        backend, predictions = "native", {}
        catalog = read(_CODE / "shared/gan_config/data/model_parameters.json")["parameters"]
        if series_l:
            from case2_series import SeriesInductanceBackend, export_complete_model
            model_path = output / "model.subckt.sp"
            export_complete_model(model_path, card, manifest, catalog)
            backend_class = SeriesInductanceBackend
            backend_options = {"model_path": model_path}
        else:
            model_path = output / "model.sp"
            model_path.write_text(native_card_text(card, catalog, model_name=manifest["task"]["case"].title()), encoding="utf-8")
            backend_class, backend_options = NativeBackend, {}
        details["model_path"] = str(model_path)
        for candidate in candidates:
            cached = _cached_responses(candidate, views, backend, protocol, complete_model)
            if cached is not None and cached[0] == card:
                for view in views:
                    name = view["id"]
                    if name in predictions or name not in cached[1]:
                        continue
                    matrix = cached[1][name]
                    by_axis = {value: index for index, value in enumerate(matrix[:, 0])}
                    xs = [row[0] for row in view["rows"]]
                    if all(value in by_axis for value in xs):
                        predictions[name] = matrix[[by_axis[value] for value in xs]]
                        cache_sources.append(cached[2])
        missing = [view for view in views if view["id"] not in predictions]
        if missing or tool == "gan_fit":
            with backend_class(
                output, gui_port=int(config.get("native_gui_port", 19881)),
                engine_port=int(config.get("native_engine_port", 26500)), manifest=manifest,
                    reference_root=root,
                    **backend_options,
            ) as native:
                if tool == "gan_fit":
                    from native_fit import NativeFitEvaluator
                    evaluator = NativeFitEvaluator(native, output, manifest=manifest,
                                                   catalog=catalog, series_l=series_l)
                    if job.get("execution_deadline") is not None:
                        evaluator.deadline = time.monotonic() + max(0., job["execution_deadline"] - time.time())
                    card = _fit_candidate(root, job, card, evaluator, manifest, config, details, cache_sources)
                    # A local Pulse objective does not certify the full task.
                    predictions = evaluator.evaluate(card, all_views)
                    details["raw_evaluation_dir"] = str(evaluator.last_evaluation_dir)
                    if series_l:
                        export_complete_model(model_path, card, manifest, catalog)
                    else:
                        model_path.write_text(native_card_text(card, catalog, model_name=manifest["task"]["case"].title()), encoding="utf-8")
                else:
                    predictions.update(native.evaluate(card, missing))
                details["native_task"] = str(native.task)
            release_path = native.task / "owned-runtime/stop.json"
            if read(release_path).get("state") != "released":
                raise RuntimeError(f"Native runtime release was not confirmed: {release_path}")
            details["native_release"] = str(release_path)
    else:
        backend = "ngspice"
        evaluator_class = NgspiceBackend
        if series_l:
            from case2_series import SeriesInductanceNgspice
            evaluator_class = SeriesInductanceNgspice
        evaluator = evaluator_class(
            root, workers=int(config.get("workers", 4)),
            timeout=float(config.get("simulation_timeout", 60)), manifest=manifest,
        )
        if job.get("execution_deadline") is not None:
            evaluator.deadline = time.monotonic() + max(0., job["execution_deadline"] - time.time())
        for candidate in candidates:
            cached = _cached_responses(candidate, all_views, backend, protocol, complete_model)
            if cached is not None:
                selected = []
                for view in all_views:
                    if view["id"] not in cached[1]:
                        continue
                    by_axis = {row[0]: row for row in view["rows"]}
                    rows = [by_axis[value] for value in cached[1][view["id"]][:, 0]]
                    selected.append({**view, "rows": rows, "simulation": {
                        **view["simulation"], "axis": {**view["simulation"]["axis"],
                                                      "values": [row[0] for row in rows]}}})
                evaluator.seed_cache(cached[0], selected, cached[1], source=cached[2])
                cache_sources.append(cached[2])
        if tool == "gan_fit":
            card = _fit_candidate(root, job, card, evaluator, manifest, config, details, cache_sources)
        predictions = evaluator.evaluate(card, views)
        details["raw_evaluation_dir"] = str(evaluator.last_evaluation_dir)
    report = score({**manifest, "views": views}, predictions)
    report.update(protocol=protocol, metric_version=metric, backend=backend, model=complete_model)
    paths = {name + "_path": str(output / filename) for name, filename in (
        ("card", "card.json"), ("responses", "responses.npz"), ("score", "score.json"))}
    write(Path(paths["card_path"]), serialize_card(card, manifest))
    np.savez_compressed(paths["responses_path"], **predictions)
    write(Path(paths["score_path"]), report)
    result = {
        "status": "completed", "tool": tool, "backend": backend,
        "model": complete_model,
        "protocol": protocol, "metric": metric, "full_evaluation": full_evaluation,
        "score": report, "parameter_changes": {
            name: {"before": original.get(name), "after": card.get(name)}
            for name in sorted(original.keys() | card.keys()) if card.get(name) != original.get(name)
        },
        "cache_sources": list(dict.fromkeys(cache_sources)),
        **paths, **details,
        "usage": {"numeric_seconds": time.monotonic() - started},
    }
    formal = details.get("formal_best")
    if (tool == "gan_fit" and backend == "ngspice" and formal
            and details["actual_inputs"]["phase"]["resolved_selection"].get("covers_full_known")):
        alternative = read(formal["card_path"])["parameters"]
        if alternative != card:
            folder = output / "formal-alternative"
            alternative_report = score(manifest, _arrays(formal["responses_path"]))
            alternative_report.update(protocol=protocol, metric_version=metric, backend=backend,
                                      model=complete_model)
            write(folder / "card.json", serialize_card(alternative, manifest))
            write(folder / "score.json", alternative_report)
            result["formal_alternative"] = {
                "card_path": str(folder / "card.json"), "score_path": str(folder / "score.json"),
                "responses_path": formal["responses_path"], "backend": backend,
                "protocol": protocol, "metric": metric, "model": complete_model,
                "full_evaluation": True,
            }
    if tool == "gan_structure":
        previous = baseline_score
        after = report["scored"]
        result["structure_test"] = {
            "decision": arguments["decision"], "diagnostic_path": arguments["diagnostic_path"],
            "evidence": arguments["evidence"], "hypothesis": arguments["reason"],
            "expected": arguments["expected"], "refutation": arguments["refutation"],
            "parent_model": parent_model, "tested_model": complete_model,
            "core_parameters_unchanged": all(card[name] == value for name, value in original.items()
                                              if name not in INDUCTANCE_NAMES),
            "before": previous, "after": after,
            "mean_delta": after["mean_rms_maxy"] - previous["mean_rms_maxy"],
            "domain_deltas": {domain: values["mean_rms_maxy"]
                              - previous["domains"][domain]["mean_rms_maxy"]
                              for domain, values in after.get("domains", {}).items()},
            "before_responses_path": parent["responses_path"],
            "after_responses_path": paths["responses_path"],
            "interpretation": "Paired circuit test at a fixed ASM core, not proof of a unique physical topology",
        }
    write(output / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    job = read(args.job)
    # Convert host cancellation into stack unwinding so owned native resources close.
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    try:
        result = execute(args.root.resolve(), job, started)
    except (Exception, SystemExit) as error:
        receipt = {
            "status": "failed", "tool": job["tool"], "error_type": type(error).__name__,
            "error": str(error), "usage": {"numeric_seconds": time.monotonic() - started},
        }
        context = getattr(error, "simulation_context", None)
        if context:
            receipt["simulation_context"] = context
        if isinstance(error, subprocess.TimeoutExpired):
            receipt["simulation_timed_out"] = True
            receipt["simulation_timeout_seconds"] = error.timeout
        if job["tool"] == "gan_fit" and job.get("id"):
            phase_path = args.root.resolve() / "phases" / job["id"] / "phase.json"
            actual_phase = read(phase_path) if phase_path.is_file() else job.get("arguments", {}).get("plan", {})
            receipt["resolved_selection"] = actual_phase.get("resolved_selection")
        attempted_card = Path(job["output_dir"]) / "attempted-card.json"
        if attempted_card.is_file():
            receipt["attempted_card_path"] = str(attempted_card)
            fit_receipt = args.root.resolve() / "phases" / job["id"] / "result.json"
            if fit_receipt.is_file():
                receipt["fit_receipt"] = str(fit_receipt)
                local_result = read(fit_receipt)
                receipt["selected_fit_mean"] = local_result.get(
                    "selected_fit_mean", local_result.get("best", {}).get("score", {}).get("mean"))
            receipt["recovery_guidance"] = (
                "Inspect attempted_card_path and fit_receipt. Full validation failed; "
                "the attempted card was not promoted to best."
            )
        write(Path(job["output_dir"]) / "failed.json", receipt)
        raise
    print(json.dumps({"status": result["status"], "result": str(Path(job["output_dir"]) / "result.json")}), flush=True)


if __name__ == "__main__":
    main()
