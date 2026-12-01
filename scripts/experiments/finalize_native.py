"""Score a frozen GaN card against all original targets using owned native Nano.

Evaluate the fixed final card in a fresh output directory. Its native
subdirectory retains all decks, simulator logs, receipts, effective view inputs
and response arrays.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from native_backend import NativeBackend
from metrics import score
from task_profile import fixed_parameters, resolve_task, scoring_profile

_CATALOG = Path(__file__).resolve().parents[2] / "shared/gan_config/data/model_parameters.json"


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_parameters(path: Path, catalog: list[dict], scored_flags: dict[str, float], *,
                    manifest: dict | None = None) -> tuple[dict[str, float], dict, dict]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict):
        raise ValueError("The frozen card must contain a JSON object")
    supplied = saved.get("parameters", saved)
    defaults = {row["name"]: float(row["default"]) for row in catalog}
    if not isinstance(supplied, dict) or not supplied:
        raise ValueError("The frozen card must be a parameter dictionary or contain a parameters dictionary")
    unknown = supplied.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown ASM101 parameters: {sorted(unknown)}")
    parameters = dict(defaults)
    parameters.update({name: float(value) for name, value in supplied.items()})
    controls = dict(fixed_parameters(manifest), **scored_flags)
    changed = {name: {"supplied_or_default": parameters[name], "effective": float(value)}
               for name, value in controls.items() if parameters[name] != value}
    parameters.update(controls)
    if not np.isfinite(list(parameters.values())).all():
        raise ValueError("The frozen card contains nonfinite parameter values")
    provenance = {"input_card": str(path), "parameter_count": len(parameters),
                  "supplied_count": len(supplied), "defaults_filled": sorted(defaults.keys() - supplied.keys()),
                  "task_controls": controls, "task_control_changes": changed,
                  "geometry": "W/L/NF are overridden by each original manifest testbench",
                  "mode_controls": "Every view uses its original manifest TRAPMOD/SHMOD flags"}
    return parameters, provenance, saved


def native_card_text(parameters: dict[str, float], catalog: list[dict], model_name: str = "Case1") -> str:
    """Export 187 model parameters plus all 12 explicitly scoped instance values.

    The .MODEL statement is directly includable in Nano. Instance-only values
    are retained in comments and in the MOS-instance template; W/L/NF
    symbols must be supplied from the measurement testbench, not this model.
    The full machine-readable 199-value snapshot is exported separately.
    """
    names = {row["name"] for row in catalog}
    if parameters.keys() != names:
        raise ValueError("Native export requires the complete catalog parameter snapshot")
    model_rows = [row for row in catalog if row["scope"] == "model"]
    instance_rows = [row for row in catalog if row["scope"] == "instance"]
    if len(model_rows) + len(instance_rows) != len(catalog):
        raise ValueError("Unsupported parameter scope in ASM101 catalog")
    lines = [f"* {model_name} full Nano builtin ASM-HEMT 101.0 parameter card",
             f"* Snapshot: {len(parameters)} parameters; {len(model_rows)} model, {len(instance_rows)} instance.",
             "* Four electrical terminals: drain, gate, source, bulk.",
             "* W is width per finger in metres; L in metres; NF is actual finger count.",
             "* Every testbench must explicitly supply its own W, L, NF.",
             f".MODEL {model_name} asm_gan VERSION=101.0"]
    lines.extend(f"+ {row['name']}={parameters[row['name']]:.17g}" for row in model_rows)
    lines += ["", "* All instance-only snapshot values (not .MODEL assignments):"]
    lines.extend(f"* {row['name']}={parameters[row['name']]:.17g}" for row in instance_rows)
    extra = " ".join(f"{row['name']}={parameters[row['name']]:.17g}" for row in instance_rows
                     if row["name"] not in {"W", "L", "NF"})
    prefix = model_name.upper()
    lines += [f"* Testbench instance template; define {prefix}_W, {prefix}_L, {prefix}_NF for its geometry:",
              f"* M{model_name} d g s b {model_name} W={{{prefix}_W}} L={{{prefix}_L}} NF={{{prefix}_NF}} {extra}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Original task run root with input/manifest.json")
    parser.add_argument("--card", type=Path, required=True, help="Frozen parameter JSON; read once")
    parser.add_argument("--output", type=Path, required=True, help="New directory for final native evidence")
    parser.add_argument("--all", action="store_true", help="Also evaluate the original auxiliary views")
    parser.add_argument("--gui-port", type=int, default=19881)
    parser.add_argument("--engine-port", type=int, default=26500)
    parser.add_argument("--case", choices=("case1", "case2"))
    args = parser.parse_args()
    root, card_path, output = args.root.resolve(), args.card.resolve(), args.output.resolve()
    manifest_path = root / "input/manifest.json"
    manifest = resolve_task(json.loads(manifest_path.read_text(encoding="utf-8")), case=args.case)
    catalog = json.loads(_CATALOG.read_text(encoding="utf-8"))["parameters"]
    scored = [view for view in manifest["views"] if view["scored"]]
    if not scored:
        raise ValueError("The original manifest contains no scored views")
    flags = scored[0]["simulation"]["model_flags"]
    if any(view["simulation"]["model_flags"] != flags for view in scored):
        raise ValueError("Scored views require different model flags; one canonical export would be ambiguous")
    parameters, provenance, supplied_snapshot = load_parameters(card_path, catalog, flags, manifest=manifest)
    views = list(manifest["views"]) if args.all else scored
    scored_curves = sum(curve["role"] == "response" for view in scored for curve in view["curves"])
    if len(scored) != manifest["counts"]["scored_views"] or scored_curves != manifest["counts"]["scored_real_response_curves"]:
        raise ValueError("Selected scored views do not cover the original manifest counts")
    output.mkdir(parents=True, exist_ok=False)
    # Keep the supplied input and the exact effective values separate and reviewable.
    write_json(output / "input-card.json", supplied_snapshot)
    write_json(output / "manifest.json", manifest)
    write_json(output / "parameters.json", parameters)
    write_json(output / "parameter-provenance.json", provenance)
    write_json(output / "parameter-scopes.json", [
        {"name": row["name"], "value": parameters[row["name"]], "scope": row["scope"]} for row in catalog])
    model_name = manifest["task"]["case"].capitalize()
    (output / f"{model_name}.model.sp").write_text(native_card_text(parameters, catalog, model_name), encoding="utf-8")
    response_index = [{"key": f"view_{index:03d}", "view_id": view["id"], "family": view["family"],
                       "scored": view["scored"], "auxiliary": view["auxiliary"],
                       "shape": list(np.asarray(view["rows"]).shape),
                       "model_flags": view["simulation"]["model_flags"],
                       "geometry": view["simulation"]["device"]}
                      for index, view in enumerate(views)]
    write_json(output / "response-index.json", response_index)
    started = time.perf_counter()
    status = {"state": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "input_root": str(root), "input_card": str(card_path), "output": str(output),
              "model": "Nano builtin asm_gan VERSION=101.0 through MeQLab PEI",
              "selected_view_count": len(views), "scored_view_count": len(scored),
              "expected_scored_curve_count": scored_curves, "include_auxiliary": args.all,
              "task_protocol": manifest["task"]["protocol"],
              "metric": "RMS-MAXY against original manifest target data",
              "metric_version": scoring_profile(manifest)}
    write_json(output / "status.json", status)
    predictions = {}
    arrays = {}
    try:
        with NativeBackend(output, gui_port=args.gui_port, engine_port=args.engine_port,
                          manifest=manifest) as native:
            status["native_runtime_directory"] = str(native.task)
            write_json(output / "status.json", status)
            for index, view in enumerate(views):
                prediction = native.evaluate(parameters, [view])[view["id"]]
                view_score = score({**manifest, "views": [view]}, {view["id"]: prediction})
                predictions[view["id"]] = prediction
                arrays[response_index[index]["key"]] = prediction
                np.savez_compressed(output / "responses.partial.npz", **arrays)
                group = view_score["scored"] if view["scored"] else view_score["auxiliary"]
                progress = {"completed_views": index + 1, "selected_views": len(views),
                            "view_id": view["id"], "family": view["family"],
                            "mean_rms_maxy": group["mean_rms_maxy"],
                            "max_rms_maxy": group["max_rms_maxy"],
                            "elapsed_seconds": time.perf_counter() - started}
                with (output / "progress.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(progress, ensure_ascii=False) + "\n")
                print(json.dumps(progress, ensure_ascii=False), flush=True)
        # The context has released the owned runtime before the final successful status.
        release_path = native.task / "owned-runtime/stop.json"
        release = json.loads(release_path.read_text(encoding="utf-8"))
        if release.get("state") != "released":
            raise RuntimeError(f"Owned runtime release is unconfirmed: {release}")
        status["native_release_receipt"] = str(release_path)
        result = score({**manifest, "views": views}, predictions)
        # Derived log views share physical responses and must not inflate coverage.
        physical = result["legacy_linear_scored"]
        if physical["curve_count"] != scored_curves or physical["view_count"] != len(scored):
            raise ValueError("Native final score omitted scored response curves")
        (output / "responses.partial.npz").rename(output / "responses.npz")
        write_json(output / "score.json", result)
        with (output / "per-view.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result["per_view"][0]))
            writer.writeheader()
            writer.writerows(result["per_view"])
        with (output / "per-curve.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result["per_curve"][0]))
            writer.writeheader()
            writer.writerows(result["per_curve"])
        status.update(state="complete", elapsed_seconds=time.perf_counter() - started,
                      completed_views=len(predictions), native_runtime_released=True,
                      scoring_view_count=result["scored"]["view_count"],
                      scoring_curve_count=result["scored"]["curve_count"],
                      scoring_profile=result["scoring_profile"],
                      scored=result["scored"], auxiliary=result["auxiliary"])
        write_json(output / "status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
    except Exception as error:
        status.update(state="failed", completed_views=len(predictions),
                      elapsed_seconds=time.perf_counter() - started,
                      error_type=type(error).__name__, error=str(error))
        write_json(output / "status.json", status)
        raise


if __name__ == "__main__":
    main()
