#!/usr/bin/env python3
"""Evaluate a supplied complete Case1/Case2 card on original measured samples."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(CODE / "src"), str(CODE / "shared"),
               str(CODE / "scripts/experiments"), str(CODE / "nano31/src")]

from gan_agent.service import catalog, parameters, validate_card
from gan_agent.runtime_config import load_runtime_config
from fitting import read, write
from metrics import score
from ngspice_backend import NgspiceBackend
from task_model import manifest_with_model, model_contract, serialize_card
from task_profile import fixed_parameters, resolve_task, scoring_profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--case", choices=("case1", "case2"))
    parser.add_argument("--runtime-config", type=Path)
    args = parser.parse_args()
    supplied = read(args.card)
    manifest = resolve_task(read(args.root / "input/manifest.json"), case=args.case)
    manifest = manifest_with_model(manifest, supplied.get("model", model_contract(manifest)))
    card = parameters(args.card)
    validate_card(card, catalog(manifest))
    for name, value in fixed_parameters(manifest).items():
        if not math.isclose(card[name], value, rel_tol=1e-12, abs_tol=0.):
            raise ValueError(f"Supplied card conflicts with task fixed parameter: {name}")
        card[name] = float(value)
    runtime = load_runtime_config(args.runtime_config)
    views = [view for view in manifest["views"] if args.all or not view["auxiliary"]]
    backend_class = NgspiceBackend
    if model_contract(manifest)["kind"] == "asm101_series_l":
        from case2_series import SeriesInductanceNgspice
        backend_class = SeriesInductanceNgspice
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    evaluator = backend_class(args.output, workers=args.workers, manifest=manifest,
                              runtime_config=runtime)
    predictions = evaluator.evaluate(card, views)
    report = score({**manifest, "views": views}, predictions)
    report.update(backend="ngspice", metric_version=scoring_profile(manifest),
                  protocol=manifest["task"]["protocol"]["cv_definition"],
                  model=model_contract(manifest), full_evaluation=views == manifest["views"],
                  task_control_changes=evaluator.last_parameter_changes,
                  elapsed_s=time.monotonic() - started,
                  raw_evaluation_dir=str(evaluator.last_evaluation_dir),
                  source_card=str(args.card.resolve()),
                  conventions={"protocol": manifest["task"]["protocol"],
                               "status": "Task protocol; native crosscheck tracked separately"})
    write(args.output / "input-card.json", supplied)
    write(args.output / "manifest.json", manifest)
    write(args.output / "card.json", serialize_card(card, manifest))
    write(args.output / "evaluation.json", report)
    np.savez_compressed(args.output / "predictions.npz", **predictions)
    print(json.dumps({"output": str(args.output), "elapsed_s": report["elapsed_s"],
                      "scored": report["scored"], "auxiliary": report["auxiliary"]}), flush=True)


if __name__ == "__main__":
    main()
