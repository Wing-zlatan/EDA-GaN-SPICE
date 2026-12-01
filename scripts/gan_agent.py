#!/usr/bin/env python3
"""Prepare, run or inspect the task-configured Case1/Case2 method-driven Agent in its own task directory."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "src"), str(CODE / "shared"), str(CODE / "nano31/src")]


def main() -> None:
    from gan_agent import __version__

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Copy inputs and optionally rescore valid saved responses; no model or simulation")
    prepare.add_argument("--root", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--initial-card", type=Path, required=True)
    prepare.add_argument("--case", choices=["case1", "case2"],
                         help="Task profile; use the manifest task when omitted, or legacy Case1")
    prepare.add_argument("--mean-rms-target", type=float, help="Fraction: 0.002 means 0.2 percent")
    prepare.add_argument("--max-rms-target", type=float, help="Optional worst-view RMS limit, as a fraction")
    prepare.add_argument("--acceptance-comparison", choices=["lt", "le"])
    prepare.add_argument("--model-kind", choices=["asm101", "asm101_series_l"])
    prepare.add_argument("--candidate-policy", choices=["formal", "joint"], default="joint",
                         help="joint uses all supplied formal and auxiliary views while reporting them separately")
    prepare.add_argument("--evidence-scope", choices=["source", "task"], default="task",
                         help="task restricts analysis to its own evidence and core runtime sources")
    prepare.add_argument("--reuse-evaluation", type=Path)
    prepare.add_argument("--runtime-config", type=Path,
                         help="External runtime paths; relative entries resolve beside this JSON")
    prepare.add_argument("--wall-seconds", type=float, default=900.)
    prepare.add_argument("--numerical-seconds", type=float, default=600.)
    prepare.add_argument("--final-reserve-seconds", type=float,
                         help="Time retained inside the task budget for final verification and release")
    prepare.add_argument("--workers", type=int, default=2)
    prepare.add_argument("--model", default="deepseek-flash")
    prepare.add_argument("--token-limit", type=int, default=50_000_000)
    prepare.add_argument("--finish-quota", choices=["numerical_seconds", "tokens"])
    prepare.add_argument("--task-note", default="")
    prepare.add_argument("--native-gui-port", type=int, default=21881)
    prepare.add_argument("--native-engine-port", type=int, default=28500)
    prepare.add_argument("--final-backend", choices=["native", "ngspice"], default="ngspice")
    for name in ["run", "inspect", "stop"]:
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    snapshot = args.root.resolve() / "runtime-config.json"
    if snapshot.is_file():
        os.environ["GAN_RUNTIME_CONFIG"] = str(snapshot)
    from gan_agent.service import GanService, prepare_task

    if args.command == "prepare":
        targets = {name: value for name, value in (
            ("mean_rms_maxy", args.mean_rms_target), ("max_rms_maxy", args.max_rms_target),
        ) if value is not None}
        result = prepare_task(args.root, manifest=args.manifest, initial_card=args.initial_card,
                              reuse_evaluation=args.reuse_evaluation, wall_seconds=args.wall_seconds,
                              numerical_seconds=args.numerical_seconds, workers=args.workers,
                              model=args.model, token_limit=args.token_limit,
                              finish_quota=args.finish_quota, task_note=args.task_note,
                              native_gui_port=args.native_gui_port,
                              native_engine_port=args.native_engine_port,
                              final_backend=args.final_backend, case=args.case,
                              acceptance_targets=targets or None,
                              acceptance_comparison=args.acceptance_comparison,
                              candidate_policy=args.candidate_policy,
                              model_kind=args.model_kind, evidence_scope=args.evidence_scope,
                              final_reserve_seconds=args.final_reserve_seconds,
                              runtime_config=args.runtime_config)
    elif args.command == "run":
        from gan_agent.runtime import run
        result = asyncio.run(run(args.root))
    else:
        service = GanService(args.root)
        if args.command == "stop":
            # A running host observes this request at its next boundary.
            (args.root / "STOP").write_text("user_requested_stop\n")
            result = {"root": str(args.root), "stop_requested": True}
        else:
            result = service.inspect()
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
