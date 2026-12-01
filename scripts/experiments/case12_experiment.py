#!/usr/bin/env python3
"""Prepare and run paired Case1/Case2 tasks from supplied complete inputs."""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(CODE / "src"), str(CODE / "shared"),
               str(CODE / "scripts/experiments"), str(CODE / "nano31/src")]

from gan_agent.service import prepare_task, read_json, write_json
from task_model import model_contract, serialize_card
from task_profile import CASE1_SCORING_PROFILE, CASE2_LOG_SCORING_PROFILE, resolve_task


def task_manifest(supplied: dict, case: str, target: float) -> dict:
    """Keep source geometry and protocols; declare the experiment objective."""
    manifest = copy.deepcopy(supplied)
    task = manifest.setdefault("task", {})
    if task.get("case", case) != case:
        raise ValueError("Supplied manifest case conflicts with this experiment arm")
    task.update(case=case,
                scoring_profile=CASE1_SCORING_PROFILE if case == "case1" else CASE2_LOG_SCORING_PROFILE,
                acceptance_targets={"mean_rms_maxy": target}, acceptance_comparison="lt",
                completion_policy="target_or_deadline", candidate_policy="joint")
    if model_contract(manifest)["kind"] != "asm101":
        raise ValueError("This experiment requires an existing pure ASM input model")
    task["model"] = {"kind": "asm101"}
    if case == "case2":
        task["structure_discovery"] = {"enabled": True, "port_policy": "all_three"}
    else:
        task.pop("structure_discovery", None)
    return resolve_task(manifest, case=case)


def check_ports(routes: list[dict]) -> None:
    ports = []
    for route in routes:
        ports.extend([route["gui_port"], *range(route["engine_port"], route["engine_port"] + 101)])
    if len(ports) != len(set(ports)) or any(not 1024 <= p <= 65535 for p in ports):
        raise ValueError("Native GUI/engine port spans overlap or are invalid")
    for port in ports:
        with socket.socket() as probe:
            try:
                probe.bind(("0.0.0.0", port))
            except OSError as error:
                raise OSError(f"Native port {port} is unavailable: {error}") from error


def select_initial_card(pool: list[dict], manifest: dict, root: Path, config: dict) -> dict:
    import numpy as np

    from metrics import score
    from ngspice_backend import CandidateSimulationFailure, NgspiceBackend
    from gan_agent.runtime_config import load_runtime_config
    from task_profile import candidate_policy, scoring_profile

    write_json(root / "manifest.json", manifest)
    runtime_path = Path(config["runtime_config"]) if config.get("runtime_config") else None
    runtime = load_runtime_config(runtime_path)
    metric = "joint" if candidate_policy(manifest) == "joint" else "scored"
    records, valid, requests = [], [], 0
    for index, entry in enumerate(pool):
        folder = root / f"candidate-{index + 1:03d}"
        row = {"card": entry["card"], "evaluation_root": str(folder)}
        prepared = prepare_task(folder, manifest=root / "manifest.json", initial_card=Path(entry["card"]),
            reuse_evaluation=Path(entry["reuse_evaluation"]) if entry.get("reuse_evaluation") else None,
            runtime_config=runtime_path, workers=config["workers"], case=manifest["task"]["case"])
        initial = read_json(folder / "state.json")["candidates"]["initial"]
        values = initial["parameters"]
        evaluator = NgspiceBackend(folder, workers=config["workers"], manifest=manifest, runtime_config=runtime)
        try:
            if prepared["reused_baseline"]:
                with np.load(initial["responses_path"], allow_pickle=False) as saved:
                    predictions = {name: saved[name].copy() for name in saved.files}
            else:
                requests += 1
                predictions = evaluator.evaluate(values, manifest["views"])
            if set(predictions) != {view["id"] for view in manifest["views"]}:
                raise ValueError("Initial pool scoring requires all formal and auxiliary responses")
            report = score(manifest, predictions)
            loss = report[metric]["mean_rms_maxy"]
            if loss is None or not math.isfinite(loss):
                raise ValueError("Initial pool candidate has no finite full-objective score")
            report.update(backend="ngspice", model=model_contract(manifest),
                protocol=manifest["task"]["protocol"]["cv_definition"],
                metric_version=scoring_profile(manifest), full_evaluation=True)
            write_json(folder / "card.json", serialize_card(values, manifest))
            write_json(folder / "manifest.json", manifest)
            write_json(folder / "evaluation.json", report)
            np.savez_compressed(folder / "predictions.npz", **predictions)
            row.update(status="completed", selection_error=loss, formal=report["scored"],
                       auxiliary=report["auxiliary"], joint=report["joint"],
                       reused_baseline=prepared["reused_baseline"])
            valid.append((loss, index, folder))
        except (CandidateSimulationFailure, subprocess.TimeoutExpired) as error:
            row.update(status="failed", error_type=type(error).__name__, error=str(error))
        records.append(row)
        write_json(root / "selection.json", {"metric": metric + ".mean_rms_maxy", "candidates": records})
    if not valid:
        raise RuntimeError(f"No valid initial card in pool; see {root / 'selection.json'}")
    _, index, selected = min(valid)
    receipt = {"metric": metric + ".mean_rms_maxy", "candidates": records,
               "selected_index": index, "selected_card": pool[index]["card"],
               "evaluation_root": str(selected), "new_simulation_requests": requests}
    write_json(root / "selection.json", receipt)
    return receipt


def prepare(config: dict) -> dict:
    """Prepare tasks; an explicit card pool is simulated and scored before selection."""
    root = Path(config["root"]).resolve()
    if root.exists():
        raise FileExistsError(f"Use a new experiment directory: {root}")
    if config.get("final_backend", "ngspice") not in {"native", "ngspice"}:
        raise ValueError("final_backend must be native or ngspice")
    sources = config["inputs"]
    routes = config["arms"]
    if not sources or not routes:
        raise ValueError("Provide existing inputs and at least one explicit experiment arm")
    design = config.get("design", "paired_models")
    if design == "paired_models":
        if set(sources) != {"case1", "case2"}:
            raise ValueError("The paired-model design requires one input per case")
        expected = {(case, model) for case in sources for model in ("deepseek-flash", "deepseek-v4-pro")}
        actual = {(route["case"], route["model"]) for route in routes}
        if actual != expected or len(routes) != len(expected):
            raise ValueError("The paired experiment needs each case/model combination exactly once")
    elif design != "explicit":
        raise ValueError("Experiment design must be paired_models or explicit")
    if len({route["name"] for route in routes}) != len(routes):
        raise ValueError("Arm names must be distinct")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", route["name"]) for route in routes):
        raise ValueError("Arm names must be plain directory labels")
    for route in routes:
        key = route.get("input", route["case"])
        if key not in sources or route["case"] not in {"case1", "case2"}:
            raise ValueError("Each arm must reference a supplied input and a supported case")
        if sources[key].get("case", route["case"]) != route["case"]:
            raise ValueError("Arm case conflicts with its input")
    if config.get("final_backend", "ngspice") == "native":
        check_ports(routes)
    inputs = {}
    pools = {}
    for key, source in sources.items():
        cases = {route["case"] for route in routes if route.get("input", route["case"]) == key}
        if len(cases) != 1:
            raise ValueError("Each supplied input must be used by arms of exactly one case")
        case = cases.pop()
        pool = source.get("card_pool")
        if pool is not None and (not isinstance(pool, list) or not pool):
            raise ValueError("card_pool must contain at least one card entry")
        entries = pool if pool is not None else [source]
        for entry in entries:
            supplied = read_json(Path(entry["card"]))
            values = supplied.get("parameters", supplied)
            if {"Lg", "Ld", "Ls"}.intersection(values) or supplied.get("inductances_H"):
                raise ValueError("Initial cards must contain only the supplied ASM core")
            if supplied.get("model", {"kind": "asm101"}).get("kind") != "asm101":
                raise ValueError("Initial card declares an external circuit")
        manifest = task_manifest(read_json(Path(source["manifest"])), case, config["mean_rms_target"])
        inputs[key] = (manifest, serialize_card(values, manifest))
        if pool is not None:
            pools[key] = pool
    root.mkdir(parents=True)
    write_json(root / "experiment.json", config)
    selected = {}
    for key, pool in pools.items():
        manifest = inputs[key][0]
        selected[key] = select_initial_card(pool, manifest, root / "initial-pools" / key, config)
        inputs[key] = (manifest, read_json(Path(selected[key]["evaluation_root"]) / "card.json"))
    prepared = []
    for route in routes:
        case = route["case"]
        key = route.get("input", case)
        manifest, card = inputs[key]
        provided = root / "inputs" / route["name"]
        write_json(provided / "manifest.json", manifest)
        write_json(provided / "card.json", card)
        result = prepare_task(
            root / route["name"], manifest=provided / "manifest.json", initial_card=provided / "card.json",
            reuse_evaluation=(Path(selected[key]["evaluation_root"]) if key in selected else
                              Path(sources[key]["reuse_evaluation"]) if sources[key].get("reuse_evaluation") else None),
            wall_seconds=config["wall_seconds"], numerical_seconds=config["wall_seconds"],
            final_reserve_seconds=config["final_reserve_seconds"], workers=config["workers"],
            model=route["model"], token_limit=config.get("token_limit", 100_000_000),
            provider=route.get("provider"), base_url=route.get("base_url"),
            native_gui_port=route["gui_port"], native_engine_port=route["engine_port"],
            final_backend=config.get("final_backend", "ngspice"), case=case, model_kind="asm101", evidence_scope="task",
            runtime_config=Path(config["runtime_config"]) if config.get("runtime_config") else None,
            task_note=config.get("task_note", "依据当前数据与模型方程自主选择动作；方法知识不提供目标参数或既定阶段。"
                       "局部求解停止须先诊断坐标、实际差分与耦合，不能据此宣布模型下限。"
                       "正式与可信辅助数据持续联合约束共享参数，分别报告两类与联合误差。"
                       "有扩展电路许可时，按当前证据与合同声明的端子绑定关系测试结构。"),
        )
        prepared.append({"arm": route["name"], "input": key, "case": case, "model": route["model"], **result})
    build = CODE / "source-revision.json"
    revision = (read_json(build)["code_commit"] if build.is_file() else
                subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip())
    report = {"root": str(root), "code_commit": revision, "python": sys.executable,
              "workers_per_task": config["workers"], "tasks": prepared,
              "preparation_simulation_requests": sum(row["new_simulation_requests"] for row in selected.values()),
              "initial_card_policy": "minimum_full_objective_from_pool" if selected else "provided_complete_input"}
    if selected:
        report["initial_pool_selections"] = selected
    write_json(root / "preparation.json", report)
    return report


def load_config(path: Path) -> dict:
    """Resolve deployment and supplied-input paths relative to their configuration file."""
    path = path.resolve()
    config = read_json(path)
    def absolute(value):
        supplied = Path(value).expanduser()
        return str((path.parent / supplied).resolve()) if not supplied.is_absolute() else str(supplied)
    for key in ("root", "runtime_config", "environment_file"):
        if config.get(key):
            config[key] = absolute(config[key])
    for source in config["inputs"].values():
        for key in ("manifest", "card", "reuse_evaluation"):
            if source.get(key):
                source[key] = absolute(source[key])
        for entry in source.get("card_pool", []):
            for key in ("card", "reuse_evaluation"):
                if entry.get(key):
                    entry[key] = absolute(entry[key])
    return config


def execution_environment(config: dict) -> dict:
    from gan_agent.model_provider import provider_settings

    environment = os.environ.copy()
    if config.get("environment_file"):
        private = read_json(Path(config["environment_file"]))
        if not isinstance(private, dict) or any(
                not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                or not isinstance(value, str) for key, value in private.items()):
            raise ValueError("environment_file must contain string environment variables")
        environment.update(private)
    for route in config.get("arms", [{}]):
        key_env = provider_settings(route)["key_env"]
        if not environment.get(key_env):
            raise RuntimeError(f"{key_env} is not configured; no task was prepared")
    environment.pop("PYTHONHOME", None)
    environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in (
        CODE, CODE / "src", CODE / "shared", CODE / "scripts/experiments", CODE / "nano31/src"))
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return environment


def launch(config: dict) -> dict:
    """Prepare once, then detach the deterministic batch with inherited credentials."""
    environment = execution_environment(config)
    preparation = prepare(config)
    root = Path(preparation["root"])
    command = [sys.executable, str(Path(__file__).resolve()), "run", "--root", str(root)]
    with (root / "launcher.log").open("wb") as log:
        process = subprocess.Popen(command, cwd=CODE, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = {"status": "batch_spawned", "pid": process.pid, "time": time.time(),
               "root": str(root), "command": command, "code_commit": preparation["code_commit"],
               "startup_receipt": str(root / "batch/started.json"),
               "completion_receipt": str(root / "final-summary.json"),
               "observation_policy": "process_exit_events_only"}
    write_json(root / "launch.json", receipt)
    return receipt


def resume(config: dict, transition: Path, *, workers: int, model: str) -> dict:
    from case12_resume import prepare_continuation

    environment = execution_environment(config)
    if config.get("final_backend", "ngspice") == "native":
        check_ports(config["arms"])
    root = Path(config["root"])
    revision_path = CODE / "source-revision.json"
    revision = (read_json(revision_path)["code_commit"] if revision_path.is_file() else
                subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip())
    prepared = prepare_continuation(root, transition, workers=workers, model=model, code_commit=revision)
    command = [sys.executable, str(Path(__file__).resolve()), "run", "--root", str(root),
               "--continuation", str(transition)]
    with (transition / "launcher.log").open("wb") as log:
        process = subprocess.Popen(command, cwd=CODE, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = {"status": "continuation_spawned", "pid": process.pid, "time": time.time(),
               "root": str(root), "command": command, "code_commit": revision,
               "workers_per_task": workers, "tasks": len(prepared["tasks"]),
               "completion_receipt": str(transition / "final-summary.json")}
    write_json(transition / "launch.json", receipt)
    return receipt


async def run(root: Path, continuation: Path | None = None) -> dict:
    from batch_runner import run_batch
    from case12_trace import export_trace

    config = read_json(root / "experiment.json")
    if config.get("final_backend", "ngspice") == "native":
        check_ports(config["arms"])
    # Shell startup may advertise a different Python installation's packages.
    os.environ.pop("PYTHONHOME", None)
    os.environ["PYTHONPATH"] = os.pathsep.join(str(path) for path in (
        CODE, CODE / "src", CODE / "shared", CODE / "scripts/experiments", CODE / "nano31/src"))
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    tasks = [root / route["name"] for route in config["arms"]]
    result = await run_batch(tasks, output=(continuation or root) / "batch", python=Path(sys.executable))
    traces = [export_trace(task) for task in tasks]
    result["trace_indexes"] = traces
    if continuation is not None:
        from case12_resume import combine_logs

        result["combined_logs"] = combine_logs(root, continuation)
        write_json(continuation / "final-summary.json", result)
    write_json(root / "final-summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("prepare")
    create.add_argument("--config", type=Path, required=True)
    detached = sub.add_parser("launch")
    detached.add_argument("--config", type=Path, required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--root", type=Path, required=True)
    execute.add_argument("--continuation", type=Path)
    continued = sub.add_parser("resume")
    continued.add_argument("--root", type=Path, required=True)
    continued.add_argument("--transition", type=Path, required=True)
    continued.add_argument("--workers", type=int, required=True)
    continued.add_argument("--model", required=True)
    inspect = sub.add_parser("inspect-continuation")
    inspect.add_argument("--root", type=Path, required=True)
    inspect.add_argument("--transition", type=Path, required=True)
    paused = sub.add_parser("pause")
    paused.add_argument("--root", type=Path, required=True)
    paused.add_argument("--transition", type=Path, required=True)
    paused.add_argument("--model", required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = asyncio.run(run(args.root.resolve(), args.continuation.resolve() if args.continuation else None))
    elif args.command == "resume":
        result = resume(load_config(args.root / "experiment.json"), args.transition.resolve(),
                        workers=args.workers, model=args.model)
    elif args.command == "inspect-continuation":
        from case12_resume import inspect_continuation

        result = inspect_continuation(args.root.resolve(), args.transition.resolve())
    elif args.command == "pause":
        from case12_resume import request_pause

        result = request_pause(args.root.resolve(), args.transition.resolve(), model=args.model)
    else:
        operation = prepare if args.command == "prepare" else launch
        result = operation(load_config(args.config))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
