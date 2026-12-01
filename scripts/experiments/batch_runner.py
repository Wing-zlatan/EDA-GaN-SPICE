#!/usr/bin/env python3
"""Run prepared calibration tasks with bounded same-task recovery.

The existing Agent owns model calls, numerical actions, deadlines and accounting.
This supervisor reads task artifacts only before launch and after a host exits.
Recovery continues the same task with its existing budget and usage ledger.
Optional --after-pid/--after-root launches queued children after the predecessor
batch completes; task clocks start when those children activate.
Reports task termination and configured-backend acceptance separately.
Use the task stop command to stop calibration; this supervisor manages host recovery.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import struct
import sys
import time

_CODE = Path(__file__).resolve().parents[2]
_AGENT_CLI = _CODE / "scripts/gan_agent.py"
_TRANSIENT_TYPES = {"APIConnectionError", "APITimeoutError", "TimeoutError",
                    "ConnectionError", "RateLimitError", "InternalServerError"}


def _read(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _live_owned_process(pid, root: Path, *, worker: bool = False) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        arguments = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return str(root).encode() in arguments and (
        not worker or bool({b"gan_agent.jobs", b"gan_agent.case1_jobs"}.intersection(arguments)))


def _snapshot(root: Path) -> dict:
    return {"config": _read(root / "agent.json"), "state": _read(root / "state.json"),
            "host": _read(root / "host.json", {}),
            "usage": _read(root / "model-usage.json", {}),
            "delivery": _read(root / "delivery.json")}


def _budget_identity(snapshot: dict) -> dict:
    config = snapshot["config"]
    return {key: config.get(key) for key in (
        "task_id", "wall_seconds", "numerical_seconds", "token_limit", "finish_quota",
        "final_reserve_seconds", "review_reserve_tokens")}


def _recent_failure(root: Path, started: float) -> dict | None:
    failures = [path for path in (root / "requests").glob("*/failure.json")
                if path.stat().st_mtime >= started - .01]
    if not failures:
        return None
    path = max(failures, key=lambda item: item.stat().st_mtime)
    failure = _read(path)
    return {"type": failure.get("type"), "status_code": failure.get("status_code"),
            "path": str(path), "request_id": path.parent.name}


def recovery_reason(root: Path, snapshot: dict, *, returncode: int, started: float) -> dict:
    """Classify exit evidence without changing the ledger or replaying any action."""
    state, host, usage = snapshot["state"], snapshot["host"], snapshot["usage"]
    if state.get("terminal"):
        return {"recover": False, "reason": "terminal"}
    if state.get("resume_pending") is not None:
        return {"recover": False, "reason": "budget_extension_not_authorized_by_supervisor"}
    if (root / "STOP").exists() or (root / "user-stop.json").exists():
        return {"recover": False, "reason": "explicit_stop"}
    if state.get("deadline") is None:
        return {"recover": False, "reason": "task_not_activated"}
    if time.time() + 5 >= state["deadline"]:
        return {"recover": False, "reason": "original_deadline_reached"}
    failure = _recent_failure(root, started)
    if failure:
        status = failure["status_code"]
        transient = (failure["type"] in _TRANSIENT_TYPES
                     or isinstance(status, int) and (status in {408, 409, 429}
                                                    or 500 <= status < 600))
        if not transient and (status in {400, 401, 403, 404, 422}
                              or failure["type"] in {"BadRequestError", "AuthenticationError",
                                                      "PermissionDeniedError"}):
            return {"recover": False, "reason": "provider_nonrecoverable", "evidence": failure}
    pending = state.get("pending") or {}
    if pending.get("status") == "running" and pending.get("id"):
        folder = root / "jobs" / pending["id"]
        result = next((path for path in (folder / "result.json", folder / "failed.json")
                       if path.is_file()), None)
        if result is not None:
            return {"recover": True, "reason": "unconsumed_worker_result",
                    "evidence": str(result)}
        if _live_owned_process(pending.get("pid"), root, worker=True):
            return {"recover": True, "reason": "owned_worker_still_running",
                    "evidence": f"{pending['id']}:{pending['pid']}"}
    reserved = set(usage.get("pendingRequests", {})) | set(
        usage.get("accountedUnknownRequests", {}))
    for request_id in sorted(reserved):
        path = root / "requests" / request_id / "response.json"
        response = _read(path)
        if response is not None and response.get("usage") is not None:
            return {"recover": True, "reason": "unsettled_durable_provider_receipt",
                    "evidence": str(path)}
    # Known reservations do not disappear merely because another owner starts.
    if host.get("state") in {"awaiting_recovery", "blocked_model_budget"}:
        return {"recover": False, "reason": "usage_blocked_without_new_receipt"}
    if returncode != 0 and usage.get("pendingRequests"):
        return {"recover": True, "reason": "interrupted_provider_request",
                "evidence": sorted(usage["pendingRequests"])}
    if failure and transient:
        return {"recover": True, "reason": "transient_provider_failure", "evidence": failure}
    return {"recover": False, "reason": "nonterminal_exit_without_recovery_evidence",
            "host_state": host.get("state"), "returncode": returncode}


def _result(root: Path, snapshot: dict, attempts: list[dict], reason: dict) -> dict:
    config, state, usage = snapshot["config"], snapshot["state"], snapshot["usage"]
    delivery = snapshot["delivery"] or {}
    candidate = delivery.get("candidate") or {}
    native_verified = delivery.get("native_verified") is True
    final_backend = config.get("final_backend", "ngspice")
    verified_backend = delivery.get("verified_backend")
    final_verified = verified_backend == final_backend and bool(candidate)
    targets_met = (final_verified
                   and delivery.get("acceptance", {}).get("targets_met") is True)
    if not state.get("terminal"):
        outcome = "blocked_nonterminal"
    elif targets_met:
        outcome = f"{final_backend}_targets_met"
    elif final_verified:
        outcome = f"{final_backend}_complete_above_target"
    else:
        outcome = f"terminal_without_{final_backend}_acceptance"
    return {
        "root": str(root), "task_id": config["task_id"], "outcome": outcome,
        "status": state["status"], "terminal": bool(state.get("terminal")),
        "started": state.get("started"), "deadline": state.get("deadline"),
        "stop_reason": state.get("stop_reason"), "successful_fits": state.get("successful_fits", 0),
        "numerical_used_seconds": state.get("numerical_used_seconds", 0.),
        "budget_identity": _budget_identity(snapshot), "model": config.get("model"),
        "model_usage": {key: usage.get(key) for key in (
            "requests", "totalTokens", "inputTokens", "cacheReadTokens", "outputTokens",
            "unknownUsage", "unsettledReservedTokens", "modelWaitSeconds")},
        "native_verified": native_verified, "targets_met": targets_met,
        "final_backend": final_backend, "verified_backend": verified_backend,
        "final_verified": final_verified,
        "delivery": {"path": str(root / "delivery.json") if delivery else None,
                     "candidate_id": candidate.get("id"), "backend": candidate.get("backend"),
                     "score": candidate.get("score"), "max_view": delivery.get("max_view"),
                     "auxiliary_score": candidate.get("auxiliary_score"),
                     "joint_score": candidate.get("joint_score"),
                     "candidate_policy": delivery.get("candidate_policy", "formal"),
                     "max_point": delivery.get("max_point"), "acceptance": delivery.get("acceptance"),
                     "finalization_failure": delivery.get("finalization_failure")},
        "attempts": attempts, "exit_classification": reason,
        "evidence": {name: str(root / name) for name in (
            "state.json", "host.json", "events.jsonl", "model-usage.json", "agent-checkpoints.sqlite")},
    }



def _predecessor_identity(pid: int, root: Path) -> dict | None:
    process = Path("/proc") / str(pid)
    try:
        stat = (process / "stat").read_text()
        fields = stat[stat.rfind(")") + 2:].split()
        if fields[0] in {"Z", "X"}:
            return None
        start_ticks = int(fields[19])
        arguments = [os.fsdecode(item) for item in
                     (process / "cmdline").read_bytes().split(b"\0") if item]
    except FileNotFoundError:
        return None
    if not arguments:
        return None
    expected_roots = {str(root / label) for label in ("trial-a", "trial-b", "trial-c")}
    supplied_roots = {arguments[index + 1] for index, argument in enumerate(arguments[:-1])
                      if argument == "--root"}
    outputs = [arguments[index + 1] for index, argument in enumerate(arguments[:-1])
               if argument == "--output"]
    scripts = [argument for argument in arguments
               if Path(argument).name in {"batch_runner.py", "case2_student_batch.py"}]
    if len(scripts) != 1 or supplied_roots != expected_roots or outputs != [str(root / "batch")]:
        raise ValueError("Predecessor PID does not own the expected Case2 batch command")
    return {"pid": pid, "root": str(root), "start_ticks": start_ticks, "script": scripts[0]}


def _dependency_evidence(root: Path) -> dict:
    roots = [root / label for label in ("trial-a", "trial-b", "trial-c")]
    tasks = []
    for task in roots:
        state, host = _read(task / "state.json", {}), _read(task / "host.json", {})
        pending = state.get("pending") or {}
        tasks.append({
            "root": str(task), "terminal": state.get("terminal") is True,
            "host_live": _live_owned_process(host.get("pid"), task),
            "worker_live": _live_owned_process(pending.get("pid"), task, worker=True),
        })
    summary_path = root / "batch/summary.json"
    summary = _read(summary_path)
    expected = {str(task) for task in roots}
    summary_consistent = summary is None or (
        summary.get("all_terminal") is True
        and set(summary.get("roots", [])) == expected
        and len(summary.get("students", [])) == 3
        and {student.get("root") for student in summary["students"]} == expected
        and all(student.get("terminal") is True for student in summary["students"])
    )
    ready = summary_consistent and all(
        task["terminal"] and not task["host_live"] and not task["worker_live"] for task in tasks)
    return {"ready": ready, "tasks": tasks, "summary_path": str(summary_path),
            "summary_present": summary is not None, "summary_consistent": summary_consistent}


def _owns_launcher_log(pid: int, root: Path) -> bool:
    expected = str(root / "launcher.log")
    for number in (1, 2):
        try:
            if os.readlink(Path("/proc") / str(pid) / "fd" / str(number)) == expected:
                return True
        except FileNotFoundError:
            pass
    return False


def _open_dependency_watch(root: Path) -> tuple[int, dict[str, int]]:
    # Linux 3.10 supports inotify but has no pidfd_open. These watches cover this
    # known batch's atomic completion record and its owned stdout/stderr closure.
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    libc.inotify_init1.argtypes = [ctypes.c_int]
    libc.inotify_init1.restype = ctypes.c_int
    libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    libc.inotify_add_watch.restype = ctypes.c_int
    descriptor = libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
    if descriptor < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    watches = {}
    try:
        for name, path, mask in (
            ("summary", root / "batch", 0x008 | 0x080),
            ("log", root / "launcher.log", 0x008),
        ):
            watch = libc.inotify_add_watch(descriptor, os.fsencode(path), mask)
            if watch < 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error), str(path))
            watches[name] = watch
    except OSError:
        os.close(descriptor)
        raise
    return descriptor, watches


async def _wait_readable(descriptor: int) -> None:
    """Wait on the Unix event-loop selector once, without a timer or polling."""
    loop = asyncio.get_running_loop()
    finished = loop.create_future()

    def readable() -> None:
        loop.remove_reader(descriptor)
        if not finished.done():
            finished.set_result(None)

    loop.add_reader(descriptor, readable)
    try:
        await finished
    finally:
        loop.remove_reader(descriptor)


def _dependency_events(descriptor: int, watches: dict[str, int]) -> list[str]:
    data, offset, relevant = os.read(descriptor, 65536), 0, []
    while offset < len(data):
        watch, mask, _, length = struct.unpack_from("iIII", data, offset)
        name = data[offset + 16:offset + 16 + length].rstrip(b"\0")
        offset += 16 + length
        if mask & (0x4000 | 0x8000):
            raise RuntimeError("Dependency inotify watch was lost or overflowed")
        if watch == watches["summary"] and name == b"summary.json":
            relevant.append("batch_summary")
        elif watch == watches["log"] and mask & 0x008:
            relevant.append("launcher_log_closed")
    return relevant


async def wait_for_predecessor(pid: int, root: Path, *, output: Path, event) -> dict:
    receipt = {"status": "queued", "reason": "resource queue", "method": "inotify",
               "pid": pid, "root": str(root), "queued": time.time(), "start_ticks": None}
    _write(output / "dependency.json", receipt)
    event("queued", **receipt)
    descriptor = None
    try:
        identity = _predecessor_identity(pid, root)
        receipt["already_exited"] = identity is None
        if identity is not None:
            receipt.update(identity)
            receipt["launcher_log_owned"] = _owns_launcher_log(pid, root)
            descriptor, watches = _open_dependency_watch(root)
            _write(output / "dependency.json", receipt)
        while True:
            # Subscribe first, then recheck to cover completion during setup.
            current = _predecessor_identity(pid, root) if identity is not None else None
            if (identity is not None and current is not None
                    and current["start_ticks"] != identity["start_ticks"]):
                raise ValueError("Predecessor PID was reused while registering its completion event")
            receipt["evidence"] = evidence = _dependency_evidence(root)
            process_ended = current is None or not _owns_launcher_log(pid, root)
            if evidence["ready"] and (evidence["summary_present"] or process_ended):
                receipt.update(status="released", completion_evidence=(
                    "batch_summary" if evidence["summary_present"] else
                    "process_exit" if current is None else "owned_log_closed"))
                event("dependency_completed", reason=receipt["reason"], method="inotify",
                      pid=pid, root=str(root), evidence=receipt["completion_evidence"])
                break
            if process_ended:
                receipt.update(status="blocked", error="Predecessor exited without terminal batch evidence")
                event("dependency_exit", reason=receipt["reason"], pid=pid, root=str(root),
                      terminal=False)
                break
            while True:
                await _wait_readable(descriptor)
                observed = _dependency_events(descriptor, watches)
                if observed:
                    event("dependency_event", method="inotify", pid=pid, observed=observed)
                    break
    except (OSError, ValueError, RuntimeError) as error:
        receipt.update(status="blocked", error=f"{type(error).__name__}: {error}")
    finally:
        if descriptor is not None:
            os.close(descriptor)
    receipt["finished"] = time.time()
    _write(output / "dependency.json", receipt)
    event("dependency_released" if receipt["status"] == "released" else "dependency_blocked",
          **receipt)
    return receipt


async def run_batch(roots: list[Path], *, output: Path, python: Path,
                    agent_cli: Path = _AGENT_CLI, max_resumes: int = 2,
                    after_pid: int | None = None, after_root: Path | None = None) -> dict:
    """Launch/wait at process boundaries; all actual resumes use the same root."""
    roots = [root.resolve() for root in roots]
    if (after_pid is None) != (after_root is None):
        raise ValueError("after_pid and after_root must be supplied together")
    if after_pid is not None and after_pid <= 0:
        raise ValueError("after_pid must be positive")
    after_root = after_root.resolve() if after_root is not None else None
    output, agent_cli = output.resolve(), agent_cli.resolve()
    # A venv entry point is commonly a symlink; resolving it loses that environment.
    python = python.absolute()
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("Supply a nonempty list of distinct prepared task roots")
    if max_resumes < 0 or max_resumes > 2:
        raise ValueError("max_resumes must be between zero and two")
    if not python.is_file() or not agent_cli.is_file():
        raise FileNotFoundError("The explicit Python executable and Agent CLI must exist")
    snapshots = [_snapshot(root) for root in roots]
    ids, ports = [], []
    for root, snapshot in zip(roots, snapshots):
        if snapshot["config"] is None or snapshot["state"] is None:
            raise ValueError(f"Task is not prepared: {root}")
        if snapshot["state"].get("resume_pending") is not None:
            raise ValueError(f"Budget extension is outside this supervisor's contract: {root}")
        if _live_owned_process(snapshot["host"].get("pid"), root):
            raise ValueError(f"A host already owns this task: {root}")
        config = snapshot["config"]
        ids.append(config["task_id"])
        if config.get("final_backend", "ngspice") == "native":
            ports.extend([config["native_gui_port"], config["native_engine_port"]])
    if len(set(ids)) != len(roots) or len(set(ports)) != len(ports):
        raise ValueError("Task IDs and native GUI/engine base ports must be distinct")
    if any(not snapshot["state"].get("terminal") for snapshot in snapshots):
        if not os.environ.get("DEEPSEEK_API_KEY"):
            raise RuntimeError("DEEPSEEK_API_KEY is not configured; no student was launched")
    output.mkdir(parents=True, exist_ok=False)
    events = output / "events.jsonl"
    initial_launches = []

    def event(kind: str, **details) -> None:
        entry = {"event": kind, "time": time.time(), **details}
        with events.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(entry, ensure_ascii=False, allow_nan=False), flush=True)

    async def student(index: int, root: Path, initial: dict) -> dict:
        current, attempts, used_evidence = initial, [], set()
        original_budget = _budget_identity(initial)
        original_clock = (initial["state"].get("started"), initial["state"].get("deadline"))
        numerical_floor = initial["state"].get("numerical_used_seconds", 0.)
        if current["state"].get("terminal"):
            result = _result(root, current, attempts,
                             {"reason": "already_terminal", "recover": False})
            _write(output / f"student-{index + 1}-result.json", result)
            return result
        for attempt in range(max_resumes + 1):
            if _live_owned_process(current["host"].get("pid"), root):
                raise RuntimeError(f"Another host acquired the task: {root}")
            command = [str(python), str(agent_cli), "run", "--root", str(root)]
            log_path = output / f"student-{index + 1}-attempt-{attempt}.log"
            started = time.time()
            with log_path.open("wb") as log:
                process = await asyncio.create_subprocess_exec(
                    *command, cwd=agent_cli.parents[1], stdout=log, stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )
                event("started" if attempt == 0 else "resumed", root=str(root),
                      task_id=initial["config"]["task_id"], attempt=attempt, pid=process.pid,
                      log_path=str(log_path), command=command)
                if attempt == 0:
                    initial_launches.append({"root": str(root), "pid": process.pid,
                                             "task_id": initial["config"]["task_id"],
                                             "started": started, "log_path": str(log_path)})
                    if len(initial_launches) == len(roots):
                        _write(output / "started.json", {"status": "all_children_started",
                            "tasks": initial_launches, "time": time.time()})
                returncode = await process.wait()
            current = _snapshot(root)
            record = {"attempt": attempt, "pid": process.pid, "started": started,
                      "finished": time.time(), "returncode": returncode, "log_path": str(log_path)}
            attempts.append(record)
            clock = (current["state"].get("started"), current["state"].get("deadline"))
            if original_clock == (None, None):
                original_clock = clock
            if (_budget_identity(current) != original_budget or clock != original_clock
                    or current["state"].get("numerical_used_seconds", 0.) < numerical_floor):
                reason = {"recover": False, "reason": "task_budget_or_clock_changed"}
            else:
                numerical_floor = current["state"].get("numerical_used_seconds", 0.)
                reason = recovery_reason(root, current, returncode=returncode, started=started)
            record["classification"] = reason
            event("exited", root=str(root), task_id=initial["config"]["task_id"], **record)
            evidence = json.dumps({key: reason.get(key) for key in ("reason", "evidence")},
                                  sort_keys=True)
            if reason["recover"] and evidence in used_evidence:
                reason = {**reason, "recover": False, "reason": "unchanged_recovery_evidence"}
            if reason["recover"] and attempt == max_resumes:
                reason = {**reason, "recover": False, "reason": "same_task_resume_limit"}
            if not reason["recover"]:
                break
            used_evidence.add(evidence)
        result = _result(root, current, attempts, reason)
        _write(output / f"student-{index + 1}-result.json", result)
        event("student_finished", root=str(root), outcome=result["outcome"],
              terminal=result["terminal"], targets_met=result["targets_met"])
        return result

    with ExitStack() as locks:
        for root in roots:
            handle = locks.enter_context((root / "student-batch.lock").open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another batch supervisor owns {root}") from error
        dependency = None
        if after_pid is not None:
            dependency = await wait_for_predecessor(
                after_pid, after_root, output=output, event=event)
            if dependency["status"] == "released":
                for root, initial in zip(roots, snapshots):
                    current = _snapshot(root)
                    if (current["state"] != initial["state"]
                            or _budget_identity(current) != _budget_identity(initial)
                            or _live_owned_process(current["host"].get("pid"), root)):
                        dependency.update(status="blocked", error="Queued task state or ownership changed")
                        _write(output / "dependency.json", dependency)
                        event("dependency_blocked", **dependency)
                        break
            if dependency["status"] != "released":
                summary = {
                    "roots": [str(root) for root in roots], "students": [],
                    "all_terminal": False, "target_pass_count": 0, "native_target_pass_count": 0,
                    "status": "blocked_dependency", "reason": "resource queue",
                    "dependency": dependency, "finished": time.time(), "events_path": str(events),
                }
                _write(output / "summary.json", summary)
                event("batch_blocked", reason="resource queue",
                      summary_path=str(output / "summary.json"))
                return summary
        event("batch_started", roots=[str(root) for root in roots], max_resumes=max_resumes,
              base_ports=ports, port_note="Base ports checked; actual backend port spans are host configured")
        finished = await asyncio.gather(
            *(student(index, root, snapshot)
              for index, (root, snapshot) in enumerate(zip(roots, snapshots))),
            return_exceptions=True,
        )
    outcomes = []
    for index, value in enumerate(finished):
        if isinstance(value, BaseException):
            value = {"root": str(roots[index]), "task_id": ids[index],
                     "outcome": "supervisor_error", "terminal": False, "targets_met": False,
                     "error_type": type(value).__name__, "error": str(value)}
            _write(output / f"student-{index + 1}-result.json", value)
            event("student_supervisor_error", **value)
        outcomes.append(value)
    summary = {"roots": [str(root) for root in roots], "students": outcomes,
               "all_terminal": all(item["terminal"] for item in outcomes),
               "target_pass_count": sum(item["targets_met"] for item in outcomes),
               "native_target_pass_count": sum(item["targets_met"] and item.get("native_verified", False)
                                               for item in outcomes),
               "finished": time.time(), "events_path": str(events)}
    if dependency is not None:
        summary["dependency"] = dependency
    _write(output / "summary.json", summary)
    event("batch_finished", all_terminal=summary["all_terminal"],
          target_pass_count=summary["target_pass_count"],
          native_target_pass_count=summary["native_target_pass_count"],
          summary_path=str(output / "summary.json"))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--agent-cli", type=Path, default=_AGENT_CLI)
    parser.add_argument("--max-resumes", type=int, default=2, choices=(0, 1, 2))
    parser.add_argument("--after-pid", type=int,
                        help="Queue until this known Case2 batch supervisor exits")
    parser.add_argument("--after-root", type=Path,
                        help="Expected predecessor round root (paired with --after-pid)")
    args = parser.parse_args()
    if (args.after_pid is None) != (args.after_root is None):
        parser.error("--after-pid and --after-root must be supplied together")
    summary = asyncio.run(run_batch(args.root, output=args.output, python=args.python,
                                   agent_cli=args.agent_cli, max_resumes=args.max_resumes,
                                   after_pid=args.after_pid, after_root=args.after_root))
    raise SystemExit(0 if summary["all_terminal"] else 2)


if __name__ == "__main__":
    main()
