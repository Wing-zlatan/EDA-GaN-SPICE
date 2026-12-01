import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
import zipfile

import numpy as np

from gan_agent.service import GanService, read_json, write_json


def live_owner(pid, root):
    if not isinstance(pid, int):
        return False
    path = Path("/proc") / str(pid) / "cmdline"
    try:
        return str(root).encode() in path.read_bytes().split(b"\0")
    except FileNotFoundError:
        return False


def request_pause(root: Path, transition: Path, *, model: str):
    root, transition = root.resolve(), transition.resolve()
    if not transition.is_relative_to(root / "continuations"):
        raise ValueError("Pause receipt must stay in this batch's continuations directory")
    config = read_json(root / "experiment.json")
    tasks = []
    for arm in config["arms"]:
        task = root / arm["name"]
        state, settings = read_json(task / "state.json"), read_json(task / "agent.json")
        if arm["model"] != model or settings["model"] != model:
            raise ValueError("Pause scope differs from the explicitly selected model")
        if state["terminal"] or (task / "STOP").exists():
            raise ValueError("Only active tasks can enter a new explicit pause: " + str(task))
        tasks.append((arm, task, state, settings))
    transition.mkdir(parents=True, exist_ok=False)
    records = []
    for arm, task, state, settings in tasks:
        before = transition / arm["name"] / "before"
        before.mkdir(parents=True)
        for name in ("state.json", "agent.json", "host.json", "model-usage.json"):
            shutil.copy2(task / name, before / name)
        pending = state.get("pending") or {}
        records.append({"arm": arm["name"], "task_id": settings["task_id"],
                        "pause_requested_epoch": time.time(), "old_workers": settings["workers"],
                        "started": state["started"], "old_deadline": state["deadline"],
                        "pending_id": pending.get("id"), "pending_status": pending.get("status")})
    receipt = {"authorization": "User requested a fix and same-checkpoint continuation; preserve every log segment",
               "tasks": records, "model": model}
    write_json(transition / "pause.json", receipt)
    for _, task, _, _ in tasks:
        (task / "STOP").write_text("User authorized pause for same-checkpoint code continuation.\n", encoding="utf-8")
    return {"transition": str(transition), "stop_requested": [row["arm"] for row in records]}


def prepare_continuation(root: Path, transition: Path, *, workers: int, model: str, code_commit: str):
    root, transition = root.resolve(), transition.resolve()
    if not transition.is_relative_to(root / "continuations") or not 1 <= workers <= 8:
        raise ValueError("Continuation must be inside this batch; workers must be in [1, 8]")
    if not (root / "final-summary.json").exists():
        raise ValueError("Wait for the previous batch supervisor to close before continuation")
    pause = read_json(transition / "pause.json")
    config = read_json(root / "experiment.json")
    rows = {row["arm"]: row for row in pause["tasks"]}
    if set(rows) != {arm["name"] for arm in config["arms"]}:
        raise ValueError("Pause receipt and explicit batch arms differ")
    prepared = []
    for arm in config["arms"]:
        task = root / arm["name"]
        state, settings = read_json(task / "state.json"), read_json(task / "agent.json")
        host, usage = read_json(task / "host.json"), read_json(task / "model-usage.json")
        if arm["model"] != model or settings["model"] != model:
            raise ValueError("This continuation must only contain the explicitly selected model")
        if state["status"] != "user_stopped" or not state["terminal"]:
            raise ValueError(f"Task did not settle its explicit stop: {task}")
        pending = state.get("pending")
        if pending and (pending.get("status") != "queued" or pending.get("pid")
                        or (task / "jobs" / pending["id"]).exists()):
            raise ValueError(f"Pending action has execution evidence requiring recovery: {task}")
        if live_owner(host.get("pid"), task) or not (task / "STOP").is_file():
            raise ValueError(f"Task still has an owner or no stop marker: {task}")
        if usage.get("pendingRequests"):
            raise ValueError(f"Provider usage must settle before continuation: {task}")
        delivery = read_json(task / "delivery.json")
        elapsed = float(delivery["budget"]["elapsed_seconds"])
        remaining = float(settings["wall_seconds"]) - elapsed
        if remaining <= 0 or (transition / arm["name"] / "paused").exists():
            raise ValueError(f"No remaining original budget, or continuation already prepared: {task}")
        prepared.append((arm, task, state, settings, elapsed, remaining))

    records = []
    for arm, task, state, settings, elapsed, remaining in prepared:
        archive = transition / arm["name"] / "paused"
        archive.mkdir(parents=True)
        for name in ("state.json", "agent.json", "host.json", "model-usage.json"):
            shutil.copy2(task / name, archive / name)
        shutil.copytree(task / "context", archive / "context")
        with sqlite3.connect(f"file:{task / 'agent-checkpoints.sqlite'}?mode=ro", uri=True) as source:
            with sqlite3.connect(archive / "agent-checkpoints.sqlite") as destination:
                source.backup(destination)
        log = (task / "events.jsonl").read_bytes()
        job_id = rows[arm["name"]].get("pending_id")
        phase = task / "phases" / job_id if job_id else None
        partial = None
        if phase is not None and (phase / "best.json").exists():
            partial = {"job_id": job_id, "best_path": str(phase / "best.json"),
                       "responses_path": str(phase / "best_responses.npz"),
                       "plan_path": str(phase / "phase.json"),
                       "scope": "Interrupted fit's saved local best; full validation/continuation remains an Agent decision"}
            try:
                with np.load(phase / "best_responses.npz", allow_pickle=False) as arrays:
                    partial["saved_responses_finite"] = bool(arrays.files) and all(
                        np.isfinite(arrays[key]).all() for key in arrays.files)
            except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
                partial["saved_responses_finite"] = False
                partial["saved_responses_error"] = str(error)
        record = {"arm": arm["name"], "task_id": settings["task_id"],
                  "elapsed_before_segment": elapsed, "remaining_seconds": remaining,
                  "old_deadline": state["deadline"], "numerical_used_seconds": state["numerical_used_seconds"],
                  "working": state["working"], "best": state["best"],
                  "preserved_pending_id": (state.get("pending") or {}).get("id"),
                  "event_prefix_bytes": len(log), "event_prefix_sha256": hashlib.sha256(log).hexdigest(),
                  "existing_request_ids": sorted(path.name for path in (task / "requests").iterdir() if path.is_dir()),
                  "interrupted_fit": partial}
        # 同一任务/账本/检查点继续；只排除明确暂停的停机间隔，不增加总预算。
        now = time.time()
        state.update(terminal=False, status="running", clock_segment_started=now,
                     elapsed_before_segment=elapsed, deadline=now + remaining)
        state.pop("stop_reason", None)
        settings["workers"] = workers
        write_json(task / "agent.json", settings)
        write_json(task / "state.json", state)
        (task / "STOP").replace(archive / "STOP")
        (task / "delivery.json").replace(archive / "delivery.json")
        service = GanService(task)
        receipt = {"tool": "runtime_continuation", "status": "authorized_continuation",
                   "code_commit": code_commit, "workers": workers,
                   "remaining_original_seconds": remaining, "interrupted_fit": partial,
                   "checkpoint": str(task / "agent-checkpoints.sqlite"),
                   "preserved_pending_id": record["preserved_pending_id"],
                   "reason": f"用户授权暂停后以效率改造版本和每路{workers} workers从原会话断点续跑；不新增实验预算。"}
        # 未执行的已接受动作必须保持原事件和编号；新 host 会先执行它。
        if state.get("pending") is None:
            service._next_event(receipt)
        (task / "context/project.md").write_text(service.project_context(), encoding="utf-8")
        with (task / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "runtime_continuation", "time": now,
                "task_id": settings["task_id"], "event_id": service.state()["event_id"],
                "receipt": receipt}, ensure_ascii=False) + "\n")
        record.update(new_deadline=state["deadline"], segment_started=now)
        records.append(record)
    shutil.copy2(root / "experiment.json", transition / "previous-experiment.json")
    (root / "final-summary.json").replace(transition / "previous-final-summary.json")
    config["workers"] = workers
    write_json(root / "experiment.json", config)
    result = {"code_commit": code_commit, "workers": workers, "model": model,
              "clock_policy": "Original active elapsed and total limits retained; explicit pause gap excluded",
              "tasks": records, "original_code_commit": read_json(root / "launch.json")["code_commit"]}
    write_json(transition / "continuation.json", result)
    return result


def combine_logs(root: Path, transition: Path):
    continuation = read_json(transition / "continuation.json")
    continuations = sorted((read_json(path) | {"path": path.parent}
                       for path in (root / "continuations").glob("*/continuation.json")),
                      key=lambda item: min(row["segment_started"] for row in item["tasks"]))
    starts = []
    for folder in [root / "batch", *(item["path"] / "batch" for item in continuations)]:
        for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event["event"] in {"started", "resumed"}:
                starts.append(event)
    rows = []
    for record in continuation["tasks"]:
        task = root / record["arm"]
        prefix = (task / "events.jsonl").read_bytes()[:record["event_prefix_bytes"]]
        if hashlib.sha256(prefix).hexdigest() != record["event_prefix_sha256"]:
            raise ValueError("Historical event prefix changed: " + str(task))
        requests = {path.name for path in (task / "requests").iterdir() if path.is_dir()}
        if not set(record["existing_request_ids"]) <= requests:
            raise ValueError("Historical provider records disappeared: " + str(task))
        output = transition / "combined-logs" / record["arm"]
        shutil.copytree(task / "trace", output, dirs_exist_ok=True)
        segments = sorted((event for event in starts if event["root"] == str(task)), key=lambda event: event["time"])
        with (output / "host.log").open("wb") as stream:
            for event in segments:
                path = Path(event["log_path"])
                stream.write(("\n# source: " + str(path) + "\n").encode())
                stream.write(path.read_bytes())
        rows.append({"arm": record["arm"], "old_requests": len(record["existing_request_ids"]),
                     "total_requests": len(requests), "event_prefix_preserved": True,
                     "host_segments": [event["log_path"] for event in segments], "output": str(output)})
    result = {"source_code_versions": list(dict.fromkeys([
                  continuation["original_code_commit"], *(item["code_commit"] for item in continuations)])),
              "same_task_checkpoints_and_raw_logs": True, "arms": rows}
    write_json(transition / "combined-logs/index.json", result)
    return result


def inspect_continuation(root: Path, transition: Path):
    result = {"summary_exists": (transition / "final-summary.json").is_file(),
              "combined_logs_exist": (transition / "combined-logs/index.json").is_file(), "tasks": []}
    for arm in read_json(root / "experiment.json")["arms"]:
        task = root / arm["name"]
        state, host = read_json(task / "state.json"), read_json(task / "host.json")
        pending = state.get("pending") or {}
        result["tasks"].append({"arm": arm["name"], "status": state["status"], "terminal": state["terminal"],
            "host_state": host.get("state"), "host_live": live_owner(host.get("pid"), task),
            "workers": read_json(task / "agent.json")["workers"],
            "pending": {key: pending.get(key) for key in ("id", "tool", "status", "pid")},
            "remaining_seconds": max(0, state["deadline"] - time.time()),
            "summary_path": str(transition / "final-summary.json")})
    return result
