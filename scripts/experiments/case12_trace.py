#!/usr/bin/env python3
"""Export compact factual call evidence from an existing task; no simulations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def rows(path: Path):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def keep(data: dict, names: tuple[str, ...]) -> dict:
    return {name: data[name] for name in names if name in data}


def write_rows(path: Path, entries: list[dict]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n"
                            for item in entries), encoding="utf-8")


def export_trace(root: Path) -> dict:
    root = root.resolve()
    config = read(root / "agent.json", {})
    state = read(root / "state.json", {})
    target = root / "trace"
    target.mkdir(exist_ok=True)
    llm, tool_calls = [], []
    for folder in sorted((root / "requests").glob("*")):
        if not folder.is_dir():
            continue
        request = read(folder / "request.json", {})
        response = read(folder / "response.json", {})
        meta = read(folder / "request-meta.json", {})
        failure = read(folder / "failure.json")
        calls = []
        for choice in response.get("choices", []):
            for call in choice.get("message", {}).get("tool_calls", []):
                function = call.get("function", {})
                calls.append({"id": call.get("id"), "name": function.get("name")})
                arguments = function.get("arguments", "{}")
                try:
                    arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                except json.JSONDecodeError:
                    arguments = {"unparsed_arguments": True}
                tool_calls.append({"request_id": folder.name, "tool_call_id": call.get("id"),
                    "method": function.get("name"), "arguments": arguments})
        llm.append({"request_id": folder.name, "requested_model": request.get("model"),
            "returned_model": response.get("model"), "provider_id": response.get("id"),
            "provider_created": response.get("created"), "purpose": meta.get("purpose"),
            "status": "response_saved" if response else "failed" if failure else "pending",
            "usage": response.get("usage"), "wait": read(folder / "model-wait.json"),
            "finish_reasons": [choice.get("finish_reason") for choice in response.get("choices", [])],
            "tool_calls": calls, "failure": failure,
            "recovery": read(folder / "recovery.json"), "evidence": str(folder)})
    tools, scheduler = [], []
    for event in rows(root / "events.jsonl"):
        base = keep(event, ("event", "time", "task_id", "event_id", "previous_event_id",
                            "started", "elapsed_seconds"))
        if event.get("event") == "tool":
            arguments, result = event.get("args", {}), event.get("result", {})
            matches = [call for call in tool_calls if call["method"] == event.get("method")
                       and call["arguments"] == arguments]
            identity = matches.pop(0) if matches else {}
            if identity:
                tool_calls.remove(identity)
            plan = arguments.get("plan", {})
            tools.append({**base, "method": event.get("method"),
                **keep(identity, ("request_id", "tool_call_id")),
                "arguments": {**keep(arguments, ("parent_card", "card", "kind", "reason", "evidence", "expected",
                    "refutation", "decision", "inductances_H", "overrides", "backend", "script", "query", "names")),
                    **({"plan": plan} if plan else {})},
                "result": keep(result, ("status", "error", "decision_committed", "job_id", "action", "tool",
                    "event_id", "candidate_id", "result_path", "evidence_path", "score", "full_evaluation",
                    "reason", "elapsed_seconds", "log_path", "exit_code")),
                "source": str(root / "events.jsonl")})
        else:
            scheduler.append({**base, **keep(event, ("pending", "receipt", "review", "error", "deadline")),
                "result": keep(event.get("result", {}), ("status", "runtime_status", "event_id", "pending",
                    "best", "working", "terminal", "error", "stop_reason"))})
    mcp = []
    for path in sorted((root / "jobs").rglob("audit.jsonl")):
        for index, event in enumerate(rows(path), 1):
            mcp.append({"source": str(path), "record": index,
                **keep(event, ("event", "time", "timestamp", "method", "tool", "tool_name", "name",
                    "request_id", "id", "status", "elapsed_seconds", "duration_seconds", "error",
                    "success", "phase", "action"))})
    for name, data in (("llm", llm), ("tools", tools), ("scheduler", scheduler), ("mcp", mcp)):
        write_rows(target / f"{name}.jsonl", data)
    index = {"task_id": config.get("task_id"), "model": config.get("model"),
        "metric": config.get("metric"), "task": config.get("task"),
        "status": state.get("status"), "terminal": state.get("terminal"),
        "deadline": state.get("deadline"), "delivery": read(root / "delivery.json"),
        "counts": {"llm": len(llm), "tools": len(tools), "scheduler": len(scheduler), "mcp": len(mcp)},
        "files": {name: str(target / f"{name}.jsonl") for name in ("llm", "tools", "scheduler", "mcp")},
        "source_state": str(root / "state.json"), "unmatched_provider_tool_calls": len(tool_calls),
        "note": "Derived from saved public call evidence; no prompts, response prose or hidden reasoning are synthesized."}
    path = target / "index.json"
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"task_id": config.get("task_id"), "index_path": str(path), "counts": index["counts"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_trace(args.root), ensure_ascii=False, indent=2))
