from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

_SECRET_RE = re.compile(r"(api[_-]?key|authorization|token|secret)", re.IGNORECASE)
_TOKEN_USAGE_KEYS = {
    "raw_tokenizer_tokens",
    "estimated_input_tokens",
    "actual_prompt_tokens",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
    "audio_tokens",
    "accepted_prediction_tokens",
    "rejected_prediction_tokens",
    "input_tokens_details",
    "output_tokens_details",
    "prompt_tokens_details",
    "completion_tokens_details",
}


def _is_secret_key(key: object) -> bool:
    normalized = str(key).lower()
    return normalized not in _TOKEN_USAGE_KEYS and bool(_SECRET_RE.search(normalized))


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "***REDACTED***" if _is_secret_key(key) else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


class AuditLogger:
    def __init__(
        self,
        path: Path,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.path = path
        self.event_sink = event_sink
        self._write_lock = Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **details: Any) -> None:
        row = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": event,
            **_redact(details),
        }
        with self._write_lock:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        if self.event_sink is not None:
            self.event_sink(row)

    def count(self, prefix: str) -> int:
        if not self.path.exists():
            return 0
        count = 0
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    if json.loads(line).get("event", "").startswith(prefix):
                        count += 1
                except json.JSONDecodeError:
                    continue
        return count

    def llm_usage(self) -> dict[str, int]:
        """Aggregate provider-reported usage from successful LLM calls."""

        totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        if not self.path.exists():
            return totals
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event") != "llm.call":
                    continue
                usage = row.get("usage", {})
                if not isinstance(usage, dict):
                    continue
                input_tokens = _integer_usage(
                    usage.get("input_tokens", usage.get("prompt_tokens", 0))
                )
                output_tokens = _integer_usage(
                    usage.get("output_tokens", usage.get("completion_tokens", 0))
                )
                total_tokens = _integer_usage(usage.get("total_tokens", 0))
                totals["input_tokens"] += input_tokens
                totals["output_tokens"] += output_tokens
                totals["total_tokens"] += total_tokens or input_tokens + output_tokens
        return totals


def _integer_usage(value: Any) -> int:
    return int(value) if isinstance(value, (int, float)) and value >= 0 else 0
