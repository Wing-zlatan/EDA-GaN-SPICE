"""DeepSeek calls with a shared usage ledger and protected closing review budget."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import json
import math
from pathlib import Path
import time
from typing import Any

import openai

from langchain_core.exceptions import ModelError
from pydantic import Field

from .compat.patched_deepseek import PatchedChatDeepSeek


DEFAULT_TOKEN_LIMIT = 20_000_000
DEFAULT_REVIEW_RESERVE_TOKENS = 2_000_000


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class ModelBudgetComplete(ModelError):
    pass


class ModelUsagePending(ModelError):
    """Unknown provider usage blocks admission without proving exhaustion."""


class RecoverableModelError(ModelError):
    def __init__(self, message: str, folder: Path):
        super().__init__(message)
        self.folder = folder


def transient_provider_error(error: Exception) -> bool:
    if isinstance(error, (openai.APIConnectionError, TimeoutError, ConnectionError)):
        return True
    status = getattr(error, "status_code", None)
    return isinstance(status, int) and (status in {408, 409, 429} or 500 <= status < 600)


def _confirmed_bad_request(failure: Mapping[str, Any]) -> bool:
    if failure.get("type") != "BadRequestError":
        return False
    if "status_code" in failure:
        return failure["status_code"] == 400
    # Older hosts recorded only the SDK error class and its formatted HTTP reply.
    detail = failure.get("error")
    return isinstance(detail, str) and detail.startswith("Error code: 400 - ")


class Ledger:
    def __init__(
        self,
        root: str | Path,
        total_limit: int = DEFAULT_TOKEN_LIMIT,
        seed: Mapping[str, Any] | None = None,
        deadline: float | None = None,
        *,
        review_reserve_tokens: int = DEFAULT_REVIEW_RESERVE_TOKENS,
        reopen_settled_reservation: bool = False,
        allow_accounted_unknown: bool = False,
    ):
        if total_limit <= 0 or not 0 <= review_reserve_tokens <= total_limit:
            raise ValueError("The review reserve must fit inside the positive total token limit")
        self.root = Path(root)
        self.total_limit = total_limit
        self.review_reserve_tokens = review_reserve_tokens
        self.reopen_settled_reservation = reopen_settled_reservation
        self.allow_accounted_unknown = allow_accounted_unknown
        self.deadline = deadline if deadline is not None else math.inf
        self.path = self.root / "model-usage.json"
        self.usage = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else dict(seed or {})
        for key in ("requests", "totalTokens", "inputTokens", "cacheReadTokens", "outputTokens", "unknownUsage",
                    "unsettledReservedTokens"):
            self.usage.setdefault(key, 0)
        self.usage.setdefault("modelWaitSeconds", 0.0)
        self.usage.setdefault("closing", False)
        self.usage.setdefault("closingReason", None)
        self._rejected_requests: set[Path] = set()
        self.observations: list[dict[str, Any]] = []
        self._max_input_ratios = dict(self.usage.get("maxInputTokensPerByte", {}))
        saved_observations = self.usage.get("tokenObservations", [])
        if saved_observations:
            for row in saved_observations:
                self._observe(row["purpose"], row["bytes"], row["input"])
        else:
            self._restore_request_observations()
        if self.allow_accounted_unknown:
            self.reconcile_requests()
        self.save()

    def reconcile_requests(self) -> None:
        # Called only by the resumed task owner. A durable response is settled
        # exactly once; a lost model response cannot have executed host tools.
        for request_id, pending in list(self.usage.get("pendingRequests", {}).items()):
            folder = self.root / "requests" / request_id
            response = folder / "response.json"
            raw = json.loads(response.read_text()) if response.is_file() else None
            if raw is not None and raw.get("usage") is not None:
                payload = json.loads((folder / "request.json").read_text())
                try:
                    self.settle(folder, pending["reserved_tokens"], raw, pending["purpose"], payload)
                except ModelBudgetComplete as error:
                    self.enter_closing(str(error), basis="provider_usage")
            else:
                self.usage["pendingRequests"].pop(request_id)
                self.usage["unknownUsage"] += 1
                self.account_unknown(folder, pending["reserved_tokens"])
                write(folder / "recovery.json", {
                    "reason": "Interrupted request; response abandoned during owner resume",
                    "partial_actions_executed": False, "reserved_tokens_retained": pending["reserved_tokens"],
                })
        for request_id, reserved in list(self.usage.get("accountedUnknownRequests", {}).items()):
            folder = self.root / "requests" / request_id
            response = folder / "response.json"
            raw = json.loads(response.read_text()) if response.is_file() else None
            if raw is None or raw.get("usage") is None:
                continue
            meta = json.loads((folder / "request-meta.json").read_text())
            payload = json.loads((folder / "request.json").read_text())
            self.usage["accountedUnknownRequests"].pop(request_id)
            self.usage["unknownUsage"] -= 1
            try:
                self.settle(folder, reserved, raw, meta["purpose"], payload)
            except ModelBudgetComplete as error:
                self.enter_closing(str(error), basis="provider_usage")
        # Older ledgers had failure receipts but no pending-request map.
        for failure_path in sorted((self.root / "requests").glob("*/failure.json")):
            folder = failure_path.parent
            failure = json.loads(failure_path.read_text())
            rejected = _confirmed_bad_request(failure)
            if rejected:
                self._rejected_requests.add(folder)
            if folder.name in self.usage.get("accountedUnknownRequests", {}):
                continue
            response = folder / "response.json"
            if response.is_file() and json.loads(response.read_text()).get("usage") is not None:
                continue
            if not rejected and failure.get("type") not in {"APIConnectionError", "APITimeoutError", "TimeoutError",
                                                            "RateLimitError", "InternalServerError", "CancelledError"}:
                continue
            meta = json.loads((folder / "request-meta.json").read_text())
            reserved = meta["reserved_tokens"]
            if rejected:
                accounted = self.usage.get("accountedUnknownRequests", {})
                if (len(accounted) >= self.usage["unknownUsage"]
                        or reserved > self.usage["unsettledReservedTokens"] - sum(accounted.values())):
                    continue  # The old ledger cannot corroborate this outstanding reservation.
            self.account_unknown(folder, reserved)

    def save(self) -> None:
        self.usage["tokenObservations"] = self.observations
        self.usage["maxInputTokensPerByte"] = self._max_input_ratios
        write(self.path, self.usage)

    def _observe(self, purpose: str, payload_bytes: int, input_tokens: int) -> None:
        if payload_bytes <= 0 or input_tokens < 0:
            raise ValueError("Token observations require positive payload bytes and nonnegative input tokens")
        ratio = input_tokens / payload_bytes
        self._max_input_ratios[purpose] = max(ratio, self._max_input_ratios.get(purpose, 0.0))
        self.observations.append({"purpose": purpose, "bytes": payload_bytes, "input": input_tokens})
        recent = []
        counts: dict[str, int] = {}
        for row in reversed(self.observations):
            count = counts.get(row["purpose"], 0)
            if count < 5:
                recent.append(row)
                counts[row["purpose"]] = count + 1
        self.observations = list(reversed(recent))

    def _restore_request_observations(self) -> None:
        # Old V0.19 ledgers did not persist estimator samples. Reuse only actual
        # recorded provider usage; failed/unsettled requests are not observations.
        for meta_path in sorted((self.root / "requests").glob("*/request-meta.json")):
            response_path = meta_path.with_name("response.json")
            if not response_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            response = json.loads(response_path.read_text(encoding="utf-8"))
            usage = response.get("usage")
            if usage is not None:
                self._observe(meta["purpose"], meta["bytes"], usage["prompt_tokens"])

    @property
    def blocking_unknown_usage(self) -> int:
        accounted = len(self.usage.get("accountedUnknownRequests", {})) if self.allow_accounted_unknown else 0
        return max(0, self.usage["unknownUsage"] - accounted)

    def account_unknown(self, folder: Path, reserved: int, *, provider_rejected: bool = False) -> None:
        # No refund and no fabricated usage. The missing response is abandoned;
        # its original estimated input + maximum output remains reserved.
        self.usage.setdefault("accountedUnknownRequests", {})[folder.name] = reserved
        if provider_rejected:
            self._rejected_requests.add(folder)
        self.save()

    def remaining(self) -> int:
        return self.total_limit - self.usage["totalTokens"] - self.usage["unsettledReservedTokens"]

    @property
    def closing(self) -> bool:
        return bool(self.usage["closing"])

    @property
    def model_wait_seconds(self) -> float:
        return float(self.usage["modelWaitSeconds"])

    def enter_closing(self, reason: str, *, basis: str | None = None) -> None:
        if not self.closing:
            self.usage.update(closing=True, closingReason=reason, closingBasis=basis)
            self.save()

    def can_start_numerical(self, required_review_tokens: int | None = None) -> bool:
        required = max(self.review_reserve_tokens, required_review_tokens or 0)
        return (
            not self.closing
            and not self.blocking_unknown_usage
            and self.remaining() >= required
            and time.time() + 5 < self.deadline
        )

    def require_numerical_admission(self, required_review_tokens: int | None = None) -> None:
        """Keep unknown usage reserved; only observed limits trigger closure."""
        if self.can_start_numerical(required_review_tokens):
            return
        required = max(self.review_reserve_tokens, required_review_tokens or 0)
        if time.time() + 5 >= self.deadline:
            reason = "The wall-clock deadline leaves no time for another numerical action and review"
        elif self.blocking_unknown_usage or (
            self.usage["unsettledReservedTokens"] > 0
            and self.total_limit - self.usage["totalTokens"] >= required
            and self.remaining() < required
        ):
            raise ModelUsagePending("Provider usage remains unresolved; its original reservation blocks admission")
        elif self.closing:
            reason = self.usage["closingReason"] or "Closing review is already active"
        else:
            reason = f"Result review needs {required} protected tokens; {self.remaining()} remain"
        self.enter_closing(reason)
        raise ModelBudgetComplete(f"No new numerical action admitted: {reason}")

    def state(self) -> dict[str, Any]:
        remaining = self.remaining()
        return {
            "total_limit_tokens": self.total_limit,
            "used_tokens": self.usage["totalTokens"],
            "actual_remaining_tokens": self.total_limit - self.usage["totalTokens"],
            "unknown_usage_requests": self.usage["unknownUsage"],
            "unsettled_reserved_tokens": self.usage["unsettledReservedTokens"],
            "remaining_tokens": remaining,
            "review_reserve_tokens": self.review_reserve_tokens,
            "ordinary_remaining_tokens": max(0, remaining - self.review_reserve_tokens),
            "closing": self.closing,
            "closing_reason": self.usage["closingReason"],
            "can_start_numerical": self.can_start_numerical(),
            "model_wait_seconds": self.model_wait_seconds,
        }

    @staticmethod
    def size(payload: Mapping[str, Any]) -> int:
        return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    def context_tokens(self, payload: Mapping[str, Any]) -> int:
        recent = [row for row in self.observations if row["purpose"] == "decision"][-5:]
        ratio = sum(row["input"] for row in recent) / sum(row["bytes"] for row in recent) if recent else .25
        return math.ceil(self.size(payload) * ratio)

    def estimate_request(self, payload: Mapping[str, Any], purpose: str = "decision") -> tuple[int, int]:
        observed_ratio = self._max_input_ratios.get(purpose)
        ratio = 1.15 * observed_ratio if observed_ratio is not None else .5
        estimated = math.ceil(self.size(payload) * ratio) + 1024
        maximum = payload.get("max_tokens", payload.get("max_completion_tokens", 8192))
        if not isinstance(maximum, int) or maximum <= 0:
            raise ValueError("A positive maximum output token count is required for budget reservation")
        return estimated, estimated + maximum

    def reserve(self, payload: Mapping[str, Any], purpose: str) -> tuple[Path, int]:
        estimated, reserved = self.estimate_request(payload, purpose)
        remaining = self.remaining()
        if time.time() + 5 >= self.deadline:
            raise ModelBudgetComplete("The model wall-clock deadline has been reached")
        for previous in self._rejected_requests:
            if payload == json.loads((previous / "request.json").read_text()):
                raise ModelError(f"Provider already rejected this unchanged request (HTTP 400, {previous.name}); "
                                 "correct the payload before another submission")
        if self.blocking_unknown_usage or (
            reserved > remaining and self.usage["unsettledReservedTokens"] > 0
            and reserved <= self.total_limit - self.usage["totalTokens"]
        ):
            raise ModelUsagePending("Provider usage remains unresolved; its original reservation blocks this request")
        if reserved > remaining:
            raise ModelBudgetComplete(f"Model total-cap reservation rejected: need {reserved}, available {remaining}")
        # Crossing the protection boundary changes allowed next actions; it must
        # not discard a numerical result that is already waiting for review.
        if remaining - reserved <= self.review_reserve_tokens:
            self.enter_closing("The current request needs the protected closing-review budget",
                               basis="request_reservation" if self.reopen_settled_reservation else None)
        self.usage["requests"] += 1
        self.usage["unsettledReservedTokens"] += reserved
        folder = self.root / "requests" / f"{self.usage['requests']:04d}"
        self.usage.setdefault("pendingRequests", {})[folder.name] = {
            "purpose": purpose, "reserved_tokens": reserved}
        write(folder / "request.json", payload)
        write(folder / "request-meta.json", {
            "purpose": purpose,
            "bytes": self.size(payload),
            "estimated_input_tokens": estimated,
            "reserved_tokens": reserved,
            "closing": self.closing,
            "total_limit_tokens": self.total_limit,
            "review_reserve_tokens": self.review_reserve_tokens,
            "system_messages": sum(row["role"] == "system" for row in payload["messages"]),
            "current_state_messages": sum(
                row["role"] == "user" and isinstance(row.get("content"), str)
                and row["content"].startswith("当前程序事实：") for row in payload["messages"]
            ),
        })
        self.save()
        return folder, reserved

    def record_model_wait(self, seconds: float) -> None:
        """Measure only the API await; outer numerical clocks may exclude it."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Model wait duration must be finite and nonnegative")
        self.usage["modelWaitSeconds"] += seconds
        self.save()

    def settle(self, folder: Path, reserved: int, raw: dict[str, Any], purpose: str,
               payload: Mapping[str, Any]) -> None:
        write(folder / "response.json", raw)
        self.usage.get("pendingRequests", {}).pop(folder.name, None)
        usage = raw.get("usage")
        if usage is None:
            self.usage["unknownUsage"] += 1
            self.save()
            raise ModelError("Provider omitted usage; reservation retained")
        self.usage["unsettledReservedTokens"] -= reserved
        self.usage["totalTokens"] += usage["total_tokens"]
        cached = usage.get("prompt_cache_hit_tokens",
                           (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        self.usage["inputTokens"] += usage["prompt_tokens"] - cached
        self.usage["cacheReadTokens"] += cached
        self.usage["outputTokens"] += usage["completion_tokens"]
        self._observe(purpose, self.size(payload), usage["prompt_tokens"])
        actual_remaining = self.total_limit - self.usage["totalTokens"]
        if actual_remaining <= self.review_reserve_tokens:
            self.enter_closing("Only the protected result-review budget remains", basis="provider_usage")
        elif self.remaining() <= self.review_reserve_tokens and self.usage["unsettledReservedTokens"]:
            if self.usage.get("closingBasis") == "request_reservation":
                self.usage.update(closing=False, closingReason=None, closingBasis=None)
        elif (self.reopen_settled_reservation and self.closing
              and self.usage.get("closingBasis") == "request_reservation"
              and not self.blocking_unknown_usage and time.time() + 5 < self.deadline):
            # A conservative pre-request estimate is not actual exhaustion.
            # Keep real/unsettled charges; reopen only the released reservation.
            self.usage.update(closing=False, closingReason=None, closingBasis=None)
        self.save()
        if self.usage["totalTokens"] > self.total_limit:
            raise ModelBudgetComplete(
                f"Provider-reported usage exceeded the total cap: {self.usage['totalTokens']} > {self.total_limit}; "
                "the response was saved and no further action was admitted"
            )


class BudgetedDeepSeek(PatchedChatDeepSeek):
    ledger: Ledger = Field(exclude=True)
    purpose: str = Field(default="decision", exclude=True)
    length_recovery_max_tokens: int | None = Field(default=None, exclude=True)
    transport_recovery: bool = Field(default=False, exclude=True)
    attempt_timeout_seconds: float = Field(default=240.0, gt=0, exclude=True)

    async def _recovery_wait(self, error: RecoverableModelError, attempt: int) -> None:
        remaining = self.ledger.deadline - time.time() - 5
        if remaining <= 0:
            raise ModelBudgetComplete("Original model deadline reached during recovery") from error
        delay = min(2 ** min(attempt, 5), 30.0, remaining)
        write(error.folder / "recovery.json", {
            "reason": str(error), "retry_delay_seconds": delay, "attempt": attempt,
            "partial_actions_executed": False, "deadline": self.ledger.deadline,
            "retained_reserved_tokens": self.ledger.usage["unsettledReservedTokens"],
        })
        # Stop remains responsive during provider backoff; it never starts work.
        while delay > 0:
            if (self.ledger.root / "user-stop.json").is_file():
                raise ModelBudgetComplete("Explicit user stop during model recovery")
            step = min(1.0, delay)
            await asyncio.sleep(step)
            delay -= step

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        payload["stream"] = False
        if self.purpose == "decision":
            payload["parallel_tool_calls"] = False
        if self.length_recovery_max_tokens is not None:
            previous = self.ledger.usage.get("outputTokenLimits", {}).get(self.purpose, 0)
            payload["max_tokens"] = min(self.length_recovery_max_tokens,
                                        max(payload["max_tokens"], previous))
        recovery_attempt = 0
        if self.transport_recovery:
            self.ledger.allow_accounted_unknown = True
        while True:
            if (self.transport_recovery or self.length_recovery_max_tokens is not None) and (self.ledger.root / "user-stop.json").is_file():
                raise ModelBudgetComplete("Explicit user stop before the next model request")
            try:
                folder, response, raw = await self._provider_request(payload)
            except RecoverableModelError as error:
                recovery_attempt += 1
                await self._recovery_wait(error, recovery_attempt)
                continue
            finish = raw["choices"][0]["finish_reason"]
            if finish in {"stop", "tool_calls"}:
                return self._create_chat_result(response)
            current = payload["max_tokens"]
            if (finish == "length" and self.length_recovery_max_tokens is not None
                    and raw["usage"]["completion_tokens"] >= current):
                maximum = self.length_recovery_max_tokens
                context = (self.profile or {}).get("max_input_tokens")
                if context is not None:
                    maximum = min(maximum, context - raw["usage"]["prompt_tokens"])
                larger = min(current * 2, maximum)
                if larger > current:
                    # This response is fully charged but never parsed as an
                    # action. The next reserve still enforces the same total
                    # limit and deadline; a length cap is not task exhaustion.
                    write(folder / "length-recovery.json", {
                        "previous_max_tokens": current, "next_max_tokens": larger,
                        "partial_actions_executed": False, "usage_settled": True,
                        "deadline": self.ledger.deadline,
                    })
                    self.ledger.usage.setdefault("outputTokenLimits", {})[self.purpose] = larger
                    self.ledger.save()
                    payload["max_tokens"] = larger
                    continue
            raise ModelError("Provider did not complete the response; partial actions were not executed")

    async def _provider_request(self, payload):
        folder, reserved = self.ledger.reserve(payload, self.purpose)
        try:
            started = time.monotonic()
            try:
                remaining = max(1, self.ledger.deadline - time.time())
                timeout = min(self.attempt_timeout_seconds, remaining)
                call = self.root_async_client.chat.completions.create(**payload, timeout=timeout)
                # SDK read timeouts alone do not cap the complete attempt.
                response = await asyncio.wait_for(call, timeout=timeout)
            finally:
                elapsed = time.monotonic() - started
                self.ledger.record_model_wait(elapsed)
                write(folder / "model-wait.json", {"purpose": self.purpose, "seconds": elapsed})
        except asyncio.CancelledError:
            self.ledger.usage.get("pendingRequests", {}).pop(folder.name, None)
            self.ledger.usage["unknownUsage"] += 1
            self.ledger.save()
            write(folder / "failure.json", {"type": "CancelledError", "error": "Model request cancelled; reservation retained"})
            raise
        except Exception as error:
            self.ledger.usage.get("pendingRequests", {}).pop(folder.name, None)
            self.ledger.usage["unknownUsage"] += 1
            self.ledger.save()
            detail = str(error).replace(self.openai_api_key.get_secret_value(), "[redacted]")
            failure: dict[str, Any] = {"type": type(error).__name__, "error": detail}
            if isinstance(error, openai.APIStatusError):
                failure["status_code"] = error.status_code
            write(folder / "failure.json", failure)
            if self.transport_recovery and _confirmed_bad_request(failure):
                # Provider rejection ends this request, but does not prove zero cost.
                self.ledger.account_unknown(folder, reserved, provider_rejected=True)
            if self.transport_recovery and transient_provider_error(error):
                self.ledger.account_unknown(folder, reserved)
                raise RecoverableModelError(detail, folder) from error
            raise ModelError(detail) from error
        if response is None:
            write(folder / "failure.json", {
                "type": "EmptyProviderResponse",
                "error": "Provider returned no response; reservation retained",
            })
            raw = {}  # Settle as missing usage before any response can reach the parser.
        else:
            raw = response.model_dump(mode="json", exclude_none=True)
        try:
            self.ledger.settle(folder, reserved, raw, self.purpose, payload)
        except ModelBudgetComplete:
            raise
        except ModelError as error:
            if not self.transport_recovery or raw.get("usage") is not None:
                raise
            self.ledger.account_unknown(folder, reserved)
            raise RecoverableModelError(str(error), folder) from error
        if self.transport_recovery and (not raw.get("choices") or not raw["choices"][0].get("finish_reason")):
            raise RecoverableModelError("Provider returned no complete choice; no actions executed", folder)
        return folder, response, raw
