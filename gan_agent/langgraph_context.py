"""Project host review events while retaining the provider's conversation history."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from deepagents.middleware.summarization import SummarizationMiddleware
from langchain_core.messages import BaseMessage, HumanMessage, convert_to_openai_messages
from langchain_core.utils.function_calling import convert_to_openai_tool

from .compat.assistant_payload_replay import complete_tool_groups, restore_assistant_payloads, restore_reasoning_content


SUMMARY_TRIGGER_TOKENS = 300_000
SUMMARY_KEEP_TOKENS = 96_000
SUMMARY_OUTPUT_TOKENS = 16_384
SUMMARY_PROMPT = """整理已经完成的交互，为同一建模任务继续工作保留充分证据。不调用工具，不逐轮抄写历史，也不追求固定的短字数。
保留任务目标、已进入的评价范围、真实卡和阶段 ID、采用与拒绝的决定、关键收益和损伤、实际执行结果及证据文件引用。
区分工具已经证实的事实、暂定机制解释及其反例、仍待验证的计划。局部改善不等于全题达标，未测不等于无作用。
已关闭的宿主事件记录带有原始完整事件引用；遗漏细节可以通过文件和候选查询工具重新读取。
当前活动审查的完整入口包由宿主保留，之后发生的变化以对应工具回执为准；不要把历史快照重新标成当前状态。
合并已有摘要，不重复永久指导，不发明卡、动作、结果或授权。保留可能帮助后续修复的历史起点和失败原因。
{messages}
"""


def provider_messages(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    result = convert_to_openai_messages(messages)
    restore_assistant_payloads(result, messages, restore_reasoning_content)
    return complete_tool_groups(result)


def token_counter(ledger):
    def count(messages, *, tools=None):
        payload = {"messages": provider_messages(messages)}
        if tools:
            payload["tools"] = [convert_to_openai_tool(tool) for tool in tools]
        return ledger.context_tokens(payload)

    return count


@dataclass
class _HostReview:
    message: HumanMessage
    archive_path: Path
    archive_ref: str
    closed_message: HumanMessage | None = None
    closed_record: dict[str, Any] | None = None


class HostEventContext:
    """Keep one active packet and a read-only projection of closed host events.

    The runtime registers the actual HumanMessage at a review boundary and closes
    it only after a successful gan_decide receipt. Full packets stay on disk and
    in the graph's raw message history.
    """

    def __init__(self, archive_root: str | Path, *, virtual_prefix: str = "/review_events"):
        self.archive_root = Path(archive_root)
        self.archive_root.mkdir(parents=True, exist_ok=True)
        self.virtual_prefix = "/" + virtual_prefix.strip("/")
        self._reviews: dict[str, _HostReview] = {}
        self.active_id: str | None = None
        self._restore_archives()

    def _restore_archives(self) -> None:
        active_ids = []
        for path in sorted(self.archive_root.glob("*.json")):
            saved = json.loads(path.read_text(encoding="utf-8"))
            message = HumanMessage.model_validate(saved["message"])
            if not message.id or message.id != path.stem or message.id in self._reviews:
                raise ValueError(f"Invalid or duplicate review archive ID: {path}")
            archive_ref = f"{self.virtual_prefix}/{path.name}"
            if saved["archive_ref"] != archive_ref:
                raise ValueError(f"Review archive reference does not match the configured backend: {path}")
            record = saved.get("closed_record")
            if record is not None and (
                not isinstance(record, dict) or record.get("review_message_id") != message.id
                or record.get("record_kind") != "closed_review"
            ):
                raise ValueError(f"Invalid closed review record: {path}")
            review = _HostReview(message=message, archive_path=path, archive_ref=archive_ref, closed_record=record)
            if record is None:
                active_ids.append(message.id)
            else:
                review.closed_message = message.model_copy(update={"content": self._closed_content(record)})
            self._reviews[message.id] = review
        if len(active_ids) > 1:
            raise ValueError(f"More than one active review archive exists: {active_ids}")
        self.active_id = active_ids[0] if active_ids else None

    @property
    def active_message(self) -> HumanMessage | None:
        return self._reviews[self.active_id].message if self.active_id is not None else None

    def open_review(self, message: HumanMessage) -> str:
        """Archive the original packet before exposing it to the model."""
        if not isinstance(message, HumanMessage) or not message.id:
            raise ValueError("A host review requires a HumanMessage with a stable message ID")
        identifier = message.id
        if identifier in {".", ".."} or any(char in identifier for char in ("/", "\\", "\x00")):
            raise ValueError("A review message ID must be a single filename component")
        if identifier in self._reviews:
            review = self._reviews[identifier]
            if self.active_id == identifier and review.message == message:
                return review.archive_ref
            raise ValueError(f"Review ID already registered: {identifier}")
        if self.active_id is not None:
            raise ValueError(f"Review {self.active_id} has not committed a decision")

        archive_path = self.archive_root / f"{identifier}.json"
        if archive_path.exists():
            raise FileExistsError(f"Retain the existing review archive: {archive_path}")
        review = _HostReview(
            message=message.model_copy(deep=True),
            archive_path=archive_path,
            archive_ref=f"{self.virtual_prefix}/{identifier}.json",
        )
        self._write_archive(review)
        self._reviews[identifier] = review
        self.active_id = identifier
        return review.archive_ref

    def close_review(self, message_id: str, digest: Mapping[str, Any]) -> None:
        """Record the runtime's factual decision digest, without another LLM call."""
        if self.active_id != message_id:
            raise ValueError(f"Cannot close an inactive review: {message_id}")
        review = self._reviews[message_id]
        record = {
            "review_message_id": message_id,
            "record_kind": "closed_review",
            "original_event": review.archive_ref,
            "decision_and_evidence": dict(digest),
        }
        closed_message = review.message.model_copy(update={"content": self._closed_content(record)})
        self._write_archive(review, closed_record=record)
        review.closed_record = record
        review.closed_message = closed_message
        self.active_id = None

    @staticmethod
    def _closed_content(record: Mapping[str, Any]) -> str:
        return "已结束审查的历史记录（包含随后提交的决定，不是当前状态）：\n" + json.dumps(record, ensure_ascii=False)

    @staticmethod
    def _write_archive(review: _HostReview, *, closed_record: dict[str, Any] | None = None) -> None:
        value = {
            "message": review.message.model_dump(mode="json"),
            "archive_ref": review.archive_ref,
            "closed_record": closed_record,
        }
        review.archive_path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    def project_closed(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        """Replace only registered host messages, preserving IDs and positions.

        Deep Agents stores summary cutoffs as message indexes. One-for-one
        replacement keeps those indexes aligned with the raw checkpoint history.
        """
        result = []
        for message in messages:
            review = self._reviews.get(message.id) if isinstance(message, HumanMessage) else None
            result.append(review.closed_message if review and review.closed_message is not None else message)
        return result

    def protect_active(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        """Restore a summarized active packet before its retained tool loop."""
        result = list(messages)
        active = self.active_message
        if active is None:
            return result
        occurrences = sum(message.id == active.id for message in result)
        if occurrences > 1:
            raise ValueError(f"Active review packet is duplicated: {active.id}")
        if occurrences:
            return result
        summary_indexes = [
            index for index, message in enumerate(result)
            if isinstance(message, HumanMessage)
            and message.additional_kwargs.get("lc_source") == "summarization"
        ]
        if not summary_indexes:
            raise ValueError("Append the active review packet at the real review boundary before invoking the agent")
        result.insert(summary_indexes[-1] + 1, active)
        return result


class SessionSummary(SummarizationMiddleware):
    """Use Deep Agents summarization with a domain-specific host-event read view."""

    @property
    def name(self):
        return "SummarizationMiddleware"

    def __init__(
        self,
        *,
        context: HostEventContext,
        audit: Callable[[str, dict[str, Any]], None] | None = None,
        **kwargs,
    ):
        kwargs.setdefault("trigger", ("tokens", SUMMARY_TRIGGER_TOKENS))
        kwargs.setdefault("keep", ("tokens", SUMMARY_KEEP_TOKENS))
        kwargs.setdefault("summary_prompt", SUMMARY_PROMPT)
        kwargs.setdefault("trim_tokens_to_summarize", None)
        if kwargs.get("truncate_args_settings") is not None:
            raise ValueError("Host-event projection must not truncate assistant tool arguments")
        super().__init__(**kwargs)
        self.context = context
        self.audit = audit

    def _count_tokens(self, messages, system_message=None, tools=None):
        outgoing = self.context.project_closed(messages)
        # Deep Agents 0.7.32 passes system/tools for complete request checks;
        # retention and summary-prefix counts use the bare token counter. Do not
        # inject an active packet into a historical subset or require one there.
        if (system_message is not None or tools is not None) and any(
            isinstance(message, HumanMessage) and message.additional_kwargs.get("lc_source") == "summarization"
            for message in outgoing
        ):
            outgoing = self.context.protect_active(outgoing)
        return super()._count_tokens(outgoing, system_message, tools)

    async def awrap_model_call(self, request, handler):
        # Project before the existing summarizer reads/counts history. Unlike the
        # previous WorkingContext, no temporary user turn is appended after tools.
        projected = self.context.project_closed(request.messages)

        async def send(prepared):
            outgoing = self.context.protect_active(prepared.messages)
            if self.audit is not None:
                self.audit("context_projection", {
                    "history_messages": len(request.messages),
                    "outgoing_messages": len(outgoing),
                    "active_review_id": self.context.active_id,
                    "active_review_packets": sum(
                        message.id == self.context.active_id for message in outgoing
                    ) if self.context.active_id is not None else 0,
                    "estimated_input_tokens": self._count_tokens(
                        outgoing, prepared.system_message, prepared.tools
                    ),
                })
            return await handler(prepared.override(messages=outgoing))

        return await super().awrap_model_call(request.override(messages=projected), send)
