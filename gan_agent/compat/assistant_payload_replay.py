"""Helpers for replaying provider-specific assistant message fields.

Several provider adapters need to preserve fields that LangChain stores on the
original ``AIMessage`` but drops when serializing request payloads. This module
keeps the assistant-message matching logic shared while letting each provider
decide which fields to restore.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

AssistantPayloadRestorer = Callable[[dict[str, Any], AIMessage], None]
DEEPSEEK_TOOL_CALLS_KEY = "_deepseek_original_tool_calls"


def complete_tool_groups(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project valid tool exchanges without editing or replaying graph history.

    Parallel results may arrive in any order. Only the immediately preceding
    assistant owns them; a later review can retain a duplicate or orphan result.
    Never invent a missing reply or join across another conversation turn.
    """
    result = []
    index = 0
    while index < len(messages):
        message = messages[index]
        index += 1
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not calls:
            if message.get("role") != "tool":
                result.append(message)
            continue
        ids = [call.get("id") for call in calls if isinstance(call, dict)]
        valid_ids = {value for value in ids if isinstance(value, str) and value}
        replies = []
        seen = set()
        while index < len(messages) and messages[index].get("role") == "tool":
            reply = messages[index]
            index += 1
            call_id = reply.get("tool_call_id")
            if isinstance(call_id, str) and call_id in valid_ids and call_id not in seen:
                replies.append(reply)
                seen.add(call_id)
        if len(valid_ids) == len(calls) and seen == valid_ids:
            result.extend((message, *replies))
    return result


def restore_assistant_payloads(
    payload_messages: Sequence[dict[str, Any]],
    original_messages: Sequence[BaseMessage],
    restore: AssistantPayloadRestorer,
) -> None:
    """Restore provider-specific fields onto serialized assistant payloads."""
    if len(payload_messages) == len(original_messages):
        for payload_msg, orig_msg in zip(payload_messages, original_messages):
            if payload_msg.get("role") == "assistant" and isinstance(orig_msg, AIMessage):
                restore(payload_msg, orig_msg)
        return

    ai_messages = [m for m in original_messages if isinstance(m, AIMessage)]
    assistant_payloads = [m for m in payload_messages if m.get("role") == "assistant"]
    used_ai_indexes: set[int] = set()

    for ordinal, payload_msg in enumerate(assistant_payloads):
        ai_msg = _match_ai_message(payload_msg, ai_messages, used_ai_indexes, ordinal)
        if ai_msg is not None:
            restore(payload_msg, ai_msg)


def restore_additional_kwargs_field(payload_msg: dict[str, Any], orig_msg: AIMessage, field_name: str) -> None:
    """Copy a provider-specific ``additional_kwargs`` field onto a payload message."""
    value = orig_msg.additional_kwargs.get(field_name)
    if value is not None:
        payload_msg[field_name] = value


def restore_reasoning_content(payload_msg: dict[str, Any], orig_msg: AIMessage) -> None:
    """Restore reasoning and unchanged DeepSeek tool argument strings."""
    restore_additional_kwargs_field(payload_msg, orig_msg, "reasoning_content")
    _restore_tool_call_arguments(payload_msg, orig_msg)


def _restore_tool_call_arguments(payload_msg: dict[str, Any], orig_msg: AIMessage) -> None:
    originals = orig_msg.additional_kwargs.get(DEEPSEEK_TOOL_CALLS_KEY)
    payload_calls = payload_msg.get("tool_calls")
    if not isinstance(originals, list) or not isinstance(payload_calls, list):
        return

    for call in payload_calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            continue
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id:
            continue
        sources = [item for item in originals
                   if isinstance(item, dict) and item.get("id") == call_id]
        current = [item for item in orig_msg.tool_calls if item.get("id") == call_id]
        # Do not guess at ambiguous IDs, or turn an invalid call into a valid one.
        if (len(sources) != 1 or len(current) != 1
                or sum(isinstance(item, dict) and item.get("id") == call_id
                       for item in payload_calls) != 1):
            continue
        source = sources[0]
        function = call.get("function")
        if (not isinstance(function, dict) or source.get("type") != "function"
                or current[0].get("type") != "tool_call"
                or not isinstance(source.get("name"), str)
                or source["name"] != function.get("name")
                or source["name"] != current[0].get("name")):
            continue
        raw_arguments = source.get("arguments")
        arguments = function.get("arguments")
        if not isinstance(raw_arguments, str) or not isinstance(arguments, str):
            continue
        try:
            original_args = json.loads(raw_arguments, object_pairs_hook=_unique_json_object)
            payload_args = json.loads(arguments, object_pairs_hook=_unique_json_object)
        except ValueError:
            # Invalid/ambiguous JSON keeps the adapter's existing serialization.
            continue
        if (_same_json_value(original_args, current[0].get("args"))
                and _same_json_value(original_args, payload_args)):
            function["arguments"] = raw_arguments


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _same_json_value(left: Any, right: Any) -> bool:
    # Python considers True == 1; an edited tool argument must not inherit that
    # equality. Apply the same type check inside nested objects and arrays.
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_json_value(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _same_json_value(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return (math.isfinite(left) and left == right
                and math.copysign(1, left) == math.copysign(1, right))
    return left == right


def _match_ai_message(
    payload_msg: dict[str, Any],
    ai_messages: Sequence[AIMessage],
    used_ai_indexes: set[int],
    fallback_ordinal: int,
) -> AIMessage | None:
    payload_key = _assistant_signature(payload_msg)
    if payload_key is not None:
        matches = [index for index, ai_msg in enumerate(ai_messages) if index not in used_ai_indexes and _ai_signature(ai_msg) == payload_key]
        if len(matches) == 1:
            used_ai_indexes.add(matches[0])
            return ai_messages[matches[0]]

    fallback_index = _next_unused_index_at_or_after(len(ai_messages), used_ai_indexes, fallback_ordinal)
    if fallback_index is not None:
        used_ai_indexes.add(fallback_index)
        return ai_messages[fallback_index]

    return None


def _next_unused_index_at_or_after(count: int, used_ai_indexes: set[int], start: int) -> int | None:
    """Return the next unused AI index at or after ``start``.

    Scanning forward from the payload's ordinal preserves the positional bias of
    the previous behaviour while still recovering when serialization drops or
    reorders messages so the exact ordinal index is already taken. It does not
    wrap to earlier indexes because those messages may be represented by payload
    entries that were already dropped.
    """
    if count == 0 or start >= count:
        return None
    for index in range(start, count):
        if index not in used_ai_indexes:
            return index
    return None


def _assistant_signature(payload_msg: dict[str, Any]) -> tuple[str, str] | None:
    return _signature(
        payload_msg.get("content"),
        _tool_call_ids(payload_msg.get("tool_calls") or []),
    )


def _ai_signature(message: AIMessage) -> tuple[str, str] | None:
    tool_calls = message.tool_calls or message.additional_kwargs.get("tool_calls") or []
    return _signature(message.content, _tool_call_ids(tool_calls))


def _signature(content: Any, tool_call_ids: tuple[str, ...]) -> tuple[str, str] | None:
    if content in (None, "") and not tool_call_ids:
        return None
    return (_stable_repr(content), "|".join(tool_call_ids))


def _stable_repr(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except TypeError:
        return repr(value)


def _tool_call_ids(tool_calls: Sequence[Any]) -> tuple[str, ...]:
    ids: list[str] = []
    for tool_call in tool_calls:
        if isinstance(tool_call, dict):
            call_id = tool_call.get("id")
            if isinstance(call_id, str) and call_id:
                ids.append(call_id)
    return tuple(ids)

