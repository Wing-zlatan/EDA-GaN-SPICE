"""Preserve DeepSeek reasoning and unchanged raw tool arguments across turns.

This module provides a patched version of ChatDeepSeek that properly handles
reasoning_content when sending messages back to the API. The original implementation
stores reasoning_content in additional_kwargs but doesn't include it when making
subsequent API calls, which causes errors with APIs that require reasoning_content
on all assistant messages when thinking mode is enabled.
"""

from typing import Any

import openai
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult
from langchain_deepseek import ChatDeepSeek

from .assistant_payload_replay import (
    DEEPSEEK_TOOL_CALLS_KEY,
    complete_tool_groups,
    restore_assistant_payloads,
    restore_reasoning_content,
)


class PatchedChatDeepSeek(ChatDeepSeek):
    """ChatDeepSeek with reasoning and tool argument fidelity.

    When using thinking/reasoning enabled models, the API expects reasoning_content
    to be present on ALL assistant messages in multi-turn conversations. This patched
    version ensures reasoning_content from additional_kwargs is included in the
    request payload. Raw argument text is kept in checkpoint-safe metadata and
    replayed only while the call's identity and parsed arguments still match.
    """

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @property
    def lc_secrets(self) -> dict[str, str]:
        return {"api_key": "DEEPSEEK_API_KEY", "openai_api_key": "DEEPSEEK_API_KEY"}

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        # Let the provider adapter perform its normal parsing/validation first.
        result = super()._create_chat_result(response, generation_info)
        raw = response if isinstance(response, dict) else response.model_dump(
            include={"choices": {"__all__": {"message": {"tool_calls"}}}},
            warnings=False,
        )
        choices = raw.get("choices") or []
        if len(choices) != len(result.generations):
            return result
        for choice, generation in zip(choices, result.generations):
            if not isinstance(generation.message, AIMessage):
                continue
            originals = []
            for call in choice["message"].get("tool_calls") or []:
                function = call.get("function")
                if not isinstance(function, dict):
                    continue
                originals.append({
                    "id": call.get("id"), "type": call.get("type"),
                    "name": function.get("name"), "arguments": function.get("arguments"),
                })
            if originals:
                generation.message.additional_kwargs[DEEPSEEK_TOOL_CALLS_KEY] = originals
        return result

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        """Get request payload with reasoning and unchanged raw arguments preserved.

        Overrides the parent method to inject reasoning_content from
        additional_kwargs into assistant messages in the payload.
        """
        # Get the original messages before conversion
        original_messages = self._convert_input(input_).to_messages()

        # Call parent to get the base payload
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)

        restore_assistant_payloads(
            payload.get("messages", []),
            original_messages,
            restore_reasoning_content,
        )
        if "messages" in payload:
            payload["messages"] = complete_tool_groups(payload["messages"])

        return payload

