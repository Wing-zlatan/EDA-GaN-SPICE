from collections.abc import Mapping
from typing import Any


def provider_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    model = config.get("model", "deepseek-flash")
    provider = config.get("provider") or "deepseek"
    if provider != "deepseek":
        raise ValueError(f"Unsupported model provider: {provider}")
    if not isinstance(model, str) or not model.startswith("deepseek"):
        raise ValueError("Configure a DeepSeek model; the default is deepseek-flash")
    return {
        "name": provider, "key_env": "DEEPSEEK_API_KEY",
        "base_url": config.get("base_url") or "https://api.deepseek.com",
        "context_tokens": 1_048_576, "max_output_tokens": 393_216,
        "thinking": {"reasoning_effort": "high", "extra_body": {"thinking": {"type": "enabled"}}},
        "summary": {"extra_body": {"thinking": {"type": "disabled"}}},
    }
