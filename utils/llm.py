"""OpenAI-compatible model endpoints: presets, client creation and the reasoning switch."""

from __future__ import annotations

import os

from .env import load_env

# preset -> base_url and the environment variable holding the key (None = no key).
# Any other model works with an explicit base_url / api_key.
PRESETS = {
    "deepseek-flash": dict(base_url="https://api.deepseek.com", key_env="DEEPSEEK_API_KEY"),  # DeepSeek-V4.1-Flash
    "gpt-4o": dict(base_url="https://api.openai.com/v1", key_env="OPENAI_API_KEY"),
    "qwen3.8-27b": dict(base_url="http://127.0.0.1:8000/v1", key_env=None),  # local vLLM server
}


def make_client(model: str, base_url: str | None = None, api_key: str | None = None, timeout: float = 3600,
                max_retries: int = 0):
    """OpenAI client for a preset or for any model at `base_url`; keys are read from the environment / .env."""
    from openai import OpenAI

    load_env()
    preset = PRESETS.get(model, {})
    base_url = base_url or preset.get("base_url")
    if api_key is None:
        api_key = os.environ.get(preset["key_env"]) if preset.get("key_env") else "EMPTY"
        if not api_key:
            raise SystemExit(f"set {preset['key_env']} in .env or pass --api-key")
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)


def extra_body(model: str, thinking: bool = True) -> dict:
    """Provider-specific request fields that switch the reasoning mode."""
    if "deepseek" in model:
        return {"thinking": {"type": "enabled" if thinking else "disabled"}}
    if "qwen" in model and PRESETS.get(model, {}).get("key_env", "") is None:
        return {"chat_template_kwargs": {"enable_thinking": thinking}}
    return {}
