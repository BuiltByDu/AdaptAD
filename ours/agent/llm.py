"""Chat-completion calls to any OpenAI-compatible endpoint: streaming, retries, token accounting."""

from __future__ import annotations

import time
from typing import Any

from openai import (APIConnectionError, APIError, APITimeoutError, BadRequestError, InternalServerError, OpenAI,
                    RateLimitError)

_TRANSIENT = (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)
# timeouts / disconnects in the middle of a stream are raised by httpx without the openai wrapper
_TRANSIENT_NAMES = {"ReadTimeout", "WriteTimeout", "ConnectTimeout", "PoolTimeout", "TimeoutException",
                    "ReadError", "RemoteProtocolError", "ConnectError", "IncompleteRead"}


def _usage(u) -> dict[str, int]:
    if u is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    det = getattr(u, "completion_tokens_details", None)
    return {"prompt_tokens": int(u.prompt_tokens or 0), "completion_tokens": int(u.completion_tokens or 0),
            "reasoning_tokens": int(getattr(det, "reasoning_tokens", 0) or 0)}


def _stream_once(client: OpenAI, **kwargs) -> tuple[dict[str, Any], dict[str, int]]:
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    usage = None
    for chunk in client.chat.completions.create(stream=True, stream_options={"include_usage": True}, **kwargs):
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        if not chunk.choices or chunk.choices[0].delta is None:
            continue
        d = chunk.choices[0].delta
        rc = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
        if rc:
            reasoning.append(rc)
        if d.content:
            content.append(d.content)
        for tc in d.tool_calls or []:
            slot = calls.setdefault(tc.index if tc.index is not None else len(calls), {"id": None, "name": "", "args": []})
            if tc.id:
                slot["id"] = tc.id
            if tc.function is not None:
                if tc.function.name:
                    slot["name"] += tc.function.name
                if tc.function.arguments:
                    slot["args"].append(tc.function.arguments)
    # an assistant message needs content or tool_calls (some backends reject a message with neither)
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content) or ("" if not calls else None)}
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = [{"id": c["id"] or f"call_{i}", "type": "function",
                              "function": {"name": c["name"], "arguments": "".join(c["args"])}}
                             for i, c in sorted(calls.items())]
    return msg, _usage(usage)


def _plain_once(client: OpenAI, **kwargs) -> tuple[dict[str, Any], dict[str, int]]:
    resp = client.chat.completions.create(**kwargs)
    msg = resp.choices[0].message.model_dump(exclude_none=True)
    for k in ("function_call", "refusal", "audio"):
        msg.pop(k, None)
    if not msg.get("tool_calls") and msg.get("content") is None:
        msg["content"] = ""
    return msg, _usage(resp.usage)


def chat(client: OpenAI, *, stream: bool = True, retries: int = 10, **kwargs) -> tuple[dict[str, Any], dict[str, int]]:
    """One chat completion -> (assistant message dict, token usage).

    Transient errors (5xx, timeouts, rate limits) are retried with a back-off of min(15 n, 120) s. Backends that
    reject `tool_choice="required"` or streaming fall back to a named tool / automatic choice / a plain call.
    """
    n503 = 0
    for attempt in range(1, retries + 1):
        try:
            return _stream_once(client, **kwargs) if stream else _plain_once(client, **kwargs)
        except _TRANSIENT as exc:
            if attempt == retries:
                raise
            if kwargs.get("tool_choice") == "required" and isinstance(exc, InternalServerError):
                n503 += 1
                tools = kwargs.get("tools") or []
                if len(tools) == 1:  # same meaning: force the only tool by name
                    kwargs["tool_choice"] = {"type": "function", "function": {"name": tools[0]["function"]["name"]}}
                    continue
                if n503 >= 2:
                    kwargs.pop("tool_choice")
                    continue
            time.sleep(min(15 * attempt, 120))
        except (BadRequestError, APIError) as exc:
            if kwargs.get("tool_choice") == "required" and "tool_choice" in str(exc):
                kwargs.pop("tool_choice")
            elif stream:
                stream = False
            else:
                raise
        except Exception as exc:
            if type(exc).__name__ not in _TRANSIENT_NAMES or attempt == retries:
                raise
            time.sleep(min(15 * attempt, 120))
    raise RuntimeError("unreachable")


class Usage:
    """Token usage and wall time of the API calls of one file."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def add(self, phase: str, usage: dict[str, int], seconds: float, msg: dict[str, Any]) -> None:
        self.calls.append({"phase": phase, "seconds": round(seconds, 3), **usage,
                           "tool_calls": [tc["function"]["name"] for tc in msg.get("tool_calls") or []]})

    def summary(self) -> dict[str, Any]:
        return {"api_calls": len(self.calls),
                **{k: sum(c[k] for c in self.calls) for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens")},
                "api_seconds": round(sum(c["seconds"] for c in self.calls), 1)}
