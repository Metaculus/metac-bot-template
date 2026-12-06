from __future__ import annotations

import copy
import os
from collections.abc import Awaitable
from contextvars import ContextVar
from functools import partial
from typing import Any, Protocol

import openai
from litellm import acompletion

from metaculus_bot.constants import OAI_ANTH_OPENROUTER_KEY_ENV, OPENROUTER_API_KEY_ENV, PERSONAL_ANTHROPIC_KEY_ENV
from metaculus_bot.credit_telemetry import DIRECT_KEY_ALIAS, DONATED_KEY_ALIAS, PERSONAL_KEY_ALIAS, llm_call_metadata
from metaculus_bot.fallback_openrouter import (
    record_donated_key_fallback,
    should_retry_with_general_key,
    should_route_via_donated_key,
)
from metaculus_bot.llm_configs import MANTIC_DIRECT_OPUS_MODEL
from metaculus_bot.llm_retry import invoke_with_transient_retry
from metaculus_bot.research.agentic.types import LoopConfig


class LlmCall(Protocol):
    """One completion with the message list and offered tools."""

    def __call__(
        self, messages: list[dict[str, Any]], tools_json: list[dict[str, Any]] | None, /
    ) -> Awaitable[Any]: ...


class DefaultLlmCall:
    def __init__(self, retry_call: LlmCall, single_attempt: LlmCall) -> None:
        self.retry_call = retry_call
        self.single_attempt = single_attempt

    def __call__(self, messages: list[dict[str, Any]], tools_json: list[dict[str, Any]] | None, /) -> Awaitable[Any]:
        return self.retry_call(messages, tools_json)


# The CREDIT_ROLE_SPEND line for the v2 driver's tool-loop completions.
GAP_FILL_V2_DRIVER_ROLE = "gap_fill_v2_driver"
call_role: ContextVar[str] = ContextVar("agentic_call_role", default=GAP_FILL_V2_DRIVER_ROLE)
_CACHE_BREAKPOINT = {"type": "ephemeral"}


def _request_messages(messages: list[dict[str, Any]], *, cache: bool) -> list[dict[str, Any]]:
    if not cache:
        return list(messages)
    result = copy.deepcopy(messages)
    if cache:
        for index in {0, len(result) - 1}:
            content = result[index].get("content")
            blocks: list[dict[str, Any]] = (
                [{"type": "text", "text": content or ""}] if isinstance(content, str) or content is None else content
            )
            blocks[-1]["cache_control"] = _CACHE_BREAKPOINT.copy()
            result[index]["content"] = blocks
    return result


async def _call_transport(
    messages: list[dict[str, Any]],
    tools_json: list[dict[str, Any]] | None,
    *,
    model: str,
    config: LoopConfig,
    api_key: str | None,
    key_alias: str,
    direct: bool = False,
) -> Any:
    kwargs: dict[str, Any] = {
        "model": MANTIC_DIRECT_OPUS_MODEL if direct else model,
        "messages": _request_messages(messages, cache="anthropic/" in model or "claude" in model),
        # CREDIT_ROLE_SPEND tag, stamped per call because the alias names the key this attempt bills.
        "metadata": llm_call_metadata(call_role.get(), key_alias, question_ref=config.question_ref),
        "parallel_tool_calls": True,
        "reasoning_effort": config.reasoning_effort,
        # Without this whitelist litellm drops reasoning_effort; see docs/agentic_gap_fill.md.
        "allowed_openai_params": ["reasoning_effort"],
        "temperature": None,
        # Private litellm kwarg skipping a proxy-only eager import; see docs/agentic_gap_fill.md.
        "_skip_mcp_handler": True,
    }
    if not direct:
        vendor = model.removeprefix("openrouter/").split("/", 1)[0]
        # OpenRouter's upstream slug equals the model's vendor prefix for the vendors the loop runs.
        kwargs["extra_body"] = {"provider": {"only": [vendor], "allow_fallbacks": False}}
    if tools_json is not None:
        kwargs["tools"] = tools_json
    if api_key:
        kwargs["api_key"] = api_key
    return await acompletion(**kwargs)


def _direct_anthropic_key(config: LoopConfig) -> str | None:
    direct_key = os.getenv(PERSONAL_ANTHROPIC_KEY_ENV)
    if config.route == "anthropic" and not direct_key:
        raise ValueError(f"route='anthropic' needs {PERSONAL_ANTHROPIC_KEY_ENV}")
    return direct_key


def build_default_llm_call(config: LoopConfig) -> LlmCall:
    model = config.model if config.model.startswith("openrouter/") else f"openrouter/{config.model}"
    direct_key = _direct_anthropic_key(config)
    direct_active = config.route == "anthropic"
    donated_key = os.getenv(OAI_ANTH_OPENROUTER_KEY_ENV)
    personal_key = os.getenv(OPENROUTER_API_KEY_ENV)
    use_fallback = should_route_via_donated_key(model) and donated_key and personal_key and donated_key != personal_key

    _call_once = partial(_call_transport, model=model, config=config)

    async def _call_routed(
        messages: list[dict[str, Any]],
        tools_json: list[dict[str, Any]] | None,
    ) -> Any:
        nonlocal direct_active
        if direct_active:
            try:
                return await _call_once(
                    messages,
                    tools_json,
                    api_key=direct_key,
                    key_alias=DIRECT_KEY_ALIAS,
                    direct=True,
                )
            except openai.APIError as exc:
                if not should_retry_with_general_key(exc) or any(m.get("role") == "assistant" for m in messages):
                    raise
                direct_active = False
        if config.route == "anthropic":
            return await _call_once(
                messages,
                tools_json,
                api_key=personal_key,
                key_alias=PERSONAL_KEY_ALIAS,
            )
        if use_fallback:
            assert donated_key is not None
            assert personal_key is not None
            try:
                return await _call_once(messages, tools_json, api_key=donated_key, key_alias=DONATED_KEY_ALIAS)
            except Exception as exc:  # HARNESS-SCAN-EXEMPT-broad-except  # classifier re-raises non-key-scoped errors
                if not should_retry_with_general_key(exc):
                    raise
                # Without this the bot's highest-volume donated-key path failed to the paid key silently.
                await record_donated_key_fallback(model, exc)
                return await _call_once(messages, tools_json, api_key=personal_key, key_alias=PERSONAL_KEY_ALIAS)

        use_donated = bool(should_route_via_donated_key(model) and donated_key)
        api_key = donated_key if use_donated else personal_key
        # Fallback decision shared with fallback_openrouter; only the transport differs.
        key_alias = DONATED_KEY_ALIAS if use_donated else PERSONAL_KEY_ALIAS
        return await _call_once(messages, tools_json, api_key=api_key, key_alias=key_alias)

    async def _call(
        messages: list[dict[str, Any]],
        tools_json: list[dict[str, Any]] | None,
    ) -> Any:
        # Per-attempt wall is the loop's own deadline: run_agentic_loop's wait_for bounds the retries anyway.
        return await invoke_with_transient_retry(
            lambda: _call_routed(messages, tools_json),
            wall_timeout=config.wall_deadline_s,
            label=GAP_FILL_V2_DRIVER_ROLE,
        )

    return DefaultLlmCall(_call, _call_routed)
