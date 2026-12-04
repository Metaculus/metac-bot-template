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
from metaculus_bot.credit_telemetry import DONATED_KEY_ALIAS, PERSONAL_KEY_ALIAS, llm_call_metadata
from metaculus_bot.fallback_openrouter import (
    record_donated_key_fallback,
    should_retry_with_general_key,
    should_route_via_donated_key,
)
from metaculus_bot.llm_retry import invoke_with_transient_retry
from metaculus_bot.research.agentic.types import LoopConfig


class LlmCall(Protocol):
    """One driver completion: the message list, the tool list to offer, and ``tool_choice``.

    ``tool_choice`` is forwarded as the API parameter of that name; ``None`` leaves the
    provider default. The ghost phase offers the research turns' tool list with
    ``tool_choice="none"`` so its request still matches the cached prompt prefix
    (docs/agentic_gap_fill.md "The ghost forecast").
    """

    def __call__(
        self,
        messages: list[dict[str, Any]],
        tools_json: list[dict[str, Any]] | None,
        /,
        *,
        tool_choice: str | None = None,
    ) -> Awaitable[Any]: ...


# The CREDIT_ROLE_SPEND line for the v2 driver's tool-loop completions.
GAP_FILL_V2_DRIVER_ROLE = "gap_fill_v2_driver"
call_role: ContextVar[str] = ContextVar("agentic_call_role", default=GAP_FILL_V2_DRIVER_ROLE)
_CACHE_BREAKPOINT = {"type": "ephemeral"}


def _request_messages(
    messages: list[dict[str, Any]], *, cache: bool, strip_thinking_before: int
) -> list[dict[str, Any]]:
    if not cache and not strip_thinking_before:
        return list(messages)
    result = copy.deepcopy(messages)
    if strip_thinking_before:
        for message in result[:strip_thinking_before]:
            message.pop("reasoning_details", None)
            message.pop("thinking_blocks", None)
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
    tool_choice: str | None,
    api_key: str | None,
    key_alias: str,
    direct: bool = False,
    strip_thinking_before: int = 0,
) -> Any:
    kwargs: dict[str, Any] = {
        "model": model.removeprefix("openrouter/") if direct else model,
        "messages": _request_messages(
            messages, cache="anthropic/" in model or "claude" in model, strip_thinking_before=strip_thinking_before
        ),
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
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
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
    strip_thinking_before = 0
    donated_key = os.getenv(OAI_ANTH_OPENROUTER_KEY_ENV)
    personal_key = os.getenv(OPENROUTER_API_KEY_ENV)
    use_fallback = should_route_via_donated_key(model) and donated_key and personal_key and donated_key != personal_key

    _call_once = partial(_call_transport, model=model, config=config)

    async def _call_routed(
        messages: list[dict[str, Any]],
        tools_json: list[dict[str, Any]] | None,
        *,
        tool_choice: str | None,
    ) -> Any:
        nonlocal direct_active, strip_thinking_before
        if direct_active:
            try:
                return await _call_once(
                    messages,
                    tools_json,
                    tool_choice=tool_choice,
                    api_key=direct_key,
                    key_alias=PERSONAL_KEY_ALIAS,
                    direct=True,
                )
            except openai.APIError as exc:
                if not should_retry_with_general_key(exc):
                    raise
                direct_active = False
                strip_thinking_before = len(messages)
        if config.route == "anthropic":
            return await _call_once(
                messages,
                tools_json,
                tool_choice=tool_choice,
                api_key=personal_key,
                key_alias=PERSONAL_KEY_ALIAS,
                strip_thinking_before=strip_thinking_before,
            )
        if use_fallback:
            assert donated_key is not None
            assert personal_key is not None
            try:
                return await _call_once(
                    messages, tools_json, tool_choice=tool_choice, api_key=donated_key, key_alias=DONATED_KEY_ALIAS
                )
            except Exception as exc:  # HARNESS-SCAN-EXEMPT-broad-except  # classifier re-raises non-key-scoped errors
                if not should_retry_with_general_key(exc):
                    raise
                # Without this the bot's highest-volume donated-key path failed to the paid key silently.
                await record_donated_key_fallback(model, exc)
                return await _call_once(
                    messages, tools_json, tool_choice=tool_choice, api_key=personal_key, key_alias=PERSONAL_KEY_ALIAS
                )

        use_donated = bool(should_route_via_donated_key(model) and donated_key)
        api_key = donated_key if use_donated else personal_key
        # Fallback decision shared with fallback_openrouter; only the transport differs.
        key_alias = DONATED_KEY_ALIAS if use_donated else PERSONAL_KEY_ALIAS
        return await _call_once(messages, tools_json, tool_choice=tool_choice, api_key=api_key, key_alias=key_alias)

    async def _call(
        messages: list[dict[str, Any]],
        tools_json: list[dict[str, Any]] | None,
        *,
        tool_choice: str | None = None,
    ) -> Any:
        # Per-attempt wall is the loop's own deadline: run_agentic_loop's wait_for bounds the retries anyway.
        return await invoke_with_transient_retry(
            lambda: _call_routed(messages, tools_json, tool_choice=tool_choice),
            wall_timeout=config.wall_deadline_s,
            label=GAP_FILL_V2_DRIVER_ROLE,
        )

    return _call
