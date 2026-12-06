"""Key-routing tests for the agentic loop's default LLM transport.

``build_default_llm_call`` composes the donated-vs-personal OpenRouter key
routing (prefix normalization, donated-key-first, classifier-gated fallback).
Every other agentic test injects ``llm_call=`` or patches the builder, so this
file is the only coverage of the billing-relevant glue itself. The routing
predicates (``should_route_via_donated_key`` / ``should_retry_with_general_key``)
are stubbed here — their own classification behavior is covered in
tests/test_fallback_openrouter.py.
"""

from __future__ import annotations

import json
from typing import Any, Literal
from unittest.mock import AsyncMock

import litellm.exceptions as litellm_exc
import pytest

from metaculus_bot import fallback_openrouter
from metaculus_bot.credit_telemetry import (
    DIRECT_KEY_ALIAS,
    DONATED_KEY_ALIAS,
    KEY_ALIAS_METADATA_KEY,
    PERSONAL_KEY_ALIAS,
    ROLE_METADATA_KEY,
    llm_call_metadata,
)
from metaculus_bot.forecaster import ContinuationForecaster
from metaculus_bot.llm_configs import MANTIC_DIRECT_OPUS_MODEL, OPUS_FORECASTER, forecaster_role
from metaculus_bot.research.agentic import llm as agentic_llm
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.types import ContinuationContext, LoopConfig
from scripts.cost_report import QuestionCount, role_costs

_DONATED = "sk-donated"
_PERSONAL = "sk-personal"


def _config(model: str = "openai/gpt-5.6-luna", effort: str = "medium") -> LoopConfig:
    return LoopConfig(model=model, reasoning_effort=effort)


def _messages() -> list[dict[str, Any]]:
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": "brief"}]


def _last_kwargs(mock: AsyncMock) -> Any:
    assert mock.await_args is not None
    return mock.await_args.kwargs


@pytest.fixture
def acompletion(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr(agentic_llm, "acompletion", mock)
    return mock


def _set_keys(monkeypatch: pytest.MonkeyPatch, donated: str | None, personal: str | None) -> None:
    if donated is None:
        monkeypatch.delenv("OAI_ANTH_OPENROUTER_KEY", raising=False)
    else:
        monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", donated)
    if personal is None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", personal)


class TestKwargsPassthrough:
    @pytest.mark.asyncio
    async def test_prefix_added_and_call_kwargs(self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_keys(monkeypatch, donated=None, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: False)
        config = _config(effort="high")
        call = agentic_llm.build_default_llm_call(config)
        tools = [{"type": "function", "function": {"name": "fetch"}}]

        await call(_messages(), tools)

        kwargs = _last_kwargs(acompletion)
        assert kwargs["model"] == f"openrouter/{config.model}"
        assert kwargs["parallel_tool_calls"] is True
        assert kwargs["reasoning_effort"] == "high"
        # Without the whitelist, forecasting_tools' global litellm.drop_params=True silently strips the effort.
        assert kwargs["allowed_openai_params"] == ["reasoning_effort"]
        assert kwargs["temperature"] is None
        assert kwargs["tools"] == tools
        assert "tool_choice" not in kwargs
        assert kwargs["api_key"] == _PERSONAL

    @pytest.mark.asyncio
    async def test_existing_prefix_not_doubled(self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_keys(monkeypatch, donated=None, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: False)
        config = _config(model="openrouter/openai/gpt-5.6-luna")
        call = agentic_llm.build_default_llm_call(config)

        await call(_messages(), None)

        assert _last_kwargs(acompletion)["model"] == config.model
        assert "tools" not in _last_kwargs(acompletion)

    @pytest.mark.asyncio
    async def test_messages_list_is_shallow_copied(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=None, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: False)
        call = agentic_llm.build_default_llm_call(_config())
        messages = _messages()

        await call(messages, None)

        sent = _last_kwargs(acompletion)["messages"]
        assert sent == messages
        assert sent is not messages  # container copied: litellm mutations can't corrupt the transcript
        assert sent[0] is messages[0]  # dict identity preserved: providers cache on it


class TestKeyRouting:
    @pytest.mark.asyncio
    async def test_donated_key_first_when_routing_allows(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)

        call = agentic_llm.build_default_llm_call(_config())
        await call(_messages(), None)

        acompletion.assert_awaited_once()
        assert _last_kwargs(acompletion)["api_key"] == _DONATED

    @pytest.mark.asyncio
    async def test_fallback_to_personal_on_credential_error(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: True)
        acompletion.side_effect = [RuntimeError("401 unauthorized: invalid api key"), {"ok": True}]

        call = agentic_llm.build_default_llm_call(_config())
        result = await call(_messages(), None)

        assert result == {"ok": True}
        assert acompletion.await_count == 2
        first, second = acompletion.await_args_list
        assert first.kwargs["api_key"] == _DONATED
        assert second.kwargs["api_key"] == _PERSONAL

    @pytest.mark.asyncio
    async def test_fallback_retry_keeps_tools(self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: True)
        acompletion.side_effect = [RuntimeError("401 unauthorized: invalid api key"), {"ok": True}]
        tools = [{"type": "function", "function": {"name": "fetch"}}]

        await agentic_llm.build_default_llm_call(_config())(_messages(), tools)

        for attempt in acompletion.await_args_list:
            assert attempt.kwargs["tools"] == tools

    @pytest.mark.asyncio
    async def test_credit_role_metadata_names_the_key_each_attempt_bills(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The raw-acompletion transport stamps the CREDIT_ROLE_SPEND tag itself, per call,
        so a donated→personal fallback books its spend on the key that actually paid."""
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: True)
        acompletion.side_effect = [RuntimeError("401 unauthorized: invalid api key"), {"ok": True}]

        await agentic_llm.build_default_llm_call(_config())(_messages(), None)

        first, second = acompletion.await_args_list
        assert first.kwargs["metadata"] == llm_call_metadata(agentic_llm.GAP_FILL_V2_DRIVER_ROLE, DONATED_KEY_ALIAS)
        assert second.kwargs["metadata"] == llm_call_metadata(agentic_llm.GAP_FILL_V2_DRIVER_ROLE, PERSONAL_KEY_ALIAS)

    @pytest.mark.asyncio
    async def test_credit_role_metadata_on_the_single_key_path(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=None, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: False)

        await agentic_llm.build_default_llm_call(_config())(_messages(), None)

        assert _last_kwargs(acompletion)["metadata"] == llm_call_metadata(
            agentic_llm.GAP_FILL_V2_DRIVER_ROLE, PERSONAL_KEY_ALIAS
        )

    @pytest.mark.asyncio
    async def test_question_ref_on_the_config_is_stamped_on_every_call(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The driver is the one transport built per question, so it is the one that can name the
        question a PROMPT_SIZE_ALERT fired on."""
        _set_keys(monkeypatch, donated=None, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: False)
        config = LoopConfig(model="openai/gpt-5.6-luna", question_ref="https://www.metaculus.com/questions/650/")

        await agentic_llm.build_default_llm_call(config)(_messages(), None)

        assert _last_kwargs(acompletion)["metadata"] == llm_call_metadata(
            agentic_llm.GAP_FILL_V2_DRIVER_ROLE,
            PERSONAL_KEY_ALIAS,
            question_ref="https://www.metaculus.com/questions/650/",
        )

    @pytest.mark.asyncio
    async def test_fallback_is_counted_and_logged_like_the_wrapper(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The v2 fallback must feed the same accounting as ``FallbackOpenRouterLlm``.

        gap-fill v2 runs on every question in all four prod workflows, so this
        hand-rolled donated→personal retry was the highest-volume uninstrumented
        personal-key spend path: no counter, no ``PAID PERSONAL-KEY FALLBACK`` WARN,
        no contribution to the end-of-run summary. With credit alerting live again
        (since 2026-09-03) a v2-only fallback that should redden CI would silently not.
        """
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: True)
        acompletion.side_effect = [RuntimeError("401 unauthorized: invalid api key"), {"ok": True}]
        fallback_openrouter.reset_generic_key_fallback_count()
        fallback_openrouter.reset_credit_key_fallback_count()

        call = agentic_llm.build_default_llm_call(_config())
        with caplog.at_level("WARNING", logger="metaculus_bot.fallback_openrouter"):
            await call(_messages(), None)

        assert fallback_openrouter.get_generic_key_fallback_count() == 1
        # A 401 is not a credit shortfall, so the credit subset stays empty (generic adds once, one subset at most).
        assert fallback_openrouter.get_credit_key_fallback_count() == 0
        assert any("PAID PERSONAL-KEY FALLBACK" in message for message in caplog.messages)
        assert any("openrouter/openai/gpt-5.6-luna" in message for message in caplog.messages)

    @pytest.mark.asyncio
    async def test_credit_caused_fallback_counted_in_both_scalars_exactly_once(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Credit-caused fallbacks are a strict SUBSET of the generic total: generic
        adds the event, the credit subset subtracts it back out during the suppression
        window. Double-counting either side breaks cli.py's alertable arithmetic."""
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: True)
        acompletion.side_effect = [RuntimeError("402 payment required: insufficient credits"), {"ok": True}]
        fallback_openrouter.reset_generic_key_fallback_count()
        fallback_openrouter.reset_credit_key_fallback_count()

        call = agentic_llm.build_default_llm_call(_config())
        await call(_messages(), None)

        assert fallback_openrouter.get_generic_key_fallback_count() == 1
        assert fallback_openrouter.get_credit_key_fallback_count() == 1

    @pytest.mark.asyncio
    async def test_no_fallback_means_no_counter_bump(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rejected fallback bills nothing to the personal key, so it must not count."""
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: False)
        acompletion.side_effect = RuntimeError("403 forbidden: moderation")
        fallback_openrouter.reset_generic_key_fallback_count()

        call = agentic_llm.build_default_llm_call(_config())
        with pytest.raises(RuntimeError):
            await call(_messages(), None)

        assert fallback_openrouter.get_generic_key_fallback_count() == 0

    @pytest.mark.asyncio
    async def test_no_fallback_when_classifier_rejects(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: False)
        acompletion.side_effect = RuntimeError("403 forbidden: moderation")

        call = agentic_llm.build_default_llm_call(_config())
        with pytest.raises(RuntimeError, match="moderation"):
            await call(_messages(), None)

        acompletion.assert_awaited_once()
        assert _last_kwargs(acompletion)["api_key"] == _DONATED

    @pytest.mark.asyncio
    async def test_identical_keys_disable_fallback(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=_PERSONAL, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: True)
        acompletion.side_effect = RuntimeError("401 unauthorized")

        call = agentic_llm.build_default_llm_call(_config())
        with pytest.raises(RuntimeError, match="401"):
            await call(_messages(), None)

        acompletion.assert_awaited_once()  # same key twice would be pointless; the != guard skips the retry

    @pytest.mark.asyncio
    async def test_donated_only_uses_donated_without_fallback(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=_DONATED, personal=None)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: True)

        call = agentic_llm.build_default_llm_call(_config())
        await call(_messages(), None)

        acompletion.assert_awaited_once()
        assert _last_kwargs(acompletion)["api_key"] == _DONATED

    @pytest.mark.asyncio
    async def test_personal_only_when_routing_disallows_donated(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: False)

        call = agentic_llm.build_default_llm_call(_config())
        await call(_messages(), None)

        acompletion.assert_awaited_once()
        assert _last_kwargs(acompletion)["api_key"] == _PERSONAL


class TestDonatedMasterSwitch:
    """The one place this file runs the REAL ``should_route_via_donated_key`` rather than a stub.

    ``build_default_llm_call`` binds the predicate by name, so a Mantic run's
    ``DONATED_OPENROUTER_KEY_ENABLED=false`` has to reach it through the real function. The
    v2 driver is the highest-volume donated-key path in the bot, so it must bill the personal
    key with no donated attempt and no fallback wrapper when the switch is off.
    """

    @pytest.mark.asyncio
    async def test_switch_off_bills_personal_with_no_donated_attempt(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.setenv("DONATED_OPENROUTER_KEY_ENABLED", "false")

        call = agentic_llm.build_default_llm_call(_config("openai/gpt-5.6-luna"))
        await call(_messages(), None)

        acompletion.assert_awaited_once()
        kwargs = _last_kwargs(acompletion)
        assert kwargs["api_key"] == _PERSONAL
        assert kwargs["metadata"] == llm_call_metadata(agentic_llm.GAP_FILL_V2_DRIVER_ROLE, PERSONAL_KEY_ALIAS)

    @pytest.mark.asyncio
    async def test_switch_unset_routes_donated_first(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Companion: same keys, switch unset, and the real predicate picks the donated key, which
        shows the test above is exercising the switch rather than a stub."""
        _set_keys(monkeypatch, donated=_DONATED, personal=_PERSONAL)
        monkeypatch.delenv("DONATED_OPENROUTER_KEY_ENABLED", raising=False)

        call = agentic_llm.build_default_llm_call(_config("openai/gpt-5.6-luna"))
        await call(_messages(), None)

        acompletion.assert_awaited_once()
        kwargs = _last_kwargs(acompletion)
        assert kwargs["api_key"] == _DONATED
        assert kwargs["metadata"] == llm_call_metadata(agentic_llm.GAP_FILL_V2_DRIVER_ROLE, DONATED_KEY_ALIAS)


class TestTransientRetry:
    """The 2026-10-01 overload: a bare 5xx APIError killed the whole gap-fill v2 loop at step 0
    because the driver call had no retry. The loop's own wall deadline still bounds the retries."""

    @pytest.fixture(autouse=True)
    def no_real_sleep(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        fake_sleep = AsyncMock()
        monkeypatch.setattr("metaculus_bot.llm_retry.asyncio.sleep", fake_sleep)
        return fake_sleep

    @pytest.mark.asyncio
    async def test_overloaded_driver_call_is_retried(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=None, personal=_PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: False)
        overloaded = litellm_exc.APIError(
            status_code=502,
            message="OpenrouterException - Our servers are currently overloaded. Please try again later.",
            llm_provider="openrouter",
            model="openai/gpt-6.1-sol",
        )
        acompletion.side_effect = [overloaded, {"ok": True}]

        call = agentic_llm.build_default_llm_call(_config())
        result = await call(_messages(), None)

        assert result == {"ok": True}
        assert acompletion.await_count == 2


class TestAnthropicCaching:
    @pytest.mark.asyncio
    async def test_breakpoints_advance_without_mutating_transcript(self, acompletion: AsyncMock) -> None:
        call = agentic_llm.build_default_llm_call(_config(model="anthropic/claude-test"))
        messages = _messages()
        await call(messages, None)
        first = _last_kwargs(acompletion)["messages"]
        assert first[0]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert first[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert messages == _messages()
        messages.append({"role": "user", "content": "next"})
        await call(messages, None)
        second = _last_kwargs(acompletion)["messages"]
        assert second[1]["content"] == "brief"
        assert second[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert _last_kwargs(acompletion)["extra_body"]["provider"] == {"only": ["anthropic"], "allow_fallbacks": False}

    @pytest.mark.asyncio
    async def test_direct_route_falls_back_before_first_assistant_turn(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PERSONAL_ANT_KEY", "direct-key")
        monkeypatch.setenv("OPENROUTER_API_KEY", _PERSONAL)
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: True)
        error = litellm_exc.AuthenticationError(message="invalid key", model="x", llm_provider="anthropic")
        acompletion.side_effect = [error, {"ok": True}, {"ok": True}]
        call = agentic_llm.build_default_llm_call(LoopConfig(model=OPUS_FORECASTER.model, route="anthropic"))
        messages = _messages()
        await call(messages, None)
        assert acompletion.await_args_list[0].kwargs["model"] == MANTIC_DIRECT_OPUS_MODEL
        assert acompletion.await_args_list[0].kwargs["api_key"] == "direct-key"
        assert acompletion.await_args_list[0].kwargs["metadata"][KEY_ALIAS_METADATA_KEY] == DIRECT_KEY_ALIAS
        assert acompletion.await_args_list[1].kwargs["model"] == OPUS_FORECASTER.model

    @pytest.mark.asyncio
    async def test_direct_route_does_not_switch_after_assistant_turn(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PERSONAL_ANT_KEY", "direct-key")
        monkeypatch.setattr(agentic_llm, "should_retry_with_general_key", lambda exc: True)
        error = litellm_exc.AuthenticationError(message="invalid key", model="x", llm_provider="anthropic")
        acompletion.side_effect = error
        call = agentic_llm.build_default_llm_call(LoopConfig(model=OPUS_FORECASTER.model, route="anthropic"))
        with pytest.raises(litellm_exc.AuthenticationError):
            await call([*_messages(), {"role": "assistant", "content": "prior"}], None)
        assert acompletion.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("route", "field"), [("openrouter", "reasoning_details"), ("anthropic", "thinking_blocks")]
    )
    async def test_loop_replays_signed_blocks_in_next_transport_request(
        self,
        route: Literal["openrouter", "anthropic"],
        field: str,
        acompletion: AsyncMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("PERSONAL_ANT_KEY", "direct-key")
        monkeypatch.setenv("OPENROUTER_API_KEY", _PERSONAL)
        signed = [{"type": "thinking", "thinking": "private", "signature": "signature"}]
        call = {
            "id": "toolu_123",
            "type": "function",
            "function": {"name": "set_research_plan", "arguments": '{"gaps": [{"id": "g1", "question": "why"}]}'},
        }
        acompletion.side_effect = [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [call],
                            "provider_specific_fields": {field: signed},
                        }
                    }
                ],
                "usage": {"cache_read_input_tokens": 19, "cache_creation_input_tokens": 29},
            },
            {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
            {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
        ]
        config = LoopConfig(model="anthropic/claude-test", route=route, max_steps=3, wall_deadline_s=30)
        result = await run_agentic_loop("system", "user", [], config)
        replay = acompletion.await_args_list[1].kwargs["messages"][2]
        assert replay == {"role": "assistant", "content": None, "tool_calls": [call], field: signed}
        assert json.dumps(replay[field]).encode() == json.dumps(signed).encode()
        assert result.telemetry.cache_read_tokens == 19
        assert result.telemetry.cache_write_tokens == 29


class TestContinuationLedger:
    @pytest.mark.asyncio
    async def test_continuation_uses_single_attempt_transport(
        self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_keys(monkeypatch, donated=None, personal=_PERSONAL)
        acompletion.side_effect = [
            {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
            {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
            {"choices": [{"message": {"role": "assistant", "content": "forecast"}}]},
        ]
        retry = AsyncMock(side_effect=lambda operation, **kwargs: operation())

        async def invoke_once(operation, **kwargs):
            return await operation()

        retry.side_effect = invoke_once
        monkeypatch.setattr(agentic_llm, "invoke_with_transient_retry", retry)
        result = await run_agentic_loop("system", "brief", [], LoopConfig(model=OPUS_FORECASTER.model))
        assert result.continuation_context is not None
        calls_before = retry.await_count
        await ContinuationForecaster(OPUS_FORECASTER.model, result.continuation_context).invoke("question")
        assert retry.await_count == calls_before

    @pytest.mark.asyncio
    async def test_roles_reach_cost_report(self, acompletion: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_keys(monkeypatch, donated=None, personal=_PERSONAL)
        acompletion.return_value = {"choices": [{"message": {"content": "forecast"}}]}
        call = agentic_llm.build_default_llm_call(LoopConfig(model=OPUS_FORECASTER.model))
        await call(_messages(), [])
        context = ContinuationContext(_messages(), [], call, OPUS_FORECASTER.model)
        await ContinuationForecaster(OPUS_FORECASTER.model, context).invoke("question")
        roles = [entry.kwargs["metadata"][ROLE_METADATA_KEY] for entry in acompletion.await_args_list]
        assert roles == [agentic_llm.GAP_FILL_V2_DRIVER_ROLE, forecaster_role(OPUS_FORECASTER.model)]
        rows = [{"run_id": "run", "role": role, "calls": 1, "charged_usd": 0.1} for role in roles]
        assert {row.role for row in role_costs(rows, {"run": QuestionCount(1, "summary")})} == set(roles)
