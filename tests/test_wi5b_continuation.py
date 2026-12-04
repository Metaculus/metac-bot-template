import asyncio
import logging
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from forecasting_tools import GeneralLlm

import metaculus_bot.forecaster as forecaster_module
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.forecaster import ContinuationForecaster, _can_continue
from metaculus_bot.llm_configs import OPUS_FORECASTER
from metaculus_bot.research.agentic.types import ContinuationContext, LoopTelemetry
from metaculus_bot.research.agentic_gap_fill import _exit_cause
from metaculus_bot.research.gap_fill_stages import run_gap_fill_passes
from metaculus_bot.time_budget import QuestionTimeBudget
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call
from tests.pipeline_test_helpers import CANNED_BINARY_REASONING, make_e2e_bot, make_real_binary_question
from tests.test_agentic_gap_fill import BUNDLE, _happy_path_llm, _patch_loop_internals


class TestContinuationForecaster:
    @pytest.mark.asyncio
    async def test_preserves_conversation_and_tools(self) -> None:
        transport = FakeLlm([response(content="forecast")])
        messages: list[dict[str, Any]] = [{"role": "user", "content": "research"}]
        tools = [{"type": "function", "function": {"name": "search"}}]
        context = ContinuationContext(messages, tools, transport, "vendor/model")
        member = ContinuationForecaster("openrouter/vendor/model", context)

        assert await member.invoke("production prompt") == "forecast"
        assert transport.calls[0]["messages"][:-1] == messages
        assert "production prompt" in transport.calls[0]["messages"][-1]["content"]
        assert transport.calls[0]["tools"] == tools

    @pytest.mark.asyncio
    async def test_tool_call_is_a_failure(self) -> None:
        transport = FakeLlm([response(tool_calls=[tool_call("id", "search")])])
        context = ContinuationContext([], [], transport, "vendor/model")
        member = ContinuationForecaster("vendor/model", context)

        with pytest.raises(ValueError, match="tool calls"):
            await member.invoke("production prompt")


class TestResearchResult:
    @pytest.mark.asyncio
    async def test_loop_result_reaches_gap_fill_outcome(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        transport = _happy_path_llm()
        llm_patch, tools_patch = _patch_loop_internals(transport)
        with llm_patch, tools_patch:
            outcome = await run_gap_fill_passes(
                make_real_binary_question(), BUNDLE, fast_path=False, is_benchmarking=False, time_budget=None
            )
        assert len(transport.calls) == 3
        assert outcome.v2_result is not None
        assert outcome.v2_result.continuation_context is not None
        assert "Research agent transcript" in outcome.v2_result.peer_transcript
        assert outcome.v2_result.findings in outcome.research


class TestContinuationSelection:
    def test_only_matching_driver_can_continue(self) -> None:
        context = ContinuationContext([], [], FakeLlm([]), OPUS_FORECASTER.model.removeprefix("openrouter/"))
        assert _can_continue(OPUS_FORECASTER, context)
        context.driver_model = "other/model"
        assert not _can_continue(OPUS_FORECASTER, context)


class TestContinuationFallback:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["stall", "unparseable"])
    async def test_failed_continuation_uses_real_research_with_remaining_time(
        self, failure: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        clock = [0.0]
        timeouts: list[float] = []
        real_wait = asyncio.wait

        async def controlled_wait(tasks, **kwargs):
            timeout = kwargs["timeout"]
            timeouts.append(timeout)
            if len(timeouts) == 1 and failure == "stall":
                await asyncio.sleep(0)
                clock[0] += timeout
                return set(), set(tasks)
            done, pending = await real_wait(tasks, timeout=1)
            if len(timeouts) == 1:
                clock[0] += 15
            return done, pending

        async def stalled_transport(messages, tools, *, tool_choice=None):
            await asyncio.Event().wait()

        transport = stalled_transport if failure == "stall" else FakeLlm([response(content="unparseable")])
        context = ContinuationContext([{"role": "user", "content": "earlier"}], [], transport, OPUS_FORECASTER.model)
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        question = make_real_binary_question()
        llm = GeneralLlm(model=OPUS_FORECASTER.model)
        prompts: list[str] = []

        async def single_call(_self, prompt):
            prompts.append(prompt)
            return CANNED_BINARY_REASONING

        monkeypatch.setattr(forecaster_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        monkeypatch.setattr(
            forecaster_module,
            "asyncio",
            SimpleNamespace(create_task=asyncio.create_task, wait=controlled_wait, gather=asyncio.gather),
        )
        monkeypatch.setattr(GeneralLlm, "invoke", single_call)
        monkeypatch.setattr("metaculus_bot.value_extraction.parse_structured", AsyncMock(side_effect=ValueError("bad")))
        caplog.set_level(logging.INFO)
        budget = cast(QuestionTimeBudget, SimpleNamespace(remaining_s=lambda: 500.0 - clock[0]))
        with patch.object(bot, "_get_notepad", return_value=Mock(total_predictions_attempted=0)):
            prediction = await bot._continuation_with_fallback(
                question, "bundle and transcript", llm, context=context, time_budget=budget, chart_b64=None
            )
        assert prediction.prediction_value == pytest.approx(0.22)
        assert "bundle and transcript" in prompts[0]
        assert "Research is in the preceding conversation" not in prompts[0]
        assert timeouts == [300.0, 200.0 if failure == "stall" else 485.0]
        assert any("forecast_method=fallback" in record.getMessage() for record in caplog.records)

    @pytest.mark.asyncio
    async def test_both_attempts_failing_record_the_fallback_drop(self) -> None:
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        llm = GeneralLlm(model=OPUS_FORECASTER.model)
        bot._forecaster_llms = [llm]
        question = make_real_binary_question()
        budget = bot._build_time_budget(question)
        context = ContinuationContext([], [], FakeLlm([]), llm.model)
        with patch.object(bot, "_make_prediction", new=AsyncMock(side_effect=ValueError("failure"))):
            task = bot._continuation_with_fallback(
                question, "research", llm, context=context, time_budget=budget, chart_b64=None
            )
            assert question.id_of_question is not None
            valid, errors, _ = await bot._gather_predictions_with_wall_clock([task], question.id_of_question, budget)
        assert not valid
        assert errors
        assert bot._forecaster_drops[0].cause == "continuation_fallback"


class TestLoopExitCause:
    @pytest.mark.parametrize(
        ("telemetry", "expected"),
        [
            (LoopTelemetry(error="failed"), "error"),
            (LoopTelemetry(deadline_hit=True), "deadline"),
            (LoopTelemetry(concluded_early=True), "concluded"),
            (LoopTelemetry(tool_calls=2), "tool_call_limit"),
            (LoopTelemetry(steps=3), "step_limit"),
            (LoopTelemetry(steps=1), "no_action"),
        ],
    )
    def test_distinguishes_loop_exits(self, telemetry: LoopTelemetry, expected: str) -> None:
        assert _exit_cause(telemetry, loop_config(max_tool_calls=2, max_steps=3)) == expected
