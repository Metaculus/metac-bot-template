import asyncio
import logging
from collections.abc import Generator
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import ReasonedPrediction

from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.constants import GAP_FILL_V2_FALLBACK_CONFIG
from metaculus_bot.forecaster import ContinuationForecaster, TemplateForecaster
from metaculus_bot.llm_configs import FORECASTER_LLMS, MANTIC_FALLBACK_FORECASTER, OPUS_FORECASTER
from metaculus_bot.research.agentic import run_agentic_loop
from metaculus_bot.research.agentic.types import ContinuationContext, LoopResult, LoopTelemetry, ResearchLoopResult
from metaculus_bot.research.agentic_gap_fill import _exit_cause, run_gap_fill_v2
from metaculus_bot.research.gap_fill_stages import run_gap_fill_passes
from metaculus_bot.time_budget import QuestionTimeBudget
from scripts.telemetry.markers import MARKER_SPECS
from tests import mantic_e2e_harness
from tests.agentic_fakes import FakeLlm, loop_config
from tests.mantic_fakes import BINARY_POST_ID
from tests.pipeline_test_helpers import CANNED_BINARY_REASONING, make_e2e_bot, make_real_binary_question


class TestResearchLoopFallback:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["error", "zero_tool_calls", "refusal"])
    async def test_failed_loop_runs_fallback(self, reason, monkeypatch, caplog):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        first = LoopTelemetry(tool_calls=1, error="failure" if reason == "error" else None)
        if reason == "zero_tool_calls":
            first.tool_calls = 0
        if reason == "refusal":
            first.refusal = True
        results = [LoopResult("", first, []), LoopResult("terra findings", LoopTelemetry(tool_calls=1), [])]
        runner = AsyncMock(side_effect=results)
        with (
            patch("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", runner),
            caplog.at_level(logging.WARNING),
        ):
            findings = await run_gap_fill_v2(
                make_real_binary_question(),
                "bundle",
                is_benchmarking=False,
                remaining_research_s=lambda: 1000.0,
            )
        assert findings.findings == "terra findings"
        assert runner.await_count == 2
        assert findings.research_loop_result is not None
        assert findings.research_loop_result.driver_model == GAP_FILL_V2_FALLBACK_CONFIG.model
        assert f"reason={reason} outcome=ran" in caplog.text

    @pytest.mark.asyncio
    async def test_insufficient_budget_skips_fallback(self, monkeypatch, caplog):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        runner = AsyncMock(return_value=LoopResult("", LoopTelemetry(error="failure"), []))
        with (
            patch("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", runner),
            caplog.at_level(logging.WARNING),
        ):
            await run_gap_fill_v2(
                make_real_binary_question(), "bundle", is_benchmarking=False, remaining_research_s=lambda: 100.0
            )
        assert runner.await_count == 1
        assert "reason=error outcome=skipped_budget" in caplog.text
        assert runner.await_args is not None
        assert runner.await_args.args[3].wall_deadline_s < 100.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("finish_reason", "content"), [("refusal", "no"), ("stop", "")])
    async def test_refusal_recorded(self, finish_reason, content):
        response = {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}
        result = await run_agentic_loop("system", "user", [], loop_config(), llm_call=FakeLlm([response]))
        assert result.telemetry.refusal
        assert _exit_cause(result.telemetry, loop_config()) == "refusal"


class TestManticSubstitute:
    @pytest.mark.asyncio
    async def test_wall_clock_during_substitute_attributes_both_attempts(self, monkeypatch):
        monkeypatch.setattr("metaculus_bot.forecaster.MANTIC_FALLBACK_RESERVE_S", 0.01)
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        bot._forecaster_llms = [OPUS_FORECASTER]
        question = make_real_binary_question()
        budget = QuestionTimeBudget(
            total_s=0.05, started_at=asyncio.get_running_loop().time(), close_time=None, close_limited=True
        )
        fallback_started = asyncio.Event()

        async def predict(_question, _research, llm, _chart):
            if llm is OPUS_FORECASTER:
                raise ValueError("primary failed")
            fallback_started.set()
            await asyncio.Event().wait()

        with patch.object(bot, "_make_prediction", side_effect=predict):
            primary = bot._forecaster_with_soft_deadline(
                question, "bundle", OPUS_FORECASTER, qid=question.id_of_question
            )
            task = bot._mantic_substitute(primary, question, "bundle", chart_b64=None, time_budget=budget)
            assert question.id_of_question is not None
            await bot._gather_predictions_with_wall_clock([task], question.id_of_question, budget)
        assert fallback_started.is_set()
        assert [drop.model for drop in bot._forecaster_drops] == [
            OPUS_FORECASTER.model,
            MANTIC_FALLBACK_FORECASTER.model,
        ]

    @pytest.mark.asyncio
    async def test_slow_primary_leaves_time_for_substitute(self, monkeypatch):
        clock = [0.0]
        monkeypatch.setattr("metaculus_bot.time_budget.time", SimpleNamespace(monotonic=lambda: clock[0]))
        monkeypatch.setattr("metaculus_bot.forecaster.MANTIC_FALLBACK_RESERVE_S", 0.05, raising=False)
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        bot._forecaster_llms = [OPUS_FORECASTER]
        question = make_real_binary_question()
        budget = QuestionTimeBudget(total_s=0.1, started_at=0, close_time=None, close_limited=True)

        async def predict(_question, _research, llm, _chart):
            if llm is OPUS_FORECASTER:
                try:
                    await asyncio.Event().wait()
                finally:
                    clock[0] = 0.05
            assert budget.remaining_s() > 0
            return ReasonedPrediction(prediction_value=0.3, reasoning="fallback")

        with patch.object(bot, "_make_prediction", side_effect=predict):
            primary = bot._forecaster_with_soft_deadline(
                question, "bundle", OPUS_FORECASTER, qid=question.id_of_question
            )
            task = bot._mantic_substitute(primary, question, "bundle", chart_b64=None, time_budget=budget)
            assert question.id_of_question is not None
            predictions, errors, _ = await bot._gather_predictions_with_wall_clock(
                [task], question.id_of_question, budget
            )
        assert not errors
        assert predictions[0].prediction_value == pytest.approx(0.3)
        assert budget.remaining_s() > 0

    @pytest.mark.asyncio
    async def test_both_failures_are_attributed_once(self):
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        bot._forecaster_llms = [OPUS_FORECASTER]
        question = make_real_binary_question()
        budget = bot._build_time_budget(question)
        with patch.object(bot, "_make_prediction", new=AsyncMock(side_effect=ValueError("failed"))):
            primary = bot._forecaster_with_soft_deadline(
                question, "bundle", OPUS_FORECASTER, qid=question.id_of_question
            )
            task = bot._mantic_substitute(primary, question, "bundle", chart_b64=None, time_budget=budget)
            assert question.id_of_question is not None
            await bot._gather_predictions_with_wall_clock([task], question.id_of_question, budget)
        assert [drop.model for drop in bot._forecaster_drops] == [
            OPUS_FORECASTER.model,
            MANTIC_FALLBACK_FORECASTER.model,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fails", [True, False])
    async def test_substitute_only_after_failure(self, fails, caplog, monkeypatch):
        monkeypatch.setattr("metaculus_bot.time_budget.time", SimpleNamespace(monotonic=lambda: 100.0))
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        question = make_real_binary_question()
        question.page_url = "https://competitions.mantic.com/questions/123"
        bot._forecaster_llms = [OPUS_FORECASTER]
        budget = QuestionTimeBudget(total_s=2200, started_at=0, close_time=None, close_limited=True)
        calls = []

        async def predict(_question, research, llm, _chart):
            calls.append((research, llm))
            if llm is OPUS_FORECASTER and fails:
                raise ValueError("failed")
            return "forecast"

        with (
            patch.object(bot, "run_research_with_loop", new=AsyncMock(return_value=("bundle", None))),
            patch.object(bot, "_make_prediction", side_effect=predict),
            caplog.at_level(logging.WARNING),
        ):
            _, tasks = await bot._prepare_forecast_tasks(question, budget)
            assert await tasks[0] == "forecast"
        assert (len(calls) == 2) == fails
        if fails:
            assert calls[-1] == ("bundle", MANTIC_FALLBACK_FORECASTER)
            assert "MANTIC_SOLO_FALLBACK" in caplog.text
            assert bot.alertable_count > 0


class TestOtherManticRoster:
    @pytest.mark.asyncio
    async def test_failure_of_another_single_member_does_not_invoke_substitute(self):
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        question = make_real_binary_question()
        question.page_url = "https://competitions.mantic.com/questions/123"
        bot._forecaster_llms = [MANTIC_FALLBACK_FORECASTER]
        budget = bot._build_time_budget(question)
        with (
            patch.object(bot, "run_research_with_loop", new=AsyncMock(return_value=("bundle", None))),
            patch.object(bot, "_make_prediction", new=AsyncMock(side_effect=ValueError("failed"))) as predict,
        ):
            _, tasks = await bot._prepare_forecast_tasks(question, budget)
            with pytest.raises(ValueError, match="failed"):
                await tasks[0]
        assert predict.await_count == 1


class TestCloseLimitedResearch:
    @pytest.mark.asyncio
    async def test_deadline_and_budget_decision_use_remaining_research_time(self, monkeypatch, caplog):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        monkeypatch.setattr("metaculus_bot.time_budget.time.monotonic", lambda: 1100.0)
        budget = QuestionTimeBudget(total_s=2200, started_at=100, close_time=None, close_limited=True)
        runner = AsyncMock(return_value=LoopResult("", LoopTelemetry(error="failure"), []))
        with (
            patch("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", runner),
            caplog.at_level(logging.WARNING),
        ):
            outcome = await run_gap_fill_passes(
                make_real_binary_question(), "bundle", fast_path=False, is_benchmarking=False, time_budget=budget
            )
        assert runner.await_count == 1
        assert runner.await_args is not None
        assert runner.await_args.args[3].wall_deadline_s == pytest.approx(95.0)
        assert outcome.v2_result is not None
        assert outcome.v2_result.continuation_context is None
        assert outcome.v2_errors == 1
        assert "outcome=skipped_budget" in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["error", "zero_tool_calls", "refusal"])
    async def test_close_limited_failure_runs_fallback_when_budget_allows(self, reason, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        clock = [100.0]
        monkeypatch.setattr("metaculus_bot.time_budget.time.monotonic", lambda: clock[0])
        budget = QuestionTimeBudget(total_s=3000, started_at=0, close_time=None, close_limited=True)
        first = LoopTelemetry(tool_calls=1, error="failed" if reason == "error" else None)
        if reason == "zero_tool_calls":
            first.tool_calls = 0
        if reason == "refusal":
            first.refusal = True
        calls = []

        async def run_loop(_system, _brief, _tools, config, **_kwargs):
            calls.append(config)
            if len(calls) == 1:
                clock[0] += 200
                return LoopResult("", first, [])
            return LoopResult("fallback evidence", LoopTelemetry(tool_calls=1), [])

        with patch("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", side_effect=run_loop):
            outcome = await run_gap_fill_passes(
                make_real_binary_question(), "bundle", fast_path=False, is_benchmarking=False, time_budget=budget
            )
        assert len(calls) == 2
        assert calls[1].model == GAP_FILL_V2_FALLBACK_CONFIG.model
        assert outcome.v2_errors == 1
        assert "fallback evidence" in outcome.research

    @pytest.mark.asyncio
    async def test_loop_does_not_start_when_margin_exhausts_research_budget(self, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        monkeypatch.setattr("metaculus_bot.time_budget.time.monotonic", lambda: 1199.0)
        budget = QuestionTimeBudget(total_s=2200, started_at=100, close_time=None, close_limited=True)
        runner = AsyncMock()
        with patch("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", runner):
            outcome = await run_gap_fill_passes(
                make_real_binary_question(), "bundle", fast_path=False, is_benchmarking=False, time_budget=budget
            )
        assert runner.await_count == 0
        assert outcome.budget_cut


class TestFallbackMarkers:
    def test_marker_registry_extracts_fallback_fields(self):
        specs = {spec.name: spec for spec in MARKER_SPECS}
        loop = specs["research_loop_fallback"].regex.search(
            "RESEARCH_LOOP_FALLBACK: question=https://www.metaculus.com/questions/1001/ reason=refusal outcome=ran"
        )
        mantic = specs["mantic_solo_fallback"].regex.search("MANTIC_SOLO_FALLBACK: question=123")
        assert loop is not None
        assert loop.groupdict()["reason"] == "refusal"
        assert loop.groupdict()["outcome"] == "ran"
        assert mantic is not None
        assert mantic.groupdict()["question"] == "123"


class TestFallbackFeedsMembers:
    @pytest.mark.asyncio
    async def test_terra_transcript_reaches_all_members_without_continuation(self, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        bot._forecaster_llms = FORECASTER_LLMS
        question = make_real_binary_question()
        budget = bot._build_time_budget(question)
        results = [
            LoopResult("", LoopTelemetry(error="failure"), []),
            LoopResult(
                "terra findings", LoopTelemetry(tool_calls=1), [{"role": "assistant", "content": "terra evidence"}]
            ),
        ]
        runner = AsyncMock(side_effect=results)
        seen = []

        async def research(question, *, time_budget):
            outcome = await run_gap_fill_passes(
                question, "bundle", fast_path=False, is_benchmarking=False, time_budget=time_budget
            )
            return outcome.research, outcome.v2_result

        async def predict(_question, text, llm, _chart):
            seen.append((text, llm.model))
            return "forecast"

        with (
            patch("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", runner),
            patch.object(bot, "run_research_with_loop", side_effect=research),
            patch.object(bot, "_make_prediction", side_effect=predict),
        ):
            comment_research, tasks = await bot._prepare_forecast_tasks(question, budget)
            assert await asyncio.gather(*tasks) == ["forecast"] * 3
        assert runner.await_count == 2
        assert "terra evidence" not in comment_research
        assert "terra findings" in comment_research
        assert len(seen) == 3
        assert all("terra evidence" in text and "bundle" in text for text, _ in seen)

    @pytest.mark.asyncio
    async def test_members_still_forecast_when_fallback_budget_is_insufficient(self, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        monkeypatch.setattr("metaculus_bot.time_budget.time.monotonic", lambda: 1100.0)
        budget = QuestionTimeBudget(total_s=2200, started_at=100, close_time=None, close_limited=True)
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        bot._forecaster_llms = FORECASTER_LLMS
        runner = AsyncMock(return_value=LoopResult("", LoopTelemetry(error="failure"), []))
        predict = AsyncMock(return_value="forecast")

        async def research(question, *, time_budget):
            outcome = await run_gap_fill_passes(
                question, "bundle", fast_path=False, is_benchmarking=False, time_budget=time_budget
            )
            assert outcome.v2_result is not None
            return outcome.research, outcome.v2_result

        with (
            patch("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", runner),
            patch.object(bot, "run_research_with_loop", side_effect=research),
            patch.object(bot, "_make_prediction", predict),
        ):
            _, tasks = await bot._prepare_forecast_tasks(make_real_binary_question(), budget)
            assert await asyncio.gather(*tasks) == ["forecast"] * 3
        assert runner.await_count == 1
        assert predict.await_count == 3
        assert all(call.args[1] == "bundle" for call in predict.await_args_list)


class TestManticPublication:
    def test_substitute_is_parsed_attributed_and_published(self, monkeypatch):
        original_factory = mantic_e2e_harness.make_e2e_bot
        original_predict = TemplateForecaster._make_prediction
        original_transport = mantic_e2e_harness.install_fake_transport
        attempts = []

        async def research(question, time_budget=None):
            context = ContinuationContext([], [], FakeLlm([]), OPUS_FORECASTER.model)
            return "bundle", ResearchLoopResult(OPUS_FORECASTER.model, "concluded", "", "peer evidence", context)

        def binary_transport(mp, posts):
            return original_transport(mp, [post for post in posts if post["id"] == BINARY_POST_ID])

        def make_single_member(strategy, n_forecasters=3, **kwargs):
            kwargs["min_forecasters_to_publish"] = 1
            bot = original_factory(strategy, n_forecasters=n_forecasters, **kwargs)
            bot._forecaster_llms = [OPUS_FORECASTER]
            return bot

        async def predict(self, question, research, llm_to_use=None, chart_b64=None):
            attempts.append(llm_to_use)
            if llm_to_use is not MANTIC_FALLBACK_FORECASTER:
                raise ValueError("primary failed")
            return await original_predict(self, question, research, llm_to_use, chart_b64)

        monkeypatch.delenv("GAP_FILL_V2_REVERT_TO_TERRA", raising=False)
        monkeypatch.setattr(mantic_e2e_harness, "_stub_research", research)
        monkeypatch.setattr(mantic_e2e_harness, "make_e2e_bot", make_single_member)
        monkeypatch.setattr(mantic_e2e_harness, "install_fake_transport", binary_transport)
        monkeypatch.setattr(TemplateForecaster, "_make_prediction", predict)
        monkeypatch.setattr(MANTIC_FALLBACK_FORECASTER, "invoke", AsyncMock(return_value=CANNED_BINARY_REASONING))
        posts = mantic_e2e_harness.future_dated_posts()
        iterator = cast(Generator[mantic_e2e_harness.ManticRun, None, None], mantic_e2e_harness.run_mantic_mode(posts))
        try:
            run = next(iterator)
            assert len(run.forecast_posts()) == 1
            assert len(run.comment_posts()) == 1
            assert "MANTIC_SOLO_FALLBACK" in run.log_text
            assert len(attempts) == 3
            assert "peer evidence" not in str(run.comment_posts()[0].body)
            assert MANTIC_FALLBACK_FORECASTER.model.rsplit("/", 1)[-1] in str(run.comment_posts()[0].body)
        finally:
            iterator.close()


class TestLoopSkippedForecast:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("skip", ["benchmark", "fast_path"])
    async def test_opus_forecasts_once_when_loop_is_skipped(self, skip, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        monkeypatch.setattr("metaculus_bot.time_budget.time", SimpleNamespace(monotonic=lambda: 100.0))
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        bot._forecaster_llms = [OPUS_FORECASTER]
        question = make_real_binary_question()
        budget = QuestionTimeBudget(
            total_s=1000 if skip == "fast_path" else 2200, started_at=0, close_time=None, close_limited=True
        )
        runner = AsyncMock()
        predict = AsyncMock(return_value="forecast")

        async def research(question, *, time_budget):
            outcome = await run_gap_fill_passes(
                question,
                "bundle",
                fast_path=time_budget.fast_path,
                is_benchmarking=skip == "benchmark",
                time_budget=time_budget,
            )
            return outcome.research, outcome.v2_result

        with (
            patch("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", runner),
            patch.object(bot, "run_research_with_loop", side_effect=research),
            patch.object(bot, "_make_prediction", predict),
        ):
            _, tasks = await bot._prepare_forecast_tasks(question, budget)
            assert await tasks[0] == "forecast"
        assert runner.await_count == 0
        assert predict.await_count == 1
        assert predict.await_args is not None
        assert predict.await_args.args[1] == "bundle"
        assert predict.await_args.args[2] is OPUS_FORECASTER


class TestCloseLimitedSurvivors:
    @pytest.mark.asyncio
    async def test_other_members_survive_an_unavailable_astra(self, monkeypatch):
        monkeypatch.setattr("metaculus_bot.time_budget.time", SimpleNamespace(monotonic=lambda: 100.0))
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        bot._forecaster_llms = FORECASTER_LLMS
        budget = QuestionTimeBudget(total_s=2200, started_at=0, close_time=None, close_limited=True)
        question = make_real_binary_question()

        async def predict(_question, _research, llm, _chart):
            if llm is FORECASTER_LLMS[2]:
                raise ValueError("unavailable on both keys")
            return ReasonedPrediction(prediction_value=0.3, reasoning=f"Model: {llm.model}")

        with (
            patch.object(bot, "run_research_with_loop", new=AsyncMock(return_value=("bundle", None))),
            patch.object(bot, "_make_prediction", side_effect=predict),
        ):
            _, tasks = await bot._prepare_forecast_tasks(question, budget)
            assert question.id_of_question is not None
            predictions, errors, _ = await bot._gather_predictions_with_wall_clock(
                tasks, question.id_of_question, budget
            )
        assert len(predictions) == 2
        assert len(errors) == 1
        assert sum(cast(float, p.prediction_value) for p in predictions) / len(predictions) == pytest.approx(0.3)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cause", ["deadline", "tool_call_limit"])
    async def test_loop_limit_keeps_continuation(self, cause, monkeypatch):
        monkeypatch.setattr("metaculus_bot.time_budget.time", SimpleNamespace(monotonic=lambda: 100.0))
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        bot._forecaster_llms = [OPUS_FORECASTER]
        budget = QuestionTimeBudget(total_s=2200, started_at=0, close_time=None, close_limited=True)
        context = ContinuationContext([], [], FakeLlm([]), OPUS_FORECASTER.model)
        seen = []

        async def research(_question, *, time_budget):
            return "bundle and findings", ResearchLoopResult(
                OPUS_FORECASTER.model, cause, "findings", "transcript", context
            )

        async def predict(_question, _research, llm, _chart):
            seen.append(llm)
            return "forecast"

        with (
            patch.object(bot, "run_research_with_loop", side_effect=research),
            patch.object(bot, "_make_prediction", side_effect=predict),
        ):
            _, tasks = await bot._prepare_forecast_tasks(make_real_binary_question(), budget)
            assert await tasks[0] == "forecast"
        assert len(seen) == 1
        assert isinstance(seen[0], ContinuationForecaster)


class TestLoopPlatformRoute:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("url", "key", "fallback", "expected"),
        [
            ("https://competitions.mantic.com/questions/123", "key", False, "anthropic"),
            ("https://www.metaculus.com/questions/123", "key", False, "openrouter"),
            ("https://competitions.mantic.com/questions/123", "", False, "openrouter"),
            ("https://competitions.mantic.com/questions/123", "key", True, "openrouter"),
        ],
    )
    async def test_driver_route(self, url, key, fallback, expected, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.setenv("PERSONAL_ANT_KEY", key)
        question = make_real_binary_question()
        question.page_url = url
        responses = [
            LoopResult("", LoopTelemetry(error="failure" if fallback else None, tool_calls=1), []),
            LoopResult("", LoopTelemetry(tool_calls=1), []),
        ]
        runner = AsyncMock(side_effect=responses)
        with patch("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", runner):
            await run_gap_fill_v2(question, "bundle", is_benchmarking=False, remaining_research_s=lambda: 1000.0)
        assert runner.await_args is not None
        assert runner.await_args.args[3].route == expected
