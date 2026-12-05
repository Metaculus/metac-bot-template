import json
import logging
from unittest.mock import Mock, patch

import pytest
from forecasting_tools import GeneralLlm, NumericQuestion
from forecasting_tools.data_models.questions import DateQuestion

from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.constants import GAP_FILL_V2_FALLBACK_CONFIG
from metaculus_bot.llm_configs import OPUS_FORECASTER
from metaculus_bot.numeric.config import STANDARD_PERCENTILES, elicit_per_bin
from metaculus_bot.numeric.date_axis import as_epoch_question
from metaculus_bot.numeric.pmf_grid import pmf_grid
from metaculus_bot.research.agentic.types import ContinuationContext, ResearchLoopResult
from tests.agentic_fakes import FakeLlm, plan_call, response
from tests.pipeline_test_helpers import (
    CANNED_BINARY_REASONING,
    CANNED_MC_REASONING,
    CANNED_NUMERIC_REASONING,
    make_count_question,
    make_e2e_bot,
    make_real_binary_question,
    make_real_date_question,
    make_real_mc_question,
    make_real_numeric_question,
    metaculus_url,
    on_mantic,
)
from tests.test_agentic_gap_fill import _happy_path_llm, _patch_loop_internals


def _reply(question):
    if isinstance(question, DateQuestion) and not elicit_per_bin(as_epoch_question(question)):
        span = question.upper_bound - question.lower_bound
        values = {
            str(p): (question.lower_bound + span * (i / (len(STANDARD_PERCENTILES) - 1))).isoformat()
            for i, p in enumerate(STANDARD_PERCENTILES)
        }
        payload = {"question_type": "date", "declared_percentiles": values}
        return "```json\n" + json.dumps(payload) + "\n```"
    view = as_epoch_question(question) if isinstance(question, DateQuestion) else question
    if isinstance(view, NumericQuestion) and elicit_per_bin(view):
        keys = pmf_grid(view).keys
        payload = {"question_type": "pmf", "bin_probs": {key: 1 / len(keys) for key in keys}}
        return "```json\n" + json.dumps(payload) + "\n```"
    if question.question_type == "binary":
        return CANNED_BINARY_REASONING
    if question.question_type == "multiple_choice":
        return CANNED_MC_REASONING
    return CANNED_NUMERIC_REASONING


class TestForecastPipeline:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "question",
        [
            make_real_binary_question(),
            make_real_mc_question(),
            make_real_numeric_question(),
            make_real_date_question().model_copy(update={"page_url": metaculus_url(4001)}),
            make_count_question(4).model_copy(
                update={
                    "open_time": make_real_numeric_question().open_time,
                    "scheduled_resolution_time": make_real_numeric_question().scheduled_resolution_time,
                }
            ),
            on_mantic(make_real_date_question()),
        ],
        ids=["binary", "multiple-choice", "numeric", "date", "mantic-numeric-grid", "mantic-date-grid"],
    )
    async def test_continuation_peers_and_comment(self, question, monkeypatch, caplog):
        caplog.set_level(logging.INFO)
        reply = _reply(question)
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        monkeypatch.delenv("GAP_FILL_V2_REVERT_TO_TERRA", raising=False)
        transport = _happy_path_llm()
        transport._responses[0] = response(
            tool_calls=[
                plan_call(
                    gaps=[{"id": "g1", "question": "What is the June 2026 rate?"}],
                    dry_run_forecast={"question_type": "binary", "posterior_prob": 0.98765},
                )
            ]
        )
        transport._responses[-1] = response(content=reply)
        llm_patch, tools_patch = _patch_loop_internals(transport)
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [
            GeneralLlm(model=OPUS_FORECASTER.model),
            GeneralLlm(model="peer-one"),
            GeneralLlm(model="peer-two"),
        ]
        peer_prompts = []

        async def invoke(_self, prompt):
            peer_prompts.append(prompt)
            return reply

        monkeypatch.setattr(GeneralLlm, "invoke", invoke)
        with (
            llm_patch,
            tools_patch,
            patch.object(bot, "_get_notepad") as notepad,
            patch.object(bot._research, "_select_research_providers", return_value=[]),
            patch.object(bot._research, "_run_providers_parallel", return_value=("bundle", [], None)),
        ):
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(question)
        assert len(output.predictions) == 3
        markers = [
            record.getMessage() for record in caplog.records if record.getMessage().startswith("MEMBER_FORECAST:")
        ]
        assert sum("forecast_method=continuation" in marker for marker in markers) == 1
        assert sum("forecast_method=single_call" in marker for marker in markers) == 2
        assert transport.calls[-1]["messages"][:-3] == transport.calls[-2]["messages"]
        assert transport.calls[-1]["tools"] == transport.calls[0]["tools"]
        assert len(peer_prompts) == 2
        assert all(
            "The unemployment rate was 4.1 percent in June." in prompt and "0.98765" not in prompt
            for prompt in peer_prompts
        )
        assert all("Research agent transcript" in prompt for prompt in peer_prompts)
        assert any(f"Model: {OPUS_FORECASTER.model}" in p.reasoning for p in output.predictions)
        comment = bot._create_comment(question, [output], output.predictions[0].prediction_value, 0, 0)
        research_section = comment.split("# RESEARCH", 1)[1].split("# FORECASTS", 1)[0]
        assert "Agentic Research Findings" in research_section
        assert "Research agent transcript" not in research_section

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["model-mismatch", "revert-switch"])
    async def test_single_call_when_continuation_cannot_be_used(self, reason, monkeypatch, caplog):
        caplog.set_level(logging.INFO)
        if reason == "revert-switch":
            monkeypatch.setenv("GAP_FILL_V2_REVERT_TO_TERRA", "true")
        driver = "other/model" if reason == "model-mismatch" else GAP_FILL_V2_FALLBACK_CONFIG.model
        transport = FakeLlm([])
        context = ContinuationContext([], [], transport, driver)
        result = ResearchLoopResult(
            driver, "concluded", "findings", "## Research agent transcript\n\nevidence", context
        )
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [GeneralLlm(model=OPUS_FORECASTER.model)]
        prompts = []

        async def invoke(_self, prompt):
            prompts.append(prompt)
            return CANNED_BINARY_REASONING

        async def research(_question, time_budget=None):
            return "bundle and findings", result

        monkeypatch.setattr(GeneralLlm, "invoke", invoke)
        with patch.object(bot, "run_research_with_loop", research), patch.object(bot, "_get_notepad") as notepad:
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(make_real_binary_question())
        assert len(output.predictions) == 1
        assert not transport.calls
        assert "bundle and findings" in prompts[0]
        assert "Research agent transcript" in prompts[0]
        assert any("forecast_method=single_call" in record.getMessage() for record in caplog.records)

    @pytest.mark.asyncio
    async def test_loop_result_flows_through_research_orchestrator(self, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        transport = _happy_path_llm()
        transport._responses[-1] = response(content=CANNED_BINARY_REASONING)
        llm_patch, tools_patch = _patch_loop_internals(transport)
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [GeneralLlm(model=OPUS_FORECASTER.model)]
        with (
            llm_patch,
            tools_patch,
            patch.object(bot, "_get_notepad") as notepad,
            patch.object(bot._research, "_select_research_providers", return_value=[]),
            patch.object(bot._research, "_run_providers_parallel", return_value=("bundle", [], None)),
        ):
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(make_real_binary_question())
        assert len(output.predictions) == 1
        assert len(transport.calls) == 4
        assert transport.calls[-1]["messages"][:-1] == transport.calls[-2]["messages"] + [
            transport.calls[-1]["messages"][-3],
            transport.calls[-1]["messages"][-2],
        ]
        assert transport.calls[-1]["tools"] == transport.calls[0]["tools"]
        assert "Agentic Research Findings" in output.research_report
