from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest
from forecasting_tools import (
    BinaryQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
    PredictedOptionList,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption
from forecasting_tools.data_models.numeric_report import Percentile

from metaculus_bot import stacking
from metaculus_bot.prompts import (
    stacking_binary_prompt,
    stacking_multiple_choice_prompt,
    stacking_numeric_prompt,
)
from metaculus_bot.value_extraction import ExtractionOutcome, McForecast
from tests.conftest import make_mock_numeric_question

# _forecasting_window_str asserts on open_time / scheduled_resolution_time;
# populate in every mock question fixture below.
_OPEN = datetime.now() - timedelta(days=30)
_RESOLVE = datetime.now() + timedelta(days=365)


def _make_binary_q() -> BinaryQuestion:
    q = MagicMock(spec=BinaryQuestion)
    q.id_of_question = 1
    q.question_text = "Will it rain?"
    q.background_info = "bg"
    q.resolution_criteria = "rc"
    q.fine_print = ""
    q.page_url = "https://example.com/q/1"
    q.open_time = _OPEN
    q.scheduled_resolution_time = _RESOLVE
    return q


def _make_mc_q() -> MultipleChoiceQuestion:
    q = MagicMock(spec=MultipleChoiceQuestion)
    q.id_of_question = 2
    q.question_text = "Which color?"
    q.options = ["Red", "Blue"]
    q.background_info = "bg"
    q.resolution_criteria = "rc"
    q.fine_print = ""
    q.page_url = "https://example.com/q/2"
    q.open_time = _OPEN
    q.scheduled_resolution_time = _RESOLVE
    return q


def _make_numeric_q() -> NumericQuestion:
    q = make_mock_numeric_question(id_of_question=3)
    q.open_time = _OPEN
    q.scheduled_resolution_time = _RESOLVE
    return q


AGG_BLOCK = "0.412 0.379 0.451"


class TestStackingPromptInjection:
    def test_binary_receives_aggregation(self):
        prompt = stacking_binary_prompt(
            _make_binary_q(), research="R", base_predictions=["m1"], aggregated_tool_output=AGG_BLOCK
        )
        assert AGG_BLOCK in prompt

    def test_multiple_choice_receives_aggregation(self):
        prompt = stacking_multiple_choice_prompt(
            _make_mc_q(), research="R", base_predictions=["m1"], aggregated_tool_output=AGG_BLOCK
        )
        assert AGG_BLOCK in prompt

    def test_numeric_receives_aggregation(self):
        prompt = stacking_numeric_prompt(
            _make_numeric_q(),
            research="R",
            base_predictions=["m1"],
            lower_bound_message="",
            upper_bound_message="",
            aggregated_tool_output=AGG_BLOCK,
        )
        assert AGG_BLOCK in prompt


def _make_binary_extract(value: float):
    async def _fake(*_args, **_kwargs) -> ExtractionOutcome[float]:
        await asyncio.sleep(0)
        return ExtractionOutcome(value=value, rung="block", block_present=True)

    return _fake


def _make_mc_extract(pol: PredictedOptionList):
    async def _fake(*_args, **_kwargs) -> ExtractionOutcome[McForecast]:
        await asyncio.sleep(0)
        return ExtractionOutcome(
            value=McForecast(pol, [o.probability for o in pol.predicted_options]), rung="block", block_present=True
        )

    return _fake


def _make_numeric_extract(percentiles: list[Percentile]):
    async def _fake(*_args, **_kwargs) -> ExtractionOutcome[list[Percentile]]:
        await asyncio.sleep(0)
        return ExtractionOutcome(value=percentiles, rung="block", block_present=True)

    return _fake


class TestRunStackingBinaryThreading:
    @pytest.mark.parametrize("aggregation", [None, "", AGG_BLOCK])
    def test_run_stacking_binary_passes_aggregated_output_into_prompt(self, monkeypatch, aggregation):
        captured_prompts: list[str] = []
        prompt_builder = MagicMock(wraps=stacking_binary_prompt)
        monkeypatch.setattr(stacking, "stacking_binary_prompt", prompt_builder)

        class FakeStackerLLM:
            model = "stacker"

            async def invoke(self, prompt: str) -> str:
                await asyncio.sleep(0)
                captured_prompts.append(prompt)
                return "reasoning... Probability: 42%"

        class FakeParserLLM:
            model = "parser"

        monkeypatch.setattr("metaculus_bot.stacking.extract_binary", _make_binary_extract(0.42))

        asyncio.run(
            stacking.run_stacking_binary(
                stacker_llm=FakeStackerLLM(),  # type: ignore[arg-type]
                parser_llm=FakeParserLLM(),  # type: ignore[arg-type]
                question=_make_binary_q(),
                research="R",
                base_texts=["m1"],
                aggregated_tool_output=aggregation,
            )
        )
        assert len(captured_prompts) == 1
        assert prompt_builder.call_args.kwargs["aggregated_tool_output"] == aggregation
        if aggregation:
            assert aggregation in captured_prompts[0]


class TestRunStackingMcThreading:
    @pytest.mark.parametrize("aggregation", [None, "", AGG_BLOCK])
    def test_run_stacking_mc_passes_aggregated_output_into_prompt(self, monkeypatch, aggregation):
        captured_prompts: list[str] = []
        prompt_builder = MagicMock(wraps=stacking_multiple_choice_prompt)
        monkeypatch.setattr(stacking, "stacking_multiple_choice_prompt", prompt_builder)

        class FakeStackerLLM:
            model = "stacker"

            async def invoke(self, prompt: str) -> str:
                await asyncio.sleep(0)
                captured_prompts.append(prompt)
                return "Option_A: 50%\nOption_B: 50%"

        class FakeParserLLM:
            model = "parser"

        mc_pol = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.5),
                PredictedOption(option_name="Blue", probability=0.5),
            ]
        )
        monkeypatch.setattr("metaculus_bot.stacking.extract_mc", _make_mc_extract(mc_pol))

        asyncio.run(
            stacking.run_stacking_mc(
                stacker_llm=FakeStackerLLM(),  # type: ignore[arg-type]
                parser_llm=FakeParserLLM(),  # type: ignore[arg-type]
                question=_make_mc_q(),
                research="R",
                base_texts=["m1"],
                aggregated_tool_output=aggregation,
            )
        )
        assert prompt_builder.call_args.kwargs["aggregated_tool_output"] == aggregation
        if aggregation:
            assert aggregation in captured_prompts[0]


class TestRunStackingNumericThreading:
    @pytest.mark.parametrize("aggregation", [None, "", AGG_BLOCK])
    def test_run_stacking_numeric_passes_aggregated_output_into_prompt(self, monkeypatch, aggregation):
        captured_prompts: list[str] = []
        prompt_builder = MagicMock(wraps=stacking_numeric_prompt)
        monkeypatch.setattr(stacking, "stacking_numeric_prompt", prompt_builder)

        class FakeStackerLLM:
            model = "stacker"

            async def invoke(self, prompt: str) -> str:
                await asyncio.sleep(0)
                captured_prompts.append(prompt)
                return "percentiles..."

        class FakeParserLLM:
            model = "parser"

        percentiles = [
            Percentile(percentile=0.025, value=1.0),
            Percentile(percentile=0.05, value=2.0),
            Percentile(percentile=0.1, value=3.0),
            Percentile(percentile=0.2, value=4.0),
            Percentile(percentile=0.4, value=5.0),
            Percentile(percentile=0.5, value=6.0),
            Percentile(percentile=0.6, value=7.0),
            Percentile(percentile=0.8, value=8.0),
            Percentile(percentile=0.9, value=9.0),
            Percentile(percentile=0.95, value=10.0),
            Percentile(percentile=0.975, value=11.0),
        ]
        monkeypatch.setattr("metaculus_bot.stacking.extract_numeric", _make_numeric_extract(percentiles))

        asyncio.run(
            stacking.run_stacking_numeric(
                stacker_llm=FakeStackerLLM(),  # type: ignore[arg-type]
                parser_llm=FakeParserLLM(),  # type: ignore[arg-type]
                question=_make_numeric_q(),
                research="R",
                base_texts=["m1"],
                lower_bound_message="",
                upper_bound_message="",
                aggregated_tool_output=aggregation,
            )
        )
        assert prompt_builder.call_args.kwargs["aggregated_tool_output"] == aggregation
        if aggregation:
            assert aggregation in captured_prompts[0]
