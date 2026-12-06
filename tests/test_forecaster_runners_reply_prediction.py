from __future__ import annotations

import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from forecasting_tools import BinaryQuestion, GeneralLlm, MultipleChoiceQuestion

from metaculus_bot import forecaster_runners as runners
from metaculus_bot.exceptions import UnitMismatchError
from metaculus_bot.forecaster_runners import run_binary_forecast
from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from tests.pipeline_test_helpers import make_real_numeric_question


@pytest.mark.asyncio
async def test_member_forecast_marker_includes_forecast_method(caplog: pytest.LogCaptureFixture) -> None:
    question = MagicMock(spec=BinaryQuestion)
    question.id_of_question = 1001
    question.page_url = "https://metaculus.com/questions/1001"
    forecaster = GeneralLlm(model="test-forecaster")
    parser = GeneralLlm(model="test-parser")
    reply = '```json\n{"question_type":"binary","posterior_prob":0.75}\n```'
    caplog.set_level(logging.INFO, logger="metaculus_bot.forecaster_runners")
    with (
        patch("metaculus_bot.forecaster_runners.binary_prompt", return_value="prompt"),
        patch.object(forecaster, "invoke", new=AsyncMock(return_value=reply)),
    ):
        await run_binary_forecast(question, "research", forecaster, parser)
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith("MEMBER_FORECAST:")]
    assert lines == [
        "MEMBER_FORECAST: question=1001 model=test-forecaster role=member qtype=binary raw=0.75 published=0.75 forecast_method=single_call"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("probability", [0.75, 1.0])
async def test_binary_runner_matches_reply_function(probability: float) -> None:
    question = MagicMock(spec=BinaryQuestion)
    question.id_of_question = 1001
    question.page_url = "https://metaculus.com/questions/1001"
    forecaster = GeneralLlm(model="test-forecaster")
    parser = GeneralLlm(model="test-parser")
    reply = f'```json\n{{"question_type":"binary","posterior_prob":{probability}}}\n```'
    with (
        patch("metaculus_bot.forecaster_runners.binary_prompt", return_value="prompt"),
        patch.object(forecaster, "invoke", new=AsyncMock(return_value=reply)),
    ):
        result = await runners.run_binary_forecast(question, "research", forecaster, parser)
        shared = await runners.binary_prediction_from_reply(question, reply, parser, model_name=forecaster.model)
    assert result.prediction_value == shared.prediction


@pytest.mark.asyncio
async def test_mc_runner_matches_reply_function() -> None:
    question = MagicMock(spec=MultipleChoiceQuestion)
    question.id_of_question = 2001
    question.page_url = "https://metaculus.com/questions/2001"
    question.options = ["A", "B"]
    forecaster = GeneralLlm(model="test-forecaster")
    parser = GeneralLlm(model="test-parser")
    reply = '```json\n{"question_type":"multiple_choice","option_probs":{"A":1.0,"B":0.0}}\n```'
    with (
        patch("metaculus_bot.forecaster_runners.multiple_choice_prompt", return_value="prompt"),
        patch.object(forecaster, "invoke", new=AsyncMock(return_value=reply)),
    ):
        result = await runners.run_mc_forecast(question, "research", forecaster, parser)
        shared = await runners.mc_prediction_from_reply(question, reply, parser, model_name=forecaster.model)
    assert result.prediction_value == shared.prediction


@pytest.mark.asyncio
async def test_numeric_runner_matches_reply_function() -> None:
    question = make_real_numeric_question(upper_bound=1000)
    forecaster = GeneralLlm(model="test-forecaster")
    parser = GeneralLlm(model="test-parser")
    values = {str(p): float(50 + i * 60) for i, p in enumerate(STANDARD_PERCENTILES)}
    reply = (
        "```json\n"
        + json.dumps({"question_type": "numeric", "declared_percentiles": values, "outcome_type": "continuous"})
        + "\n```"
    )
    with (
        patch("metaculus_bot.forecaster_runners.numeric_prompt", return_value="prompt"),
        patch.object(forecaster, "invoke", new=AsyncMock(return_value=reply)),
    ):
        result, _ = await runners.run_numeric_forecast(question, "research", forecaster, parser)
        shared = await runners.numeric_prediction_from_reply(question, reply, parser, model_name=forecaster.model)
        assert result.prediction_value.get_cdf() == shared.prediction.get_cdf()
    tiny_values = {str(p): 0.001 + i * 0.00001 for i, p in enumerate(STANDARD_PERCENTILES)}
    mismatched_reply = (
        "```json\n"
        + json.dumps({"question_type": "numeric", "declared_percentiles": tiny_values, "outcome_type": "continuous"})
        + "\n```"
    )
    with (
        patch("metaculus_bot.forecaster_runners.numeric_prompt", return_value="prompt"),
        patch.object(forecaster, "invoke", new=AsyncMock(return_value=mismatched_reply)),
    ):
        with pytest.raises(UnitMismatchError):
            await runners.run_numeric_forecast(question, "research", forecaster, parser)
        with pytest.raises(UnitMismatchError):
            await runners.numeric_prediction_from_reply(question, mismatched_reply, parser, model_name=forecaster.model)
