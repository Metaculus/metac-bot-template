"""Production replay uses the configured roster and aggregation."""

from pathlib import Path
from typing import cast

import pytest
from forecasting_tools import BinaryQuestion, GeneralLlm, PredictedOptionList
from forecasting_tools.data_models.forecast_report import ForecastReport

from metaculus_bot.backtest.ensemble import production_forecast
from metaculus_bot.backtest.experiments.production import PRODUCTION
from metaculus_bot.backtest.models import production_roster_models
from metaculus_bot.backtest.reply_scoring import score_reply
from metaculus_bot.backtest.run_dir import CallRow, append_row, load_rows
from metaculus_bot.llm_configs import FORECASTER_LLMS, PARSER_LLM
from tests import test_offline_e2e_forecast as offline
from tests.backtest.backtest_fakes import _question


def test_production_experiment_uses_roster() -> None:
    assert PRODUCTION.default_models == tuple(model.label for model in production_roster_models())
    assert PRODUCTION.ensemble_method == "production"
    assert PRODUCTION.arms[0].draws == 1


def test_production_forecast_from_rows_reloaded_from_disk(tmp_path: Path) -> None:
    question = cast(BinaryQuestion, _question(101, 201, "binary", "Question"))
    rows = [
        CallRow(101, "binary", "production_prompt", f"model-{i}", 1, "scored", "hash", forecast=value)
        for i, value in enumerate((0.2, 0.4, 0.9))
    ]
    for row in rows:
        append_row(tmp_path / "calls.jsonl", row)
    loaded = load_rows(tmp_path / "calls.jsonl")
    parser = cast(GeneralLlm, None)
    assert production_forecast(
        question,
        [cast(float, row.forecast) for row in loaded],
        [row.discrete_vote for row in loaded],
        parser_llm=parser,
    ) == pytest.approx(production_forecast(question, [0.2, 0.4, 0.9], [None] * 3, parser_llm=parser))


@pytest.mark.asyncio
@pytest.mark.e2e
@pytest.mark.parametrize(
    ("question_factory", "reply", "resolution"),
    [
        (offline._binary_question, offline._CANNED_BINARY, False),
        (offline._mc_question, offline._CANNED_MC, "Option A"),
        (offline._numeric_question, offline._CANNED_NUMERIC, 4.5),
    ],
)
async def test_production_forecast_matches_pipeline_publish(monkeypatch, question_factory, reply, resolution) -> None:
    offline._install_env(monkeypatch)
    offline._install_llm_router(monkeypatch)
    offline._install_provider_stubs(monkeypatch)
    question = question_factory()
    report = (await offline._make_bot().forecast_questions([question]))[0]
    assert isinstance(report, ForecastReport)
    member = await score_reply(question, resolution, reply, PARSER_LLM, model_name="test", resolve_discrete_vote=True)
    forecast = member.cdf if member.cdf is not None else member.forecast
    replay = production_forecast(
        question,
        [forecast] * len(FORECASTER_LLMS),
        [member.discrete_vote] * len(FORECASTER_LLMS),
        parser_llm=PARSER_LLM,
    )
    if isinstance(report.prediction, float):
        expected = report.prediction
    elif isinstance(report.prediction, PredictedOptionList):
        expected = [option.probability for option in report.prediction.predicted_options]
    else:
        expected = [point.percentile for point in report.prediction.get_cdf()]
    assert replay == pytest.approx(expected)
