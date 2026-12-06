"""Saved forecasts aggregate and score using the shared ensemble functions."""

from pathlib import Path

import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericDistribution, NumericQuestion

from metaculus_bot.aggregation_pipeline import AggregationPipeline
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.backtest.ensemble import (
    distribution_from_cdf,
    mean_forecast,
    median_forecast,
    production_forecast,
    score_forecast,
)
from metaculus_bot.backtest.manifest import load_manifest, manifest_resolution, rebuild_question
from metaculus_bot.llm_configs import PARSER_LLM
from metaculus_bot.numeric.out_of_range_floor import floor_published_tails
from metaculus_bot.scoring_common import binary_log_score
from tests.test_discrete_snap import _make_question, _make_smooth_cdf

FIXTURES = Path(__file__).parents[1] / "fixtures" / "backtest_legacy"


@pytest.fixture
def questions():
    manifest = load_manifest(FIXTURES / "cross_pollination_main" / "manifest.json")
    return [(entry, rebuild_question(entry)) for entry in manifest.questions]


class TestEnsemble:
    def test_binary_mean_median_and_score(self, questions) -> None:
        entry, question = next((entry, q) for entry, q in questions if isinstance(q, BinaryQuestion))
        assert mean_forecast(question, [0.2, 0.3, 0.7]) == pytest.approx(0.4)
        assert median_forecast(question, [0.2, 0.3, 0.7]) == pytest.approx(0.3)
        resolution = manifest_resolution(entry, question)
        assert isinstance(resolution, bool)
        assert score_forecast(question, resolution, 0.3) == pytest.approx(binary_log_score(0.3, resolution))

    def test_vector_mean_for_multiple_choice_and_numeric(self, questions) -> None:
        for cls in (MultipleChoiceQuestion, NumericQuestion):
            _, question = next((entry, q) for entry, q in questions if isinstance(q, cls))
            assert mean_forecast(question, [[0.2, 0.8], [0.4, 0.6]]) == pytest.approx([0.3, 0.7])

    def test_rejects_empty_panel_and_mismatched_vectors(self, questions) -> None:
        _, question = questions[0]
        with pytest.raises(ValueError, match="empty panel"):
            mean_forecast(question, [])
        with pytest.raises(ValueError, match="equal lengths"):
            mean_forecast(question, [[0.2], [0.3, 0.7]])


def test_production_forecast_floors_single_binary_survivor(questions) -> None:
    _, question = next((entry, q) for entry, q in questions if isinstance(q, BinaryQuestion))
    pipeline = AggregationPipeline(AggregationStrategy.CONDITIONAL_STACKING, None, PARSER_LLM)
    pipeline.register_expected_base_combine(question)
    assert question.id_of_question is not None
    pipeline.skip_reasons[question.id_of_question] = "single_forecaster"
    assert production_forecast(question, [0.99], [None], parser_llm=PARSER_LLM) == pipeline.base_combine(
        [0.99], question
    )


def test_production_forecast_snaps_when_majority_votes_discrete() -> None:
    question = _make_question()
    cdf = _make_smooth_cdf(0.0, 10.0, center=5.0, spread=2.0)
    pipeline = AggregationPipeline(AggregationStrategy.CONDITIONAL_STACKING, None, PARSER_LLM)
    assert question.id_of_question is not None
    pipeline.discrete_integer_votes[question.id_of_question] = [True, True, False]
    pipeline.register_expected_base_combine(question)
    aggregate = pipeline.base_combine([distribution_from_cdf(cdf, question)] * 3, question)
    assert isinstance(aggregate, NumericDistribution)
    expected = floor_published_tails(aggregate, question).distribution.get_cdf()
    replay = production_forecast(question, [cdf] * 3, [True, True, False], parser_llm=PARSER_LLM)
    assert replay == pytest.approx([p.percentile for p in expected])
    assert replay != pytest.approx(production_forecast(question, [cdf] * 3, [False] * 3, parser_llm=PARSER_LLM))


def test_production_forecast_ignores_unreadable_votes() -> None:
    question = _make_question()
    cdf = _make_smooth_cdf(0.0, 10.0, center=5.0, spread=2.0)
    with_missing = production_forecast(question, [cdf] * 3, [True, None, None], parser_llm=PARSER_LLM)
    without_missing = production_forecast(question, [cdf] * 3, [True], parser_llm=PARSER_LLM)
    assert with_missing == pytest.approx(without_missing)
