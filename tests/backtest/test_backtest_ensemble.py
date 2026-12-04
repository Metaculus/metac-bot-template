"""Saved forecasts aggregate and score using the shared ensemble functions."""

from pathlib import Path

import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion

from metaculus_bot.backtest.ensemble import mean_forecast, median_forecast, score_forecast
from metaculus_bot.backtest.manifest import bench_resolution, load_manifest, rebuild_question
from metaculus_bot.scoring_common import binary_log_score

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
        resolution = bench_resolution(entry, question)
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
