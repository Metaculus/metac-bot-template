"""Forecast analysis uses question-level draws and explicit member identities."""

from pathlib import Path

import pytest

from metaculus_bot.backtest.analysis.correlations import correlations, filter_members
from metaculus_bot.backtest.analysis.data import load_runs
from metaculus_bot.backtest.run_dir import CallRow


def row(qid: int, model: str, draw: int, forecast: float | list[float], arm: str = "production_prompt") -> CallRow:
    return CallRow(
        qid, "binary" if isinstance(forecast, float) else "discrete", arm, model, draw, "scored", "", forecast=forecast
    )


class TestCorrelations:
    def test_binary_draws_are_averaged_before_correlating(self) -> None:
        rows = [row(1, "a", 1, 0.1), row(1, "a", 2, 0.3), row(2, "a", 1, 0.8), row(1, "b", 1, 0.9), row(2, "b", 1, 0.3)]
        result = correlations(rows)
        pair = result[(("production_prompt", "a"), ("production_prompt", "b"))]
        assert pair["binary_questions"] == 2
        assert pair["pearson"] == pytest.approx(-1)
        assert pair["spearman"] == pytest.approx(-1)

    def test_discrete_components_and_arms_remain_distinct(self) -> None:
        rows = [row(1, "a", 1, [0.1, 0.4, 0.9]), row(1, "a", 1, [0.2, 0.6, 0.8], "other")]
        pair = correlations(rows)[(("other", "a"), ("production_prompt", "a"))]
        assert pair["component_questions"] == 1
        assert 0 < pair["component_pearson"] <= 1

    def test_filters_report_unmatched_tokens(self) -> None:
        selected, unmatched = filter_members([("x", "Alpha"), ("x", "Beta")], ["ALP", "missing"], ["beta"])
        assert selected == [("x", "Alpha")]
        assert unmatched == ["missing"]


class TestRunLoading:
    def test_overlapping_run_directories_are_rejected(self, tmp_path: Path) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main"
        (tmp_path / "manifest.json").write_text((path / "manifest.json").read_text())
        with pytest.raises(ValueError, match="more than one"):
            load_runs([tmp_path, tmp_path])
