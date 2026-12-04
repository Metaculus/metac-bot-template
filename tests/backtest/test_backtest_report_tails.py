import pytest

from metaculus_bot.backtest.report import _render_tails, _tail_metrics


def test_tail_metrics_count_extreme_scores_and_cluster_bootstrap() -> None:
    questions = [
        {"question_id": 1, "qtype": "binary", "reference_draw_scores": {1: -60.0, 2: 0.0}, "treatment": -100.0},
        {"question_id": 2, "qtype": "numeric", "reference_draw_scores": {1: 0.0, 2: 50.0}, "treatment": 50.0},
    ]
    paired = [
        {"unit_id": "1", "cluster_id": "event-a"},
        {"unit_id": "2", "cluster_id": "event-b"},
    ]
    tails = _tail_metrics(questions, paired, seed=10, resamples=100)
    assert tails["catastrophic_forecast_rate"]["reference"]["below_-30"]["count"] == 1
    assert tails["catastrophic_forecast_rate"]["treatment"]["above_30"]["count"] == 1
    assert tails["large_swing_rate"]["treatment_minus_reference_draw_1"]["below_-30"]["count"] == 1
    assert tails["large_swing_rate"]["reference_draw_2_minus_draw_1"]["above_30"]["count"] == 2
    assert tails["large_swing_rate"]["difference_from_reference"]["below_-30"]["rate_difference"] == pytest.approx(0.5)


def test_report_summary_includes_tail_section() -> None:
    tails = _tail_metrics([], [], seed=1)
    assert "## Tail behaviour" in _render_tails({"pooled": tails})
