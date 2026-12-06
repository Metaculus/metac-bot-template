from pathlib import Path

import pytest

from metaculus_bot.backtest.manifest import load_manifest
from metaculus_bot.backtest.metrics import _question_result, _tail_metrics
from metaculus_bot.backtest.report_render import _render_tails
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.scoring_common import baseline_to_peer_factor


def test_tail_metrics_count_extreme_scores_and_cluster_bootstrap() -> None:
    questions = [
        {
            "question_id": 1,
            "qtype": "binary",
            "reference_draw_scores": {1: -60.0, 2: 0.0},
            "treatment_draw_scores": {1: -100.0},
            "treatment": -100.0,
        },
        {
            "question_id": 2,
            "qtype": "numeric",
            "reference_draw_scores": {1: 0.0, 2: 50.0},
            "treatment_draw_scores": {1: 50.0},
            "treatment": 50.0,
        },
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


class TestTreatmentDrawTails:
    def test_tail_rates_use_each_treatment_draw_and_first_draw_for_swing(self) -> None:
        questions = [
            {
                "question_id": 1,
                "cluster_id": "event-a",
                "qtype": "binary",
                "reference_draw_scores": {1: -20.0, 2: 10.0},
                "treatment": 0.0,
                "treatment_draw_scores": {1: 60.0, 2: -60.0},
            }
        ]
        paired = [{"unit_id": "1", "cluster_id": "event-a"}]

        tails = _tail_metrics(questions, paired, seed=10, resamples=10)

        assert tails["catastrophic_forecast_rate"]["treatment"]["above_30"]["count"] == 1
        assert tails["catastrophic_forecast_rate"]["treatment"]["below_-30"]["count"] == 1
        assert tails["catastrophic_forecast_rate"]["treatment"]["above_30"]["n"] == 2
        assert tails["large_swing_rate"]["treatment_minus_reference_draw_1"]["above_50"]["count"] == 1

    def test_question_scores_keep_every_treatment_draw_for_tail_metrics(self) -> None:
        manifest_path = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entry = next(question for question in load_manifest(manifest_path).questions if question.qtype == "binary")
        peer_factor = baseline_to_peer_factor(entry.qtype, n_options=entry.n_options)

        def row(draw: int, arm: str, peer_score: float, probability: float) -> CallRow:
            return CallRow(
                question_id=entry.question_id,
                qtype=entry.qtype,
                arm=arm,
                model="haiku",
                draw=draw,
                status="scored",
                prompt_sha256="digest",
                score=peer_score / peer_factor,
                forecast=probability,
            )

        reference = {1: row(1, "reference", -20.0, 0.4), 2: row(2, "reference", 10.0, 0.5)}
        treatment = {1: row(1, "treatment", 60.0, 0.6), 2: row(2, "treatment", -60.0, 0.3)}
        question, paired, _ = _question_result(entry, reference, treatment)
        assert paired is not None

        tails = _tail_metrics([question], [paired], seed=10, resamples=10)

        assert question["treatment_draw_scores"][1] == pytest.approx(60.0)
        assert question["treatment_draw_scores"][2] == pytest.approx(-60.0)
        assert tails["catastrophic_forecast_rate"]["treatment"]["above_30"]["count"] == 1
        assert tails["catastrophic_forecast_rate"]["treatment"]["below_-30"]["count"] == 1
        assert tails["large_swing_rate"]["treatment_minus_reference_draw_1"]["above_50"]["count"] == 1
