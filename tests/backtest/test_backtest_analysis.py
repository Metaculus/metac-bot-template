"""Forecast analysis uses question-level draws and explicit member identities."""

from dataclasses import replace
from pathlib import Path

import pytest

from metaculus_bot.backtest.analysis.correlations import correlations, filter_members
from metaculus_bot.backtest.analysis.data import AnalysisRun, load_runs
from metaculus_bot.backtest.analysis.ensembles import evaluate
from metaculus_bot.backtest.analysis.report import analyze
from metaculus_bot.backtest.analysis.summary import member_summary
from metaculus_bot.backtest.ensemble import score_forecast
from metaculus_bot.backtest.manifest import load_manifest, manifest_resolution, rebuild_question
from metaculus_bot.backtest.reply_scoring import score_published
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.scoring_common import baseline_to_peer_factor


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
        component = pair["component_pearson"]
        assert component is not None
        assert 0 < component <= 1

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


class TestEnsemble:
    def test_uses_only_shared_draws_and_scores_each_before_averaging(self) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        entry = next(item for item in load_manifest(path).questions if item.qtype == "binary")
        entries = {entry.question_id: entry}
        rows = [
            row(entry.question_id, "a", 1, 0.2),
            row(entry.question_id, "a", 2, 0.9),
            row(entry.question_id, "b", 1, 0.6),
        ]
        result = evaluate(entries, rows, [("production_prompt", "a"), ("production_prompt", "b")])
        question = rebuild_question(entry)
        score = score_forecast(question, manifest_resolution(entry, question), 0.4)
        assert result["questions"] == 1
        assert result["draws"] == 1
        assert entry.production_spot_peer_score is not None
        assert result["mean"] == pytest.approx(
            entry.production_spot_peer_score
            + (score - score_published(entry.production_forecast, question, manifest_resolution(entry, question)))
            * baseline_to_peer_factor("binary", n_options=entry.n_options)
        )


class TestMemberSummary:
    def test_counts_missing_and_failed_planned_draws(self) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        manifest = load_manifest(path)
        entry = next(item for item in manifest.questions if item.qtype == "binary")
        manifest = replace(manifest, questions=[entry])
        good = row(entry.question_id, "a", 1, 0.2)
        good.score = score_forecast(rebuild_question(entry), manifest_resolution(entry, rebuild_question(entry)), 0.2)
        good.cost_usd = 0.4
        bad = row(entry.question_id, "a", 2, 0.5)
        bad.status = "api_error"
        bad.cost_usd = 0.0
        run = AnalysisRun(
            path.parent, manifest, [good, bad], {"arms": {"production_prompt": {"draws": 3, "models": {"a": {}}}}}
        )
        result = member_summary([run], ("production_prompt", "a"))
        assert result["planned"] == 3
        assert result["scored"] == 1
        assert result["coverage"] == pytest.approx(1 / 3)
        assert result["statuses"] == {"scored": 1, "api_error": 1, "missing": 1}
        assert result["mean_cost_per_question"] == pytest.approx(0.4)


class TestAnalysisReport:
    def test_report_selects_default_arm_and_ranks_ensemble(self) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        manifest = load_manifest(path)
        entry = next(item for item in manifest.questions if item.qtype == "binary")
        manifest = replace(manifest, questions=[entry])
        question = rebuild_question(entry)
        rows = [row(entry.question_id, "a", 1, 0.2), row(entry.question_id, "b", 1, 0.6)]
        for item in rows:
            assert isinstance(item.forecast, float)
            item.score = score_forecast(question, manifest_resolution(entry, question), item.forecast)
            item.cost_usd = 0.2
        meta = {"arms": {"production_prompt": {"draws": 1, "models": {"a": {}, "b": {}}}}}
        result = analyze([AnalysisRun(path.parent, manifest, rows, meta)], min_size=2, max_size=2)
        assert len(result["members"]) == 2
        assert result["ensembles"][0]["members"] == [("production_prompt", "a"), ("production_prompt", "b")]
        assert result["ensembles"][0]["questions"] == 1
        assert len(result["leave_one_out"]) == 2


class TestMissingData:
    def test_unknown_cost_is_not_reported_as_free(self) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        manifest = load_manifest(path)
        entry = next(item for item in manifest.questions if item.qtype == "binary")
        manifest = replace(manifest, questions=[entry])
        forecast = row(entry.question_id, "a", 1, 0.2)
        forecast.score = score_forecast(
            rebuild_question(entry), manifest_resolution(entry, rebuild_question(entry)), 0.2
        )
        metadata = {"arms": {"production_prompt": {"draws": 1, "models": {"a": {}}}}}
        run = AnalysisRun(path.parent, manifest, [forecast], metadata)
        assert member_summary([run], ("production_prompt", "a"))["mean_cost_per_question"] is None
        assert not analyze([run], max_cost=1)["ensembles"]

    def test_undefined_component_correlation_is_counted_separately(self) -> None:
        rows = [row(1, "a", 1, [0.5, 0.5]), row(1, "b", 1, [0.1, 0.9])]
        pair = correlations(rows)[(("production_prompt", "a"), ("production_prompt", "b"))]
        assert pair["component_questions"] == 1
        assert pair["component_pearson_questions"] == 0
        assert pair["component_pearson"] is None


class TestMixedCorrelation:
    def test_mixed_correlation_averages_questions_including_binary(self) -> None:
        rows = [row(1, "a", 1, 0.3), row(1, "b", 1, 0.3), row(2, "a", 1, [0.1, 0.9]), row(2, "b", 1, [0.9, 0.1])]
        pair = correlations(rows)[(("production_prompt", "a"), ("production_prompt", "b"))]
        assert pair["mixed_questions"] == 2
        assert pair["mixed_pearson"] == pytest.approx(0.0)
