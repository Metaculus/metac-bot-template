"""Forecast analysis uses question-level draws and explicit member identities."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from metaculus_bot.backtest.analysis.correlations import correlations, filter_members
from metaculus_bot.backtest.analysis.data import AnalysisRun, load_runs
from metaculus_bot.backtest.analysis.ensembles import evaluate
from metaculus_bot.backtest.analysis.report import analyze
from metaculus_bot.backtest.analysis.summary import member_summary
from metaculus_bot.backtest.cli import main
from metaculus_bot.backtest.ensemble import score_forecast
from metaculus_bot.backtest.manifest import load_manifest, manifest_resolution, rebuild_question
from metaculus_bot.backtest.reply_scoring import score_published
from metaculus_bot.backtest.run_dir import CallRow, append_row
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

    def test_multiple_choice_components_and_arms_remain_distinct(self) -> None:
        rows = [row(1, "a", 1, [0.1, 0.4, 0.9]), row(1, "a", 1, [0.2, 0.6, 0.8], "other")]
        for item in rows:
            item.qtype = "multiple_choice"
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
        assert result["per_type"]["binary"]["questions"] == 1
        assert result["per_type"]["binary"]["mean"] == result["mean"]
        assert result["per_type"]["binary"]["median"] == result["median"]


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
        matrix = result["correlation_matrices"]
        assert matrix["members"] == [("production_prompt", "a"), ("production_prompt", "b")]
        assert matrix["binary_questions"] == [[1, 1], [1, 1]]
        assert matrix["pearson"] == [[None, None], [None, None]]
        assert result["ensembles"][0]["members"] == [("production_prompt", "a"), ("production_prompt", "b")]
        assert result["ensembles"][0]["questions"] == 1
        assert len(result["leave_one_out"]) == 2
        removed_a = next(item for item in result["leave_one_out"] if item["removed"] == ("production_prompt", "a"))
        assert removed_a["paired_questions"] == 1
        assert removed_a["change"] == pytest.approx(removed_a["production"] - result["all_members"]["production"])

    def test_candidate_scores_only_draws_shared_by_the_full_panel(self) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        manifest = load_manifest(path)
        entry = next(item for item in manifest.questions if item.qtype == "binary")
        rows = [row(entry.question_id, "a", 1, 0.2), row(entry.question_id, "a", 2, 0.99)]
        rows.append(row(entry.question_id, "b", 1, 0.6))
        question = rebuild_question(entry)
        for item in rows:
            assert isinstance(item.forecast, float)
            item.score = score_forecast(question, manifest_resolution(entry, question), item.forecast)
            item.cost_usd = 0.1
        metadata = {"arms": {"production_prompt": {"draws": 2, "models": {"a": {}, "b": {}}}}}

        result = analyze(
            [AnalysisRun(path.parent, replace(manifest, questions=[entry]), rows, metadata)], min_size=1, max_size=1
        )

        candidate = next(item for item in result["ensembles"] if item["members"] == [("production_prompt", "a")])
        expected = evaluate({entry.question_id: entry}, [rows[0]], [("production_prompt", "a")])
        assert candidate["draws"] == expected["draws"] == 1
        assert candidate["production"] == pytest.approx(expected["production"])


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
        for item in rows:
            item.qtype = "multiple_choice"
        pair = correlations(rows)[(("production_prompt", "a"), ("production_prompt", "b"))]
        assert pair["component_questions"] == 1
        assert pair["component_pearson_questions"] == 0
        assert pair["component_pearson"] is None


class TestCostCoverage:
    def test_cost_is_averaged_over_questions_with_calls(self) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        manifest = load_manifest(path)
        entries = [item for item in manifest.questions if item.qtype == "binary"]
        manifest = replace(manifest, questions=entries)
        entry = entries[0]
        forecast = row(entry.question_id, "a", 1, 0.2)
        question = rebuild_question(entry)
        forecast.score = score_forecast(question, manifest_resolution(entry, question), 0.2)
        forecast.cost_usd = 0.4
        metadata = {"arms": {"production_prompt": {"draws": 1, "models": {"a": {}}}}}
        result = member_summary([AnalysisRun(path.parent, manifest, [forecast], metadata)], ("production_prompt", "a"))
        assert result["mean_cost_per_question"] == pytest.approx(0.4)


class TestAnalysisCommand:
    def test_json_output_uses_latest_scored_row(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        (tmp_path / "manifest.json").write_text(fixture.read_text())
        (tmp_path / "run.json").write_text(
            json.dumps({"arms": {"production_prompt": {"draws": 1, "models": {"a": {}}}}})
        )
        entry = next(item for item in load_manifest(fixture).questions if item.qtype == "binary")
        first = row(entry.question_id, "a", 1, 0.2)
        first.status = "reply_received"
        append_row(tmp_path / "calls.jsonl", first)
        question = rebuild_question(entry)
        first.status = "scored"
        first.score = score_forecast(question, manifest_resolution(entry, question), 0.2)
        first.cost_usd = 0.4
        append_row(tmp_path / "calls.jsonl", first)
        output = tmp_path / "analysis.json"
        assert main(["analyze", "--run-dir", str(tmp_path), "--json-output", str(output)]) == 0
        result = json.loads(output.read_text())
        assert result["members"][0]["scored"] == 1
        assert result["members"][0]["statuses"]["scored"] == 1
        assert result["all_members"]["questions"] == 1
        assert "Spot-peer" in capsys.readouterr().out


class TestMissingMember:
    def test_member_without_scored_rows_does_not_break_ensemble_search(self) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        manifest = load_manifest(path)
        entry = next(item for item in manifest.questions if item.qtype == "binary")
        question = rebuild_question(entry)
        observed = row(entry.question_id, "a", 1, 0.2)
        observed.score = score_forecast(question, manifest_resolution(entry, question), 0.2)
        observed.cost_usd = 0.1
        failed = row(entry.question_id, "b", 1, 0.5)
        failed.status = "api_error"
        failed.cost_usd = 0.0
        meta = {"arms": {"production_prompt": {"draws": 1, "models": {"a": {}, "b": {}}}}}
        result = analyze([AnalysisRun(path.parent, replace(manifest, questions=[entry]), [observed, failed], meta)])
        assert len(result["members"]) == 2
        assert result["all_members"]["questions"] == 0
        assert next(item for item in result["members"] if item["model"] == "b")["statuses"]["api_error"] == 1


class TestLeaveOneOutDraws:
    def test_effect_uses_draws_shared_with_full_ensemble(self) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        manifest = load_manifest(path)
        entry = next(item for item in manifest.questions if item.qtype == "binary")
        question = rebuild_question(entry)
        rows = [
            row(entry.question_id, "a", 1, 0.2),
            row(entry.question_id, "a", 2, 0.95),
            row(entry.question_id, "b", 1, 0.6),
        ]
        for item in rows:
            assert isinstance(item.forecast, float)
            item.score = score_forecast(question, manifest_resolution(entry, question), item.forecast)
            item.cost_usd = 0.1
        meta = {"arms": {"production_prompt": {"draws": 2, "models": {"a": {}, "b": {}}}}}
        result = analyze([AnalysisRun(path.parent, replace(manifest, questions=[entry]), rows, meta)])
        dropped = next(item for item in result["leave_one_out"] if item["removed"] == ("production_prompt", "b"))
        expected = evaluate({entry.question_id: entry}, [rows[0]], [("production_prompt", "a")])
        assert dropped["change"] == pytest.approx(expected["production"] - result["all_members"]["production"])
        assert dropped["paired_draws"] == 1


class TestScoredRowValidation:
    def test_scored_row_without_forecast_fails_analysis(self) -> None:
        path = Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        manifest = load_manifest(path)
        entry = next(item for item in manifest.questions if item.qtype == "binary")
        invalid = row(entry.question_id, "a", 1, 0.2)
        invalid.forecast = None
        invalid.score = 0.1
        invalid.cost_usd = 0.1
        meta = {"arms": {"production_prompt": {"draws": 1, "models": {"a": {}}}}}
        with pytest.raises(ValueError, match="score and forecast"):
            analyze([AnalysisRun(path.parent, replace(manifest, questions=[entry]), [invalid], meta)])


class TestForecastOnlyCorrelation:
    def test_forecasts_without_scores_contribute_to_correlations(self) -> None:
        rows = [row(1, "a", 1, 0.1), row(2, "a", 1, 0.8), row(1, "b", 1, 0.2), row(2, "b", 1, 0.7)]
        for item in rows:
            item.status = "forecast_only"
        pair = correlations(rows)[(("production_prompt", "a"), ("production_prompt", "b"))]
        assert pair["binary_questions"] == 2
        assert pair["pearson"] == pytest.approx(1)
        assert "mixed_pearson" not in pair

    def test_numeric_and_discrete_cdfs_use_cross_question_median_correlations(self) -> None:
        rows = [
            row(1, "a", 1, [0.0, 0.6, 0.7, 0.8, 1.0]),
            row(1, "b", 1, [0.0, 0.1, 0.2, 0.7, 1.0]),
            row(2, "a", 1, [0.0, 0.1, 0.2, 0.7, 1.0]),
            row(2, "b", 1, [0.0, 0.6, 0.7, 0.8, 1.0]),
        ]
        rows[0].qtype = rows[1].qtype = "numeric"
        pair = correlations(rows)[(("production_prompt", "a"), ("production_prompt", "b"))]

        assert pair["component_questions"] == 0
        assert pair["component_pearson"] is None
        assert pair["numeric_questions"] == 2
        assert pair["numeric_pearson"] == pytest.approx(-1)
        assert pair["numeric_spearman"] == pytest.approx(-1)
