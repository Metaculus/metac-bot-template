"""Behavior of the shared report on saved rows."""

from dataclasses import replace
from pathlib import Path

import pytest

from metaculus_bot.backtest.ensemble import score_forecast
from metaculus_bot.backtest.manifest import load_manifest, manifest_resolution, rebuild_question
from metaculus_bot.backtest.metrics import _question_result
from metaculus_bot.backtest.model_call import EMPTY_REPLY_ERROR
from metaculus_bot.backtest.reply_scoring import STATUS_API_ERROR, score_published
from metaculus_bot.backtest.report import (
    ReportInputs,
    RunData,
    _ensemble_row,
    _selected_runs,
    build_results,
    first_rows,
    run_analysis,
)
from metaculus_bot.backtest.report_render import render_markdown
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.scoring_common import baseline_to_peer_factor

FIXTURES = Path(__file__).parents[1] / "fixtures" / "backtest_legacy"


@pytest.fixture
def run_data() -> RunData:
    manifest = load_manifest(FIXTURES / "cross_pollination_main" / "manifest.json")
    return RunData("fixture", manifest, [])


@pytest.fixture
def inputs(run_data: RunData, tmp_path: Path) -> ReportInputs:
    return ReportInputs([run_data], "treatment", "reference", ("haiku",), None, "mean", None, 10, 10, 1, 0, tmp_path)


def saved_row(question_id: int, qtype: str, draw: int, score: float) -> CallRow:
    return CallRow(question_id, qtype, "reference", "haiku", draw, "scored", "digest", score=score, forecast=0.5)


class TestReport:
    def test_refuses_overlapping_question_ids(self, inputs: ReportInputs) -> None:
        with pytest.raises(ValueError, match="more than one batch"):
            _selected_runs(replace(inputs, runs=inputs.runs * 2))

    def test_draw_reduction_and_unpaired(self, run_data: RunData) -> None:
        entry = next(q for q in run_data.manifest.questions if q.qtype == "binary")
        reference = {
            i: saved_row(entry.question_id, entry.qtype, i, score) for i, score in enumerate([1.0, 2.0, 3.0], 1)
        }
        treatment = {
            i: saved_row(entry.question_id, entry.qtype, i, score) for i, score in enumerate([4.0, 5.0, 6.0], 1)
        }
        factor = baseline_to_peer_factor(entry.qtype, n_options=entry.n_options)
        _, paired, excluded = _question_result(entry, reference, treatment)
        assert paired is not None
        assert paired["difference"] == pytest.approx(3 * factor)
        assert excluded is None
        _, paired, excluded = _question_result(entry, reference, {})
        assert paired is None
        assert excluded is not None

    def test_level_adds_difference_to_published_peer_score(self, inputs: ReportInputs) -> None:
        entry = next(q for q in inputs.runs[0].manifest.questions if q.qtype == "binary")
        entry = replace(entry, production_forecast={"prob_yes": 0.5}, production_spot_peer_score=12.0)
        question = rebuild_question(entry)
        score = score_published(entry.production_forecast, question, manifest_resolution(entry, question))
        factor = baseline_to_peer_factor(entry.qtype, n_options=entry.n_options)
        row = saved_row(entry.question_id, entry.qtype, 1, score + 3 / factor)
        manifest = replace(inputs.runs[0].manifest, questions=[entry])
        result = build_results(replace(inputs, runs=[RunData("single", manifest, [row])], treatment_arm=None))
        assert result["by_model"]["haiku"]["mean_peer_points"] == pytest.approx(15.0)

    def test_level_with_production_method_excludes_missing_published_score(self, inputs: ReportInputs) -> None:
        entries = [q for q in inputs.runs[0].manifest.questions if q.qtype == "binary"]
        first = replace(entries[0], production_forecast={"prob_yes": 0.5}, production_spot_peer_score=12.0)
        second = replace(entries[1], production_spot_peer_score=None)
        question = rebuild_question(first)
        score = score_published(first.production_forecast, question, manifest_resolution(first, question))
        rows = [
            saved_row(first.question_id, first.qtype, 1, score),
            saved_row(second.question_id, second.qtype, 1, 0.0),
        ]
        manifest = replace(inputs.runs[0].manifest, questions=[first, second])
        result = build_results(
            replace(inputs, runs=[RunData("single", manifest, rows)], treatment_arm=None, ensemble_method="production")
        )
        assert result["by_model"]["haiku"]["mean_peer_points"] == pytest.approx(12.0)
        assert result["by_model"]["haiku"]["excluded"] == [second.question_id]

    def test_two_reference_draws_against_one_treatment(self, run_data: RunData) -> None:
        entry = next(q for q in run_data.manifest.questions if q.qtype == "binary")
        reference = {
            1: saved_row(entry.question_id, entry.qtype, 1, 1.0),
            2: saved_row(entry.question_id, entry.qtype, 2, 3.0),
        }
        treatment = {1: saved_row(entry.question_id, entry.qtype, 1, 5.0)}
        _, paired, _ = _question_result(entry, reference, treatment)
        assert paired is not None
        assert paired["difference"] == pytest.approx(
            3 * baseline_to_peer_factor(entry.qtype, n_options=entry.n_options)
        )

    def test_reads_only_named_models(self) -> None:
        selected = saved_row(1, "binary", 1, 1.0)
        other = replace(selected, question_id=2, model="other")
        assert first_rows([selected, other], ["haiku"]) == {"haiku": {1: {1: selected}}}

    def test_median_ensemble_identifies_its_method(self, run_data: RunData) -> None:
        entry = next(q for q in run_data.manifest.questions if q.qtype == "binary")
        rows = [saved_row(entry.question_id, entry.qtype, 1, 0.0)]
        result = _ensemble_row(entry=entry, draw=1, rows=rows, method="median")
        assert result.model == "ensemble_median"
        assert result.forecast == pytest.approx(0.5)

    def test_report_filters_models_and_lists_unpaired_questions(self, inputs: ReportInputs) -> None:
        entries = [q for q in inputs.runs[0].manifest.questions if q.qtype == "binary"]
        first, second = entries
        rows = [
            saved_row(first.question_id, first.qtype, 1, -0.2),
            replace(saved_row(first.question_id, first.qtype, 1, -0.1), arm="treatment"),
            saved_row(second.question_id, second.qtype, 1, -0.2),
            replace(saved_row(second.question_id, second.qtype, 1, -0.1), arm="treatment", model="other"),
        ]
        manifest = replace(inputs.runs[0].manifest, questions=entries)
        result = build_results(replace(inputs, runs=[RunData("fixture", manifest, rows)]))
        assert list(result["by_model"]) == ["haiku"]
        assert len(result["by_model"]["haiku"]["paired_rows"]) == 1
        assert result["by_model"]["haiku"]["excluded"][0]["question_id"] == second.question_id

    def test_empty_reply_counts_as_failed(self) -> None:
        row = replace(saved_row(101, "binary", 1, -0.2), reply_text="", rung="llm")
        selected = first_rows([row], ["haiku"])["haiku"][101][1]
        assert selected.status == STATUS_API_ERROR
        assert selected.score is None
        assert selected.forecast is None
        assert selected.error == EMPTY_REPLY_ERROR

    def test_duplicate_saved_draw_is_rejected(self) -> None:
        row = saved_row(101, "binary", 1, -0.2)
        with pytest.raises(ValueError, match="duplicate"):
            first_rows([row, row], ["haiku"])

    def test_report_markdown_includes_movement_and_shortens_long_lists(self, inputs: ReportInputs) -> None:
        entry = next(q for q in inputs.runs[0].manifest.questions if q.qtype == "binary")
        rows = [
            replace(saved_row(entry.question_id, entry.qtype, 1, -0.2), forecast=0.2),
            replace(saved_row(entry.question_id, entry.qtype, 2, -0.1), forecast=0.4),
            replace(saved_row(entry.question_id, entry.qtype, 1, -0.05), arm="treatment", forecast=0.6),
        ]
        manifest = replace(inputs.runs[0].manifest, questions=[entry])
        results = build_results(replace(inputs, runs=[RunData("fixture", manifest, rows)]))
        movement = results["by_model"]["haiku"]["movement"]["binary"]["reference_draw_1_vs_draw_2"]
        assert movement["mean"] == pytest.approx(20.0)
        results["by_model"]["haiku"]["continuous"]["reference"]["overall"]["pits"] = list(range(15))
        markdown = render_markdown(results)
        assert "positive = treatment better" in markdown
        assert markdown.index("## Comparison by model") < markdown.index("## haiku")
        assert "(15 values, in results.json)" in markdown

    def test_analysis_applies_weights_and_after_release_split(
        self, inputs: ReportInputs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = []

        def compare(rows, **kwargs):
            calls.append((rows, kwargs))
            return {"n": len(rows)}

        monkeypatch.setattr("metaculus_bot.backtest.report.compare_paired", compare)
        paired = [
            {
                "unit_id": str(q.question_id),
                "cluster_id": q.event_key,
                "group": q.qtype,
                "replicate": 1,
                "difference": 1.0,
            }
            for q in inputs.runs[0].manifest.questions
        ]
        results = {
            "member_paired_rows": [{**row, "member": "haiku"} for row in paired],
            "by_model": {"haiku": {"paired_rows": paired}},
            "ensemble": {"paired_rows": paired},
        }
        analysis = run_analysis(results, replace(inputs, type_weights={"binary": 2.0}))
        assert len(calls) == 3
        assert "pooled_by_model_after_release" not in analysis
        assert all(options["group_weights"] == {"binary": 2.0} for _, options in calls)
        assert all(options["allow_diagnostics_warnings"] is False for _, options in calls)

    def test_analysis_runs_after_release_split_with_ten_questions(
        self, inputs: ReportInputs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def compare(rows, **kwargs):
            return {"n": len(rows)}

        monkeypatch.setattr("metaculus_bot.backtest.report.compare_paired", compare)
        template = inputs.runs[0].manifest.questions[0]
        questions = [replace(template, question_id=1000 + i, after_release=True) for i in range(10)]
        manifest = replace(inputs.runs[0].manifest, questions=questions)
        paired = [
            {
                "unit_id": str(q.question_id),
                "cluster_id": q.event_key,
                "group": q.qtype,
                "replicate": 1,
                "difference": 1.0,
            }
            for q in questions
        ]
        results = {
            "member_paired_rows": [{**row, "member": "haiku"} for row in paired],
            "by_model": {"haiku": {"paired_rows": paired}},
            "ensemble": {"paired_rows": paired},
        }
        analysis = run_analysis(results, replace(inputs, runs=[RunData("fixture", manifest, [])]))
        assert analysis["pooled_by_model_after_release"]["n"] == 10

    def test_multiple_choice_calibration_resamples_questions(self, inputs: ReportInputs) -> None:
        entry = next(q for q in inputs.runs[0].manifest.questions if q.qtype == "multiple_choice")
        reference = replace(saved_row(entry.question_id, entry.qtype, 1, -0.2), forecast=[0.6, 0.3, 0.1])
        treatment = replace(reference, arm="treatment", forecast=[0.5, 0.3, 0.2])
        manifest = replace(inputs.runs[0].manifest, questions=[entry])
        result = build_results(replace(inputs, runs=[RunData("fixture", manifest, [reference, treatment])]))
        model = result["by_model"]["haiku"]
        assert model["multiple_choice"]["treatment"]["mean_resolved_probability"] == pytest.approx(0.5)
        assert model["multiple_choice"]["treatment"]["calibration_observations"] == 3
        assert model["pooled_calibration"]["treatment"]["bootstrap_unit"] == "question"

    def test_probability_integral_transform_handles_out_of_bounds_resolution(self, inputs: ReportInputs) -> None:
        entry = next(q for q in inputs.runs[0].manifest.questions if q.qtype == "discrete")
        row = replace(saved_row(entry.question_id, entry.qtype, 1, -0.2), forecast=[0.1, 0.4, 0.7])
        manifest = replace(inputs.runs[0].manifest, questions=[entry])
        result = build_results(replace(inputs, runs=[RunData("fixture", manifest, [row])]))
        pits = result["by_model"]["haiku"]["continuous"]["reference"]["by_type"]["discrete"]["pits"]
        assert pits == pytest.approx([0.85])

    def test_ensemble_missing_member_is_excluded_from_scores_and_token_means(self, inputs: ReportInputs) -> None:
        first, second = [q for q in inputs.runs[0].manifest.questions if q.qtype == "binary"]
        rows = []
        for model in ("haiku", "deepseek"):
            reference = replace(saved_row(first.question_id, first.qtype, 1, -0.2), model=model, completion_tokens=100)
            rows.extend([reference, replace(reference, arm="treatment", completion_tokens=50)])
        rows.append(
            replace(saved_row(second.question_id, second.qtype, 1, -0.2), arm="treatment", completion_tokens=50)
        )
        manifest = replace(inputs.runs[0].manifest, questions=[first, second])
        results = build_results(
            replace(inputs, models=("haiku", "deepseek"), runs=[RunData("fixture", manifest, rows)])
        )
        ensemble = results["ensemble"]
        assert [row["question_id"] for row in ensemble["excluded"]] == [second.question_id]
        assert ensemble["cost"]["reference"]["completion_tokens"]["mean"] == 200
        assert ensemble["cost"]["treatment"]["completion_tokens"]["mean"] == 100
        assert ensemble["cost"]["treatment"]["n_calls"] == 1

    def test_probability_integral_transform_handles_below_lower_bound(self, inputs: ReportInputs) -> None:
        entry = next(q for q in inputs.runs[0].manifest.questions if q.qtype == "numeric")
        entry = replace(entry, resolution_parsed="below_lower_bound")
        row = replace(saved_row(entry.question_id, entry.qtype, 1, -0.2), forecast=[0.2, 0.5, 0.8])
        manifest = replace(inputs.runs[0].manifest, questions=[entry])
        result = build_results(replace(inputs, runs=[RunData("fixture", manifest, [row])]))
        pits = result["by_model"]["haiku"]["continuous"]["reference"]["by_type"]["numeric"]["pits"]
        assert pits == pytest.approx([0.1])

    def test_per_model_results_are_independent_of_other_selected_models(self, inputs: ReportInputs) -> None:
        entry = next(q for q in inputs.runs[0].manifest.questions if q.qtype == "binary")
        rows = []
        for model in ("haiku", "deepseek"):
            reference = replace(saved_row(entry.question_id, entry.qtype, 1, -0.2), model=model, forecast=0.2)
            rows.extend([reference, replace(reference, arm="treatment", forecast=0.6)])
        manifest = replace(inputs.runs[0].manifest, questions=[entry])
        common = replace(inputs, runs=[RunData("fixture", manifest, rows)])
        combined = build_results(replace(common, models=("haiku", "deepseek")))
        single = build_results(common)
        assert combined["by_model"]["haiku"] == single["by_model"]["haiku"]
        assert combined["member_paired_rows"][0]["member"] == "haiku"

    def test_binary_calibration_and_per_question_mean(self, inputs: ReportInputs) -> None:
        entry = next(q for q in inputs.runs[0].manifest.questions if q.qtype == "binary" and not q.resolution_parsed)
        reference = [
            replace(saved_row(entry.question_id, entry.qtype, draw, -0.2), forecast=prob)
            for draw, prob in ((1, 0.2), (2, 0.4))
        ]
        treatment = replace(reference[0], arm="treatment", forecast=0.6)
        manifest = replace(inputs.runs[0].manifest, questions=[entry])
        result = build_results(replace(inputs, runs=[RunData("fixture", manifest, [*reference, treatment])]))
        binary = result["by_model"]["haiku"]["binary"]
        assert binary["reference"]["draws"]["mean_brier"] == pytest.approx((0.2**2 + 0.4**2) / 2)
        assert binary["reference"]["per_question_mean"]["mean_brier"] == pytest.approx(0.3**2)
        assert binary["reference"]["draws"]["ece"] == pytest.approx(0.3)

    @pytest.mark.parametrize(
        ("qid", "forecasts", "expected"),
        [
            (101, [0.2, 0.8], 0.5),
            (102, [[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]], [0.4, 0.3, 0.3]),
            (103, [[0.2, 0.5, 0.8], [0.4, 0.6, 0.9]], [0.3, 0.55, 0.85]),
        ],
    )
    def test_mean_ensemble_forecasts_and_scores(
        self, run_data: RunData, qid: int, forecasts: list, expected: float | list[float]
    ) -> None:
        entry = next(q for q in run_data.manifest.questions if q.question_id == qid)
        rows = [
            replace(saved_row(qid, entry.qtype, 1, -0.2), model=model, forecast=forecast)
            for model, forecast in zip(("haiku", "deepseek"), forecasts, strict=True)
        ]
        result = _ensemble_row(entry=entry, draw=1, rows=rows, method="mean")
        assert result.forecast == pytest.approx(expected)
        question = rebuild_question(entry)
        assert result.score == pytest.approx(score_forecast(question, manifest_resolution(entry, question), expected))
