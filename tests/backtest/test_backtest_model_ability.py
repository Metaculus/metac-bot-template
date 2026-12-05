"""The optional ability report uses saved scores without changing ordinary reports."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import arviz as az
import numpy as np
import pytest

from metaculus_bot.backtest.ability_report import prepare_report_ability_data, write_model_ability_report
from metaculus_bot.backtest.cli import EXPERIMENTS, _report, parse_args
from metaculus_bot.backtest.manifest import load_manifest
from metaculus_bot.backtest.report import ReportInputs, RunData, write_report
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.performance_analysis.model_ability import Spec

FIXTURES = Path(__file__).parents[1] / "fixtures" / "backtest_legacy"


@pytest.fixture
def inputs(tmp_path: Path) -> ReportInputs:
    manifest = load_manifest(FIXTURES / "cross_pollination_main" / "manifest.json")
    entries = [entry for entry in manifest.questions if entry.qtype == "binary"]
    rows = [
        CallRow(entry.question_id, entry.qtype, arm, model, draw, "scored", "digest", score=score, forecast=0.5)
        for entry in entries
        for model in ("haiku", "sol")
        for arm, score in (("reference", 10.0), ("treatment", 14.0))
        for draw in (1, 2)
    ]
    return ReportInputs(
        [RunData("fixture", replace(manifest, questions=entries), rows)],
        "treatment",
        "reference",
        ("haiku", "sol"),
        None,
        "mean",
        None,
        10,
        10,
        1,
        7,
        tmp_path,
    )


class TestModelAbilityReport:
    def test_disabled_does_not_fit_or_write(self, inputs: ReportInputs) -> None:
        with patch("metaculus_bot.backtest.ability_report.fit_ability") as fit:
            write_model_ability_report(inputs)
        fit.assert_not_called()
        assert list(inputs.output_dir.iterdir()) == []

    def test_cli_requires_opt_in_for_arm(self) -> None:
        args = parse_args(["report", "--run-dir", "saved", "--experiment", "prompt_trim"])
        assert args.model_ability is False
        with pytest.raises(SystemExit):
            parse_args(
                ["report", "--run-dir", "saved", "--experiment", "prompt_trim", "--model-ability-arm", "reference"]
            )

    def test_averages_draws_and_preserves_saved_scores(self, inputs: ReportInputs) -> None:
        rows = inputs.runs[0].rows
        rows[1] = replace(rows[1], score=20.0)
        data, entities = prepare_report_ability_data(inputs)
        assert len(data.scores) == 8
        first = data.rows[(data.rows["question_id"] == rows[0].question_id) & (data.rows["model"] == data.models[0])]
        assert first["score"].item() == pytest.approx(15.0)
        assert {(entity["model"], entity["arm"]) for entity in entities.values()} == {
            (model, arm) for model in inputs.models for arm in ("reference", "treatment")
        }

    def test_respects_selected_arm_questions_models_and_failed_rows(self, inputs: ReportInputs) -> None:
        question_id = inputs.runs[0].manifest.questions[0].question_id
        rows = inputs.runs[0].rows
        rows[0] = replace(rows[0], status="api_error", score=None)
        selected = replace(inputs, model_ability_arm="reference", question_ids=(question_id,))
        data, entities = prepare_report_ability_data(selected)
        assert len(data.scores) == 2
        assert set(data.rows["question_id"]) == {question_id}
        assert {entity["arm"] for entity in entities.values()} == {"reference"}
        assert data.scores.tolist() == [10.0, 10.0]

    def test_refuses_absent_arm_and_unlinked_entities(self, inputs: ReportInputs) -> None:
        with pytest.raises(ValueError, match=r".+"):
            prepare_report_ability_data(replace(inputs, model_ability_arm="absent"))
        rows = inputs.runs[0].rows
        first_id = rows[0].question_id
        disconnected = [row for row in rows if (row.question_id == first_id) == (row.arm == "reference")]
        with pytest.raises(ValueError, match=r".+"):
            prepare_report_ability_data(replace(inputs, runs=[replace(inputs.runs[0], rows=disconnected)]))

    def test_enabled_uses_shared_fit_and_writes_structured_results(self, inputs: ReportInputs) -> None:
        enabled = replace(inputs, model_ability=True, model_ability_arm="reference")
        posterior = az.from_dict(
            {"posterior": {"theta": np.array([[[-2.0, 2.0], [-1.0, 1.0]]]), "sigma_type": np.array([[[2.0], [2.0]]])}}
        )
        summary = inputs.output_dir / "SUMMARY.md"
        summary.write_text("existing report\n")
        with (
            patch("metaculus_bot.backtest.ability_report.fit_ability", return_value=posterior) as fit,
            patch("metaculus_bot.backtest.ability_report.fit_diagnostics", return_value={"divergences": 0}),
        ):
            write_model_ability_report(enabled)
        assert fit.call_args.kwargs == {"spec": Spec.POOLED, "draws": 10, "tune": 10, "chains": 1, "seed": 7}
        output = json.loads((inputs.output_dir / "model_ability.json").read_text())
        assert output["n_questions"] == 2
        assert output["n_rows"] == 4
        assert {row["model"] for row in output["abilities"]} == {"haiku", "sol"}
        assert output["pairwise"][0]["difference"] == pytest.approx(-3.0)
        assert output["type_weights"] == [
            {"question_type": "binary", "rows": 4, "share_of_rows": 1.0, "noise_sd": 2.0, "share_of_weight": 1.0}
        ]
        assert any(
            line.split("|")[1:3] == [" binary ", " 4 "] for line in summary.read_text().splitlines() if "|" in line
        )
        assert summary.stat().st_size > len("existing report\n")

    def test_cli_runs_ability_after_experiment_report(self, inputs: ReportInputs) -> None:
        args = parse_args(
            [
                "report",
                "--run-dir",
                str(inputs.output_dir),
                "--experiment",
                "prompt_trim",
                "--model-ability",
                "--model-ability-arm",
                "reference",
            ]
        )
        experiment = EXPERIMENTS["prompt_trim"]
        calls = []
        experiment = replace(experiment, write_report=lambda selected: calls.append(("report", selected)))
        with (
            patch("metaculus_bot.backtest.cli.EXPERIMENTS", {"prompt_trim": experiment}),
            patch("metaculus_bot.backtest.cli.read_run_meta", return_value={"label": "fixture"}),
            patch("metaculus_bot.backtest.cli.load_manifest", return_value=inputs.runs[0].manifest),
            patch("metaculus_bot.backtest.cli.load_rows", return_value=inputs.runs[0].rows),
            patch(
                "metaculus_bot.backtest.cli.write_model_ability_report",
                side_effect=lambda selected: calls.append(("ability", selected)),
            ),
        ):
            assert _report(args) == 0
        assert [name for name, _ in calls] == ["report", "ability"]
        assert calls[1][1].model_ability is True
        assert calls[1][1].model_ability_arm == "reference"

    def test_model_filter_keeps_arms_as_distinct_entities(self, inputs: ReportInputs) -> None:
        data, entities = prepare_report_ability_data(replace(inputs, models=("haiku",)))
        assert len(data.scores) == 4
        assert {entity["model"] for entity in entities.values()} == {"haiku"}
        assert len(data.models) == 2
        assert data.excluded["single_entity_rows"] == 0

    def test_rejects_nonfinite_scored_rows(self, inputs: ReportInputs) -> None:
        rows = inputs.runs[0].rows
        rows[0] = replace(rows[0], score=float("nan"))
        with pytest.raises(ValueError, match=r".+"):
            prepare_report_ability_data(inputs)

    def test_merges_disjoint_runs_with_shared_entity_scale(self, inputs: ReportInputs) -> None:
        run = inputs.runs[0]
        runs = [
            replace(
                run,
                label=str(entry.question_id),
                manifest=replace(run.manifest, questions=[entry]),
                rows=[row for row in run.rows if row.question_id == entry.question_id],
            )
            for entry in run.manifest.questions
        ]
        data, entities = prepare_report_ability_data(replace(inputs, runs=runs))
        assert len(data.question_keys) == 2
        assert len(data.models) == 4
        assert len(data.scores) == 8
        assert len(entities) == 4

    def test_excludes_single_entity_questions_without_counting_draws_as_entities(self, inputs: ReportInputs) -> None:
        run = inputs.runs[0]
        first_id = run.manifest.questions[0].question_id
        rows = [
            row for row in run.rows if row.question_id != first_id or (row.model == "haiku" and row.arm == "reference")
        ]
        data, _ = prepare_report_ability_data(replace(inputs, runs=[replace(run, rows=rows)]))
        assert len(data.question_keys) == 1
        assert data.excluded["single_entity_rows"] == 1

    def test_default_cli_preserves_actual_report_structure(self, inputs: ReportInputs) -> None:
        run = inputs.runs[0]
        entries = [
            replace(entry, production_forecast={"prob_yes": 0.5}, production_spot_peer_score=12.0)
            for entry in run.manifest.questions
        ]
        run = replace(
            run,
            manifest=replace(run.manifest, questions=entries),
            rows=[replace(row, arm="production_prompt") for row in run.rows if row.arm == "reference"],
        )
        baseline_dir = inputs.output_dir / "baseline"
        baseline = replace(
            inputs,
            runs=[run],
            treatment_arm=None,
            reference_arm="production_prompt",
            ensemble_method="production",
            output_dir=baseline_dir,
        )
        write_report(baseline)
        report_dir = inputs.output_dir / "cli"
        args = parse_args(
            [
                "report",
                "--run-dir",
                str(inputs.output_dir),
                "--experiment",
                "production",
                "--models",
                *inputs.models,
                "--report-dir",
                str(report_dir),
            ]
        )
        with (
            patch("metaculus_bot.backtest.cli.read_run_meta", return_value={"label": "fixture"}),
            patch("metaculus_bot.backtest.cli.load_manifest", return_value=run.manifest),
            patch("metaculus_bot.backtest.cli.load_rows", return_value=run.rows),
            patch("metaculus_bot.backtest.ability_report.fit_ability") as fit,
        ):
            assert _report(args) == 0
        fit.assert_not_called()
        expected = json.loads((baseline_dir / "results.json").read_text())
        actual = json.loads((report_dir / "results.json").read_text())
        assert actual == expected
        assert actual["by_model"]["haiku"]["n"] == 2
        assert actual["by_model"]["production ensemble"]["n"] == 2
        assert {path.name for path in report_dir.iterdir()} == {"results.json", "SUMMARY.md"}
