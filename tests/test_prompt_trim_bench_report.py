from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from metaculus_bot.backtest.manifest import Manifest, bench_resolution, build_manifest, rebuild_question
from metaculus_bot.backtest.model_call import EMPTY_REPLY_ERROR
from metaculus_bot.backtest.reply_scoring import STATUS_API_ERROR, STATUS_SCORED
from metaculus_bot.scoring_common import baseline_to_peer_factor
from scripts.probes.cross_pollination_bench.aggregate import score_forecast
from scripts.probes.cross_pollination_bench.rows import BenchCallRow
from scripts.probes.prompt_trim_bench.report import (
    build_results,
    first_rows,
    render_markdown,
    run_analysis,
)
from tests.cross_pollination_bench_fakes import write_fake_round


@pytest.fixture
def manifest(tmp_path: Path) -> Manifest:
    fake = write_fake_round(tmp_path)
    return build_manifest(
        fake.perf_path,
        fake.archive_dir,
        leak_cutoff=date.fromisoformat("2026-09-17"),
        newest_model_release=date.fromisoformat("2026-10-17"),
        event_map=None,
        fetch=fake.fetch,
    )


def row(qid: int, qtype: str, draw: int, forecast: float | list[float], score: float = 0.0, **kwargs) -> BenchCallRow:
    return BenchCallRow(
        question_id=qid,
        qtype=qtype,
        model=kwargs.pop("model", "deepseek"),
        draw=draw,
        stage=kwargs.pop("stage", "first"),
        status=kwargs.pop("status", STATUS_SCORED),
        prompt_sha256="prompt",
        forecast=forecast,
        score=score,
        rung=kwargs.pop("rung", "block"),
        **kwargs,
    )


class TestPromptTrimReport:
    def test_multi_batch_results_combine_questions_and_reject_overlap(self, manifest: Manifest) -> None:
        first_manifest = replace(
            manifest, questions=[next(entry for entry in manifest.questions if entry.question_id == 101)]
        )
        second_manifest = replace(
            manifest, questions=[next(entry for entry in manifest.questions if entry.question_id == 105)]
        )
        batches = [
            (
                "trim_a",
                first_manifest,
                [row(101, "binary", draw, 0.2) for draw in (1, 2)],
                [row(101, "binary", 1, 0.6)],
            ),
            (
                "trim_b",
                second_manifest,
                [row(105, "binary", draw, 0.3) for draw in (1, 2)],
                [row(105, "binary", 1, 0.7)],
            ),
        ]
        results = build_results(
            manifest=first_manifest,
            current_rows=[],
            trimmed_rows=[],
            models=["deepseek"],
            batches=batches,
        )
        block = results["by_model"]["deepseek"]
        assert len(block["paired_rows"]) == 2
        assert {item["batch"] for item in block["per_question"]} == {"trim_a", "trim_b"}
        assert [item["n"] for item in results["batch_summary"]] == [1, 1]
        assert "Batch summary" in render_markdown(results)
        with pytest.raises(ValueError, match="more than one batch"):
            build_results(
                manifest=first_manifest,
                current_rows=[],
                trimmed_rows=[],
                models=["deepseek"],
                batches=[batches[0], ("overlap", first_manifest, [], [])],
            )

    def test_filters_first_deepseek_rows_and_rejects_duplicate_keys(self) -> None:
        selected = row(1, "binary", 1, 0.6)
        ignored = row(2, "binary", 1, 0.5, model="other")
        update = row(3, "binary", 1, 0.5, stage="update")
        assert first_rows([selected, ignored, update], ["deepseek"]) == {"deepseek": {1: {1: selected}}}
        with pytest.raises(ValueError, match="duplicate"):
            first_rows([selected, selected], ["deepseek"])

    def test_a_row_scored_from_an_empty_reply_counts_as_a_failed_call(self) -> None:
        empty = row(1, "binary", 1, 0.6, reply_text="", rung="llm")
        selected = first_rows([empty], ["deepseek"])["deepseek"][1][1]
        assert (selected.status, selected.score, selected.forecast, selected.error) == (
            STATUS_API_ERROR,
            None,
            None,
            EMPTY_REPLY_ERROR,
        )

    def test_per_model_block_matches_single_model_results(self, manifest: Manifest) -> None:
        current = [row(101, "binary", 1, 0.2, model=model) for model in ("deepseek", "glm")]
        current += [row(101, "binary", 2, 0.4, model=model) for model in ("deepseek", "glm")]
        trimmed = [
            row(101, "binary", 1, probability, model=model) for model, probability in (("deepseek", 0.6), ("glm", 0.8))
        ]
        combined = build_results(
            manifest=manifest, current_rows=current, trimmed_rows=trimmed, models=["deepseek", "glm"]
        )
        single = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed, models=["deepseek"])
        assert combined["by_model"]["deepseek"] == single["by_model"]["deepseek"]
        assert combined["models"] == ["deepseek", "glm"]
        assert combined["member_paired_rows"][0]["member"] == "deepseek"
        assert "current_peer_points" in combined["member_paired_rows"][0]

    @pytest.mark.parametrize(
        ("qid", "qtype", "forecasts", "expected"),
        [
            (101, "binary", [0.2, 0.8], 0.5),
            (102, "multiple_choice", [[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]], [0.4, 0.3, 0.3]),
            (103, "numeric", [[0.2, 0.5, 0.8], [0.4, 0.6, 0.9]], [0.3, 0.55, 0.85]),
        ],
    )
    def test_ensemble_mean_forecasts_and_scores(
        self, manifest: Manifest, qid: int, qtype: str, forecasts: list, expected: float | list[float]
    ) -> None:
        models = ["deepseek", "glm"]
        current = [row(qid, qtype, 1, forecast, model=model) for model, forecast in zip(models, forecasts, strict=True)]
        trimmed = [row(qid, qtype, 1, forecast, model=model) for model, forecast in zip(models, forecasts, strict=True)]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed, models=models)
        current_ensemble_forecast = results["ensemble"]["forecasts"]["current"][qid][1]
        trimmed_ensemble_forecast = results["ensemble"]["forecasts"]["trimmed"][qid][1]
        if isinstance(expected, list):
            assert current_ensemble_forecast == pytest.approx(expected)
            assert trimmed_ensemble_forecast == pytest.approx(expected)
        else:
            assert current_ensemble_forecast == pytest.approx(expected)
            assert trimmed_ensemble_forecast == pytest.approx(expected)
        ensemble_question = next(item for item in results["ensemble"]["per_question"] if item["question_id"] == qid)
        assert ensemble_question["current_draw_scores"][1] is not None
        entry = next(item for item in manifest.questions if item.question_id == qid)
        question = rebuild_question(entry)
        expected_score = score_forecast(question, bench_resolution(entry, question), expected)
        current_row = next(item for item in results["ensemble"]["per_question"] if item["question_id"] == qid)
        assert current_row["current_draw_scores"][1] == pytest.approx(
            expected_score * baseline_to_peer_factor(qtype, n_options=entry.n_options)
        )

    def test_ensemble_excludes_question_when_a_member_is_missing(self, manifest: Manifest) -> None:
        current = [row(101, "binary", 1, 0.2, model="deepseek")]
        trimmed = [row(101, "binary", 1, 0.5, model=model) for model in ("deepseek", "glm")]
        results = build_results(
            manifest=manifest, current_rows=current, trimmed_rows=trimmed, models=["deepseek", "glm"]
        )
        question = next(item for item in results["ensemble"]["per_question"] if item["question_id"] == 101)
        assert question["current_mean"] is None
        assert "current missing or unscored" in next(
            item["reason"] for item in results["ensemble"]["excluded"] if item["question_id"] == 101
        )

    def test_ensemble_token_means_skip_questions_with_a_missing_member(self, manifest: Manifest) -> None:
        models = ("deepseek", "glm")
        current = [
            row(101, "binary", draw, 0.3, model=model, completion_tokens=100) for model in models for draw in (1, 2)
        ]
        trimmed = [
            *(row(101, "binary", 1, 0.3, model=model, completion_tokens=50) for model in models),
            row(105, "binary", 1, 0.3, model="deepseek", completion_tokens=50),
        ]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed, models=list(models))
        cost = results["ensemble"]["cost"]
        assert cost["current"]["completion_tokens"]["mean"] == pytest.approx(200)
        assert cost["trimmed"]["completion_tokens"]["mean"] == pytest.approx(100)
        assert cost["trimmed"]["n_calls"] == 1

    def test_build_results_lists_excluded_questions_and_calculates_binary_metrics(self, manifest: Manifest) -> None:
        current = [row(101, "binary", 1, 0.2), row(101, "binary", 2, 0.4)]
        trimmed = [row(101, "binary", 1, 0.6), row(105, "binary", 1, 0.7)]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed, models=["deepseek"])
        model = results["by_model"]["deepseek"]
        assert model["binary"]["current"]["draws"]["mean_brier"] == pytest.approx((0.2**2 + 0.4**2) / 2)
        assert model["binary"]["current"]["draws"]["ece"] == pytest.approx(0.3)
        assert model["binary"]["current"]["per_question_mean"]["mean_brier"] == pytest.approx(0.3**2)
        assert len(model["paired_rows"]) == 1
        assert model["paired_rows"][0]["unit_id"] == "101"
        assert any(item["question_id"] == 102 for item in model["excluded"])
        assert model["binary"]["trimmed"]["reliability"][3]["count"] == 2

    def test_mc_pooled_calibration_resamples_questions(self, manifest: Manifest) -> None:
        current = [row(102, "multiple_choice", draw, [0.6, 0.3, 0.1]) for draw in (1, 2)]
        trimmed = [row(102, "multiple_choice", 1, [0.5, 0.3, 0.2])]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed, models=["deepseek"])
        mc = results["by_model"]["deepseek"]["multiple_choice"]["trimmed"]
        assert mc["mean_resolved_probability"] == pytest.approx(0.5)
        assert results["by_model"]["deepseek"]["pooled_calibration"]["trimmed"]["bootstrap_unit"] == "question"
        assert mc["calibration_observations"] == 3

    def test_continuous_pit_uses_numeric_score_bucket_convention(self, manifest: Manifest) -> None:
        current = [
            row(103, "numeric", 1, [0.2, 0.5, 0.8]),
            row(104, "discrete", 1, [0.1, 0.4, 0.7]),
        ]
        trimmed = [row(103, "numeric", 1, [0.2, 0.5, 0.8])]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed, models=["deepseek"])
        model = results["by_model"]["deepseek"]
        numeric = model["continuous"]["current"]["by_type"]["numeric"]["pits"][0]
        assert numeric == pytest.approx((0.5 + 0.8) / 2)
        above = model["continuous"]["current"]["by_type"]["discrete"]["pits"][0]
        assert above == pytest.approx((0.7 + 1.0) / 2)

    def test_continuous_pit_maps_below_bound_to_lower_tail(self, manifest: Manifest) -> None:
        entry_index = next(index for index, entry in enumerate(manifest.questions) if entry.question_id == 103)
        manifest.questions[entry_index] = replace(
            manifest.questions[entry_index], resolution_parsed="below_lower_bound"
        )
        rows = [row(103, "numeric", 1, [0.2, 0.5, 0.8])]
        results = build_results(manifest=manifest, current_rows=rows, trimmed_rows=[], models=["deepseek"])
        pit = results["by_model"]["deepseek"]["continuous"]["current"]["by_type"]["numeric"]["pits"][0]
        assert pit == pytest.approx(0.1)

    def test_movement_reports_draw_noise_and_markdown_without_analysis(self, manifest: Manifest) -> None:
        current = [row(101, "binary", 1, 0.2), row(101, "binary", 2, 0.4)]
        trimmed = [row(101, "binary", 1, 0.6)]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed, models=["deepseek"])
        assert results["by_model"]["deepseek"]["movement"]["binary"]["current_draw_1_vs_draw_2"][
            "mean"
        ] == pytest.approx(20.0)
        assert "positive = trimmed better" in render_markdown(results)
        assert "Analysis" not in render_markdown(results)

    def test_markdown_starts_with_comparison_and_elides_long_lists(self, manifest: Manifest) -> None:
        results = build_results(manifest=manifest, current_rows=[], trimmed_rows=[], models=["deepseek"])
        results["by_model"]["deepseek"]["continuous"]["current"]["overall"]["pits"] = list(range(15))
        markdown = render_markdown(results)
        assert markdown.index("## Comparison by model") < markdown.index("## deepseek")
        assert "(15 values, in results.json)" in markdown

    def test_run_analysis_subsets_after_release_at_ten_units(
        self, monkeypatch: pytest.MonkeyPatch, manifest: Manifest
    ) -> None:
        calls: list[int] = []
        call_rows = []
        call_options = []

        def compare(rows, **kwargs):
            calls.append(len(rows))
            call_rows.append(rows)
            call_options.append(kwargs)
            return {"n": len(rows), **kwargs}

        monkeypatch.setattr("scripts.probes.prompt_trim_bench.report.compare_paired", compare)
        paired = [
            {
                "unit_id": str(entry.question_id),
                "cluster_id": entry.event_key,
                "group": entry.qtype,
                "replicate": 1,
                "difference": 1.0,
            }
            for entry in manifest.questions
        ]
        analysis = run_analysis(
            {
                "member_paired_rows": [{**row, "member": "deepseek"} for row in paired],
                "by_model": {"deepseek": {"paired_rows": paired}},
                "ensemble": {"paired_rows": paired},
            },
            manifest=manifest,
            draws=1,
            tune=1,
            chains=1,
            seed=1,
            allow_diagnostics_warnings=True,
            group_weights={"binary": 2.0},
        )
        assert calls == [len(paired), len(paired), len(paired)]
        assert analysis["pooled_by_model"]["thresholds"] == (2.0,)
        assert set(analysis["per_model"]) == {"deepseek"}
        assert {row.member for row in call_rows[0]} == {"deepseek"}
        assert all(row.member is None for row in call_rows[1] + call_rows[2])
        assert all(options["group_weights"] == {"binary": 2.0} for options in call_options)


def test_tail_metrics_count_extreme_scores_and_cluster_bootstrap() -> None:
    from scripts.probes.prompt_trim_bench.report import _tail_metrics

    questions = [
        {"question_id": 1, "qtype": "binary", "current_draw_scores": {1: -60.0, 2: 0.0}, "trimmed": -100.0},
        {"question_id": 2, "qtype": "numeric", "current_draw_scores": {1: 0.0, 2: 50.0}, "trimmed": 50.0},
    ]
    paired = [
        {"unit_id": "1", "cluster_id": "event-a"},
        {"unit_id": "2", "cluster_id": "event-b"},
    ]
    tails = _tail_metrics(questions, paired, seed=10, resamples=100)
    assert tails["catastrophic_forecast_rate"]["current"]["below_-30"]["count"] == 1
    assert tails["catastrophic_forecast_rate"]["trimmed"]["above_30"]["count"] == 1
    assert tails["large_swing_rate"]["trimmed_minus_current_draw_1"]["below_-30"]["count"] == 1
    assert tails["large_swing_rate"]["current_draw_2_minus_draw_1"]["above_30"]["count"] == 2
    assert tails["large_swing_rate"]["difference_from_reference"]["below_-30"]["rate_difference"] == pytest.approx(0.5)


def test_report_summary_includes_tail_section() -> None:
    from scripts.probes.prompt_trim_bench.report import _tail_metrics

    tails = _tail_metrics([], [], seed=1)
    markdown = render_markdown(
        {"models": [], "by_model": {}, "ensemble": {}, "comparison": [], "tails": {"pooled": tails, "by_model": {}}}
    )
    assert "## Tail behaviour" in markdown
