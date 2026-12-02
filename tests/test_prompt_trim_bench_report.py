from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from scripts.probes.bench_common.records import STATUS_SCORED
from scripts.probes.cross_pollination_bench.manifest import Manifest, build_manifest
from scripts.probes.cross_pollination_bench.rows import BenchCallRow
from scripts.probes.prompt_trim_bench.report import (
    build_results,
    deepseek_first_rows,
    render_markdown,
    run_analysis,
)
from tests.cross_pollination_bench_fakes import write_fake_round


@pytest.fixture
def manifest(tmp_path: Path) -> Manifest:
    fake = write_fake_round(tmp_path)
    return build_manifest(fake.perf_path, fake.archive_dir, event_map=None, fetch=fake.fetch)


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
        rung="block",
        **kwargs,
    )


class TestPromptTrimReport:
    def test_filters_first_deepseek_rows_and_rejects_duplicate_keys(self) -> None:
        selected = row(1, "binary", 1, 0.6)
        ignored = row(2, "binary", 1, 0.5, model="other")
        update = row(3, "binary", 1, 0.5, stage="update")
        assert deepseek_first_rows([selected, ignored, update]) == {1: {1: selected}}
        with pytest.raises(ValueError, match="duplicate"):
            deepseek_first_rows([selected, selected])

    def test_build_results_lists_excluded_questions_and_calculates_binary_metrics(self, manifest: Manifest) -> None:
        current = [row(101, "binary", 1, 0.2), row(101, "binary", 2, 0.4)]
        trimmed = [row(101, "binary", 1, 0.6), row(105, "binary", 1, 0.7)]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed)
        assert results["binary"]["current"]["draws"]["mean_brier"] == pytest.approx((0.2**2 + 0.4**2) / 2)
        assert results["binary"]["current"]["draws"]["ece"] == pytest.approx(0.3)
        assert results["binary"]["current"]["per_question_mean"]["mean_brier"] == pytest.approx(0.3**2)
        assert len(results["paired_rows"]) == 1
        assert results["paired_rows"][0]["unit_id"] == "101"
        assert any(item["question_id"] == 102 for item in results["excluded"])
        assert results["binary"]["trimmed"]["reliability"][3]["count"] == 2

    def test_mc_pooled_calibration_resamples_questions(self, manifest: Manifest) -> None:
        current = [row(102, "multiple_choice", draw, [0.6, 0.3, 0.1]) for draw in (1, 2)]
        trimmed = [row(102, "multiple_choice", 1, [0.5, 0.3, 0.2])]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed)
        mc = results["multiple_choice"]["trimmed"]
        assert mc["mean_resolved_probability"] == pytest.approx(0.5)
        assert results["pooled_calibration"]["trimmed"]["bootstrap_unit"] == "question"
        assert mc["calibration_observations"] == 3

    def test_continuous_pit_uses_numeric_score_bucket_convention(self, manifest: Manifest) -> None:
        current = [
            row(103, "numeric", 1, [0.2, 0.5, 0.8]),
            row(104, "discrete", 1, [0.1, 0.4, 0.7]),
        ]
        trimmed = [row(103, "numeric", 1, [0.2, 0.5, 0.8])]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed)
        numeric = results["continuous"]["current"]["by_type"]["numeric"]["pits"][0]
        assert numeric == pytest.approx((0.5 + 0.8) / 2)
        above = results["continuous"]["current"]["by_type"]["discrete"]["pits"][0]
        assert above == pytest.approx((0.7 + 1.0) / 2)

    def test_continuous_pit_maps_below_bound_to_lower_tail(self, manifest: Manifest) -> None:
        entry_index = next(index for index, entry in enumerate(manifest.questions) if entry.question_id == 103)
        manifest.questions[entry_index] = replace(
            manifest.questions[entry_index], resolution_parsed="below_lower_bound"
        )
        rows = [row(103, "numeric", 1, [0.2, 0.5, 0.8])]
        results = build_results(manifest=manifest, current_rows=rows, trimmed_rows=[])
        pit = results["continuous"]["current"]["by_type"]["numeric"]["pits"][0]
        assert pit == pytest.approx(0.1)

    def test_movement_reports_draw_noise_and_markdown_without_analysis(self, manifest: Manifest) -> None:
        current = [row(101, "binary", 1, 0.2), row(101, "binary", 2, 0.4)]
        trimmed = [row(101, "binary", 1, 0.6)]
        results = build_results(manifest=manifest, current_rows=current, trimmed_rows=trimmed)
        assert results["movement"]["binary"]["current_draw_1_vs_draw_2"]["mean"] == pytest.approx(20.0)
        assert "positive = trimmed better" in render_markdown(results)
        assert "Analysis" not in render_markdown(results)

    def test_run_analysis_subsets_after_release_at_ten_units(
        self, monkeypatch: pytest.MonkeyPatch, manifest: Manifest
    ) -> None:
        calls: list[int] = []

        def compare(rows, **kwargs):
            calls.append(len(rows))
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
            paired,
            manifest=manifest,
            draws=1,
            tune=1,
            chains=1,
            seed=1,
            allow_diagnostics_warnings=True,
        )
        assert calls[0] == len(paired)
        after_release_count = sum(entry.after_release for entry in manifest.questions)
        assert calls == ([len(paired), after_release_count] if after_release_count >= 10 else [len(paired)])
        assert analysis["paired"]["thresholds"] == (2.0,)
