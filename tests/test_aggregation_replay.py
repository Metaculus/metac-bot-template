"""The offline aggregation replay: eligibility, record loading, per-question rows and the CLI.

Every record is synthetic and the sampler runs tiny, so nothing reads the archive or the network.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from metaculus_bot.performance_analysis.aggregation_replay import (
    FitOptions,
    build_rows,
    load_records,
    main,
    summarize,
)

LABELS = [2.5, 5.0, 10.0, 20.0, 40.0, 50.0, 60.0, 80.0, 90.0, 95.0, 97.5]
TINY_FIT = FitOptions(draws=50, tune=50, chains=2, allow_diagnostics_warnings=True)


def curve(median: float, half_width: float = 10.0) -> list[tuple[float, float]]:
    return [(label, median + half_width * (label - 50.0) / 47.5) for label in LABELS]


def numeric_record(
    question_id: int,
    *,
    resolution: float = 45.0,
    tournament: str = "fall-futureeval-2026",
    source: str = "artifact",
    members: dict | None = None,
) -> dict:
    return {
        "question_id": question_id,
        "post_id": question_id + 1000,
        "title": f"Numeric question {question_id}",
        "type": "numeric",
        "resolution_parsed": resolution,
        "scaling": {"range_min": 0.0, "range_max": 100.0, "zero_point": None, "inbound_outcome_count": 200},
        "open_lower_bound": False,
        "open_upper_bound": False,
        "per_model_numeric_percentiles": members or {"low": curve(40.0), "mid": curve(42.0), "high": curve(68.0, 20.0)},
        "metaculus_scores": {"spot_baseline_score": 10.0},
        "research_source_class": source,
        "source_tournament": tournament,
        "bot_comment_created_at": "2026-11-27T00:00:00Z",
    }


def binary_record(question_id: int, *, resolution: bool = True) -> dict:
    return {
        "question_id": question_id,
        "post_id": question_id + 1000,
        "title": f"Binary question {question_id}",
        "type": "binary",
        "resolution_parsed": resolution,
        "per_model_forecasts": {"a": "20.0%", "b": "60.0%", "c": "70.0%"},
        "research_source_class": "artifact",
        "source_tournament": "fall-futureeval-2026",
        "bot_comment_created_at": "2026-11-27T00:00:00Z",
    }


class TestEligibility:
    def test_each_exclusion_reason_is_counted(self) -> None:
        stacked = numeric_record(2) | {"was_stacked": True}
        cohort = numeric_record(43746)
        too_few = numeric_record(4, members={"low": curve(40.0), "high": curve(68.0)})
        rows, exclusions = build_rows([numeric_record(1), stacked, cohort, too_few])
        assert [row["question_id"] for row in rows] == ["1"]
        assert exclusions == {
            "confirmed_stacker": 1,
            "exclusion_cohort": 1,
            "fewer_than_three_scoreable_members": 1,
            "eligible": 1,
        }

    def test_anonymous_members_are_dropped_but_named_ones_still_count(self) -> None:
        members = {"low": curve(40.0), "mid": curve(42.0), "high": curve(68.0), "Forecaster 4": curve(90.0)}
        rows, _ = build_rows([numeric_record(1, members=members)])
        assert rows[0]["n_members"] == 3
        assert rows[0]["member_models"] == "low,mid,high"


class TestRows:
    def test_a_dissenter_expecting_the_outcome_makes_the_mean_gain(self) -> None:
        (row,), _ = build_rows([numeric_record(1, resolution=70.0)])
        assert row["family"] == "numeric"
        assert row["score_mean"] > row["score_median"]
        assert row["spot_peer_delta_mean"] > 0
        assert row["score_region"] == "in_range_upper_tail"
        assert row["width_ratio_mean_to_median"] > 1

    def test_an_outcome_at_the_consensus_makes_the_mean_lose(self) -> None:
        (row,), _ = build_rows([numeric_record(1, resolution=41.0)])
        assert row["spot_peer_delta_mean"] < 0
        assert row["score_region"] == "centre"
        assert min(row["score_median"], row["score_mean"]) <= row["score_median_mean_blend"]
        assert row["score_median_mean_blend"] <= max(row["score_median"], row["score_mean"])

    def test_binary_rows_compare_median_and_mean_only(self) -> None:
        (row,), _ = build_rows([binary_record(1)])
        assert row["probability_median"] == pytest.approx(0.6)
        assert row["probability_mean"] == pytest.approx(0.5)
        assert "score_median_mean_blend" not in row


class TestLoadRecords:
    def test_the_last_file_wins_and_a_round_pull_takes_its_tournament_from_its_name(self, tmp_path: Path) -> None:
        tagged = tmp_path / "perf_all_tagged.json"
        pull = tmp_path / "perf_metaculus-cup-fall-2026.json"
        untagged = {
            key: value for key, value in numeric_record(1, resolution=60.0).items() if key != "source_tournament"
        }
        tagged.write_text(json.dumps([numeric_record(1, resolution=40.0, tournament="summer-futureeval-2026")]))
        pull.write_text(json.dumps([untagged]))
        (record,) = load_records([tagged, pull])
        assert record["resolution_parsed"] == 60.0
        assert record["source_tournament"] == "metaculus-cup-fall-2026"

    def test_a_comment_less_stub_from_a_later_pull_does_not_replace_a_full_record(self, tmp_path: Path) -> None:
        tagged = tmp_path / "perf_all_tagged.json"
        pull = tmp_path / "perf_fall-futureeval-2026.json"
        full = numeric_record(1) | {"comment_text": "# SUMMARY ..."}
        stub = {key: full[key] for key in ("question_id", "post_id", "type", "resolution_parsed", "metaculus_scores")}
        tagged.write_text(json.dumps([full]))
        pull.write_text(json.dumps([stub, numeric_record(2) | {"comment_text": "# SUMMARY ..."}]))
        records = {record["question_id"]: record for record in load_records([tagged, pull])}
        assert records[1]["comment_text"] == full["comment_text"]
        assert set(records[1]["per_model_numeric_percentiles"]) == {"low", "mid", "high"}
        assert records[2]["source_tournament"] == "fall-futureeval-2026"

    def test_an_untagged_record_in_an_unrecognized_file_fails_loudly(self, tmp_path: Path) -> None:
        path = tmp_path / "records.json"
        path.write_text(json.dumps([{k: v for k, v in numeric_record(1).items() if k != "source_tournament"}]))
        with pytest.raises(ValueError, match="source_tournament"):
            load_records([path])


class TestSummary:
    def test_source_classes_are_never_pooled_and_a_single_tournament_cut_is_not_fitted(self) -> None:
        records = [numeric_record(1), numeric_record(2, source="comment_backfill")]
        rows, exclusions = build_rows(records)
        summary = summarize(rows, exclusions, TINY_FIT)
        assert set(summary["sections"]) == {"artifact / numeric", "comment_backfill / numeric"}
        fit = summary["sections"]["artifact / numeric"]["all"]["paired_fit"]["mean"]
        assert fit == {"skipped": "1 questions in 1 tournament(s)"}


@pytest.mark.slow
def test_the_cli_writes_rows_summary_and_report(tmp_path: Path) -> None:
    records = [
        numeric_record(index, resolution=40.0 + index, tournament=f"tournament-{index % 2}") for index in range(24)
    ]
    path = tmp_path / "perf_all_tagged.json"
    path.write_text(json.dumps(records))
    output = tmp_path / "out"

    main(
        [
            "--records",
            str(path),
            "--output-dir",
            str(output),
            "--draws",
            "50",
            "--tune",
            "50",
            "--chains",
            "2",
            "--allow-diagnostics-warnings",
        ]
    )

    with (output / "per_question.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 24
    summary = json.loads((output / "summary.json").read_text())
    fit = summary["sections"]["artifact / numeric"]["all"]["paired_fit"]["mean"]
    assert set(fit) >= {"student_t", "normal", "fits_disagree"}
    assert "draws" not in fit["student_t"]["effect"]
    report = (output / "report.md").read_text()
    assert "## artifact / numeric: all (24 questions)" in report
    assert "| median_mean_blend |" in report
