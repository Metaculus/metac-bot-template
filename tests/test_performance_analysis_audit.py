"""Tests for the audit-specific additions to performance_analysis.

Covers:
- parse_per_model_reasoning_text: maps each forecaster's body to its model key.
- audit.load_combined_dataset: merges Q1+Q2 with Q2-preferring dedupe.
- audit.select_worst_misses: picks top-N by score per question type.
- audit.rank_our_models_by_accuracy: ranks ensemble members by their individual
  forecasts against the resolution.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, ClassVar, cast

import pytest

from metaculus_bot.numeric.config import grid_step_constraints
from metaculus_bot.numeric.pchip_cdf import generate_pchip_cdf
from metaculus_bot.performance_analysis import audit, member_replay
from metaculus_bot.performance_analysis.audit import (
    EXTERNAL_COMMENTS_DIRNAME,
    _format_our_prediction,
    emit_combined_report,
    emit_external_comment_stub,
    emit_miss_markdown,
    emit_synthesis,
    load_combined_dataset,
    rank_our_models_by_accuracy,
    select_cohort,
    select_worst_misses,
)
from metaculus_bot.performance_analysis.parsing import (
    parse_per_model_forecasts,
    parse_per_model_reasoning_text,
)
from metaculus_bot.performance_analysis.scoring import numeric_log_score


def _markdown_fields(markdown: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in markdown.splitlines():
        if line.startswith("- **"):
            fields.update(dict(re.findall(r"\*\*([^*]+)\*\*:\s*(.*?)(?=\s+\|\s+\*\*|$)", line)))
        elif line.startswith("- ") and ":" in line:
            label, value = line[2:].split(":", maxsplit=1)
            fields[label] = value.strip()
    return fields


def _navigation_ids(markdown: str) -> tuple[list[str], list[str]]:
    toc_ids = re.findall(r"\]\(#([^)]+)\)", markdown)
    anchor_ids = re.findall(r"<a id='([^']+)'></a>", markdown)
    return toc_ids, anchor_ids


def _markdown_table_rows(markdown: str) -> list[list[str]]:
    rows = []
    for line in markdown.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not all(set(cell) <= {"-", ":", " "} for cell in cells):
            rows.append(cells)
    return rows


def _percentage_point_values(markdown: str) -> list[float]:
    return [float(value) for value in re.findall(r"(-?\d+(?:\.\d+)?)pp", markdown)]


def _stacked_state(markdown: str) -> bool | None:
    value = _markdown_fields(markdown)["was_stacked"]
    if value == "True":
        return True
    if value == "False":
        return False
    return None


def _build_comment(
    bullets: list[tuple[int, str]],
    rationales: list[tuple[int, str, str]],
) -> str:
    """Build a bot-comment string with synthetic body values.

    bullets:    list of (idx, value) for Report 1 Summary
    rationales: list of (idx, model, body)
    """
    bullet_lines = "\n".join(f"*Forecaster {i}*: {v}" for i, v in bullets)
    rationale_sections = "\n\n".join(
        f"## R1: Forecaster {i} Reasoning\nModel: {m}\n\n{body}" for i, m, body in rationales
    )
    return f"""# SUMMARY
*Question*: ?

## Report 1 Summary
### Forecasts
{bullet_lines}


### Research Summary
Some research text.

================================================================================
FORECAST SECTION:

{rationale_sections}
"""


class TestParsePerModelReasoningText:
    def test_extracts_body_tokens_keyed_by_model(self):
        first_body = "BODY_GPT_1\n\nBODY_GPT_2"
        second_body = "BODY_CLAUDE_1\n\nBODY_CLAUDE_2"
        comment = _build_comment(
            bullets=[(1, "73.0%"), (2, "75.0%")],
            rationales=[
                (1, "openrouter/openai/gpt-5.2", first_body),
                (2, "openrouter/anthropic/claude-opus-4.5", second_body),
            ],
        )
        result = parse_per_model_reasoning_text(comment)
        assert result == {"gpt-5.2": first_body, "claude-opus-4.5": second_body}

    def test_strips_model_line_from_body(self):
        body = "BODY_GPT"
        comment = _build_comment(
            bullets=[(1, "50%")],
            rationales=[(1, "openrouter/openai/gpt-5.2", body)],
        )
        result = parse_per_model_reasoning_text(comment)
        assert result == {"gpt-5.2": body}

    def test_keys_match_parse_per_model_forecasts(self):
        # Invariant for audit: reasoning keys and forecast keys should line up
        # so we can pair {model: reasoning} with {model: forecast}.
        comment = _build_comment(
            bullets=[(1, "73.0%"), (2, "75.0%"), (3, "85.0%")],
            rationales=[
                (1, "openrouter/openai/gpt-5.2", "one"),
                (2, "openrouter/openai/gpt-5.1", "two"),
                (3, "openrouter/anthropic/claude-4.6-opus", "three"),
            ],
        )
        reasoning = parse_per_model_reasoning_text(comment)
        forecasts = parse_per_model_forecasts(comment)
        assert set(reasoning.keys()) == set(forecasts.keys())

    def test_empty_prose_skipped(self):
        # A section with Model: line but no body should not produce an empty entry.
        comment = "## R1: Forecaster 1 Reasoning\nModel: openrouter/openai/gpt-5.2\n\n"
        assert parse_per_model_reasoning_text(comment) == {}

    def test_missing_model_line_uses_anonymized_key(self):
        body = "BODY_ANONYMOUS"
        comment = f"## R1: Forecaster 1 Reasoning\n{body}\n"
        result = parse_per_model_reasoning_text(comment)
        assert result == {"Forecaster 1": body}

    def test_explicit_model_names_override(self):
        comment = "## R1: Forecaster 1 Reasoning\nBODY_ONE\n\n## R1: Forecaster 2 Reasoning\nBODY_TWO\n"
        result = parse_per_model_reasoning_text(comment, model_names=["alpha", "beta"])
        assert result == {"alpha": "BODY_ONE", "beta": "BODY_TWO"}

    def test_preserves_multiline_body(self):
        body = "BODY_ONE\nBODY_TWO\n\nSECTION_BODY\nBODY_THREE\n\nBODY_FOUR"
        comment = _build_comment(
            bullets=[(1, "50%")],
            rationales=[(1, "openrouter/openai/gpt-5.2", body)],
        )
        result = parse_per_model_reasoning_text(comment)
        assert result["gpt-5.2"].splitlines() == body.splitlines()

    def test_empty_comment(self):
        assert parse_per_model_reasoning_text("") == {}


# ---------------------------------------------------------------------------
# audit module — orchestration
# ---------------------------------------------------------------------------


def _binary_record(post_id: int, prob_yes: float, resolution: bool, **kw) -> dict:
    brier = (prob_yes - (1.0 if resolution else 0.0)) ** 2
    return {
        "post_id": post_id,
        "type": "binary",
        "title": kw.get("title", f"Q{post_id}"),
        "resolution_raw": "yes" if resolution else "no",
        "resolution_parsed": resolution,
        "our_prob_yes": prob_yes,
        "our_forecast_values": [1.0 - prob_yes, prob_yes],
        "per_model_forecasts": kw.get("per_model", {}),
        "per_model_numeric_percentiles": {},
        "comment_text": kw.get("comment_text", ""),
        "brier_score": brier,
        "log_score": 0.0,
        "numeric_log_score": None,
        "mc_log_score": None,
        "options": None,
        "scaling": {},
        "open_lower_bound": False,
        "open_upper_bound": False,
        "metadata": {"category": kw.get("category"), "nr_forecasters": kw.get("nr_forecasters", 0)},
    }


class TestLoadCombinedDataset:
    def test_q2_preferred_on_duplicate_post_id(self, tmp_path):
        q1_path = tmp_path / "q1.json"
        q2_path = tmp_path / "q2.json"
        q1_rec = _binary_record(100, 0.2, True, title="q1-version")
        q2_rec = _binary_record(100, 0.2, True, title="q2-version")
        q1_only = _binary_record(200, 0.5, False, title="q1-unique")
        q2_only = _binary_record(300, 0.7, True, title="q2-unique")
        q1_path.write_text(json.dumps([q1_rec, q1_only]))
        q2_path.write_text(json.dumps([q2_rec, q2_only]))

        merged = load_combined_dataset(str(q1_path), str(q2_path))
        by_pid = {r["post_id"]: r for r in merged}
        assert set(by_pid.keys()) == {100, 200, 300}
        assert by_pid[100]["title"] == "q2-version"
        assert by_pid[100]["_cohort"] == "Q2"
        assert by_pid[200]["_cohort"] == "Q1"
        assert by_pid[300]["_cohort"] == "Q2"


class TestSelectWorstMisses:
    def test_takes_top_n_per_type_and_drops_none_scores(self):
        records = [
            _binary_record(1, 0.05, True),  # brier 0.9025
            _binary_record(2, 0.10, True),  # brier 0.81
            _binary_record(3, 0.95, True),  # brier 0.0025 — should NOT be selected
            _binary_record(4, 0.5, True),  # brier 0.25
            {**_binary_record(5, 0.0, True), "brier_score": None},  # drop
        ]
        worst = select_worst_misses(records, n_binary=2, n_numeric=0, n_mc=0)
        pids = [r["post_id"] for r in worst]
        assert pids == [1, 2]

    def test_numeric_uses_log_score_ascending(self):
        rs = [
            {"post_id": 10, "type": "numeric", "numeric_log_score": -30.0, "brier_score": None, "mc_log_score": None},
            {"post_id": 11, "type": "numeric", "numeric_log_score": -10.0, "brier_score": None, "mc_log_score": None},
            {"post_id": 12, "type": "numeric", "numeric_log_score": 5.0, "brier_score": None, "mc_log_score": None},
            {"post_id": 13, "type": "discrete", "numeric_log_score": -20.0, "brier_score": None, "mc_log_score": None},
        ]
        worst = select_worst_misses(rs, n_binary=0, n_numeric=2, n_mc=0)
        assert [r["post_id"] for r in worst] == [10, 13]

    def test_mc_uses_log_score_ascending(self):
        rs = [
            {
                "post_id": 20,
                "type": "multiple_choice",
                "mc_log_score": -50.0,
                "brier_score": None,
                "numeric_log_score": None,
            },
            {
                "post_id": 21,
                "type": "multiple_choice",
                "mc_log_score": 10.0,
                "brier_score": None,
                "numeric_log_score": None,
            },
        ]
        worst = select_worst_misses(rs, n_binary=0, n_numeric=0, n_mc=1)
        assert [r["post_id"] for r in worst] == [20]

    def test_peer_score_beats_brier_when_both_present(self):
        # Record A has worse Brier but better peer (crowd did even worse). Record B
        # has better Brier but worse peer (crowd beat us). Peer ranking should pick B first.
        a = _binary_record(1, 0.10, True)  # Brier = 0.81
        a["metaculus_scores"] = {"peer_score": -5.0}
        b = _binary_record(2, 0.30, True)  # Brier = 0.49, but peer -50 (worse vs crowd)
        b["metaculus_scores"] = {"peer_score": -50.0}
        worst = select_worst_misses([a, b], n_binary=2, n_numeric=0, n_mc=0)
        assert [r["post_id"] for r in worst] == [2, 1]

    def test_falls_back_to_brier_when_peer_missing(self):
        a = _binary_record(1, 0.05, True)  # Brier = 0.9025 — worst
        b = _binary_record(2, 0.50, True)  # Brier = 0.25
        # Neither has metaculus_scores → must use fallback Brier ordering.
        worst = select_worst_misses([a, b], n_binary=2, n_numeric=0, n_mc=0)
        assert [r["post_id"] for r in worst] == [1, 2]

    def test_peer_ranks_across_question_types_within_same_bucket(self):
        # A binary with very negative peer (big crowd regret) should beat a
        # binary with mild peer, regardless of absolute Brier difference.
        mild = _binary_record(1, 0.45, True)
        mild["metaculus_scores"] = {"peer_score": -1.0}
        severe = _binary_record(2, 0.40, True)
        severe["metaculus_scores"] = {"peer_score": -80.0}
        worst = select_worst_misses([mild, severe], n_binary=1, n_numeric=0, n_mc=0)
        assert worst[0]["post_id"] == 2

    def test_extra_post_ids_appended_deduplicated(self):
        # Extras that aren't in the auto-selected top-N should be appended;
        # extras already present should not be duplicated.
        auto_pick = _binary_record(1, 0.10, True)  # Brier 0.81 — will be picked
        auto_pick["metaculus_scores"] = {"peer_score": -60.0}
        minor = _binary_record(2, 0.40, True)
        minor["metaculus_scores"] = {"peer_score": -5.0}
        extra_only = _binary_record(3, 0.45, True)
        extra_only["metaculus_scores"] = {"peer_score": -2.0}

        # n_binary=1 so only post 1 is auto-picked; 3 is added via extras;
        # 1 is also in extras list but must not duplicate.
        worst = select_worst_misses(
            [auto_pick, minor, extra_only],
            n_binary=1,
            n_numeric=0,
            n_mc=0,
            extra_post_ids=[1, 3],
        )
        pids = [r["post_id"] for r in worst]
        assert pids == [1, 3]  # auto first, then new extra; no dupes

    def test_extra_post_ids_missing_record_is_skipped(self):
        rec = _binary_record(1, 0.10, True)
        rec["metaculus_scores"] = {"peer_score": -10.0}
        # extra_post_ids references a post_id not in records — must not crash
        worst = select_worst_misses([rec], n_binary=1, n_numeric=0, n_mc=0, extra_post_ids=[999])
        assert [r["post_id"] for r in worst] == [1]


class TestRankOurModelsByAccuracy:
    def test_ranks_binary_per_model_forecasts_closest_first(self):
        rec = _binary_record(
            1,
            0.2,
            True,
            per_model={"gpt-5.2": "80%", "claude-opus-4.5": "10%", "gemini-3.1": "50%"},
        )
        ranked = rank_our_models_by_accuracy(rec)
        assert [r["model"] for r in ranked] == ["gpt-5.2", "gemini-3.1", "claude-opus-4.5"]
        assert ranked[0]["prob"] == pytest.approx(0.80)
        # Brier: (0.8-1)^2=0.04, (0.5-1)^2=0.25, (0.1-1)^2=0.81
        assert ranked[0]["score"] == pytest.approx(0.04)

    def test_handles_missing_per_model(self):
        rec = _binary_record(1, 0.2, True, per_model={})
        assert rank_our_models_by_accuracy(rec) == []

    def test_skips_unparseable_values(self):
        rec = _binary_record(
            1,
            0.2,
            True,
            per_model={"gpt-5.2": "80%", "malformed": "not-a-number", "claude": "60%"},
        )
        ranked = rank_our_models_by_accuracy(rec)
        pids = [r["model"] for r in ranked]
        assert "malformed" not in pids
        assert set(pids) == {"gpt-5.2", "claude"}


class TestRankNumericOwnGrid:
    """Per-member numeric CDFs must be rebuilt on the QUESTION's own grid, not the
    201-point default: a coarse discrete question scored on 201 points is compared
    against a 1/200 baseline instead of its own (up to 85 log pts on an 11-point
    grid, always inflating good coarse-grid scores)."""

    _MEMBERS: ClassVar[dict[str, list[tuple[float, float]]]] = {
        "model-a": [(2.5, 0.4), (10.0, 0.6), (50.0, 1.2), (90.0, 2.0), (97.5, 2.8)],
        "model-b": [(2.5, 0.5), (10.0, 0.7), (50.0, 1.3), (90.0, 2.1), (97.5, 2.9)],
    }

    def _discrete_record(self, cdf_size: int) -> dict:
        return {
            "post_id": 1,
            "type": "discrete",
            "resolution_parsed": 1.0,
            "scaling": {
                "range_min": 0.0,
                "range_max": float(cdf_size - 1),
                "zero_point": None,
                "inbound_outcome_count": cdf_size - 1,
            },
            "open_lower_bound": False,
            "open_upper_bound": False,
            "per_model_numeric_percentiles": self._MEMBERS,
        }

    def _expected_score(self, record: dict, num_points: int) -> float:
        min_step, max_step = grid_step_constraints(num_points)
        cdf, _ = generate_pchip_cdf(
            {float(p): float(v) for p, v in self._MEMBERS["model-a"]},
            open_upper_bound=False,
            open_lower_bound=False,
            upper_bound=record["scaling"]["range_max"],
            lower_bound=record["scaling"]["range_min"],
            zero_point=None,
            min_step=min_step,
            max_step=max_step,
            num_points=num_points,
        )
        return numeric_log_score(
            cdf,
            1.0,
            record["scaling"]["range_min"],
            record["scaling"]["range_max"],
            open_lower_bound=False,
            open_upper_bound=False,
            zero_point=None,
        )

    def test_coarse_discrete_scores_on_its_own_grid(self):
        record = self._discrete_record(42)
        ranked = rank_our_models_by_accuracy(record)
        assert {r["model"] for r in ranked} == {"model-a", "model-b"}
        by_model = {r["model"]: r["score"] for r in ranked}

        own_grid = self._expected_score(record, 42)
        grid_201 = self._expected_score(record, 201)
        assert by_model["model-a"] == pytest.approx(own_grid, abs=1e-9)
        # The pre-fix behavior (201-point default) produces a materially different —
        # and on a good concentrated forecast, inflated — score.
        assert abs(by_model["model-a"] - grid_201) > 1.0
        assert grid_201 > own_grid


class TestFormatOurPredictionMultipleChoice:
    """The MC branch of the audit report's prediction column: the highest-probability
    options first, truncated to three with an explicit ellipsis so a wide ballot can't
    silently print as if it were the whole distribution."""

    def test_ballot_wider_than_three_is_truncated_with_an_ellipsis(self):
        rendered = _format_our_prediction(
            {
                "type": "multiple_choice",
                "options": ["A", "B", "C", "D"],
                "our_forecast_values": [0.10, 0.50, 0.15, 0.25],
            }
        )
        assert rendered == "B=50.0%, D=25.0%, C=15.0%, ..."

    def test_three_option_ballot_has_no_ellipsis(self):
        rendered = _format_our_prediction(
            {"type": "multiple_choice", "options": ["A", "B", "C"], "our_forecast_values": [0.2, 0.5, 0.3]}
        )
        assert rendered == "B=50.0%, C=30.0%, A=20.0%"

    def test_option_count_mismatch_falls_back_to_raw_values(self):
        rendered = _format_our_prediction(
            {"type": "multiple_choice", "options": ["A", "B", "C"], "our_forecast_values": [0.5, 0.5]}
        )
        assert rendered == "[0.5, 0.5]"


class TestEmitSynthesisSpreadOrdering:
    def test_high_spread_uses_prob_range_not_rank_order(self, tmp_path):
        # Guard against a bug where spread = ranked[-1].prob - ranked[0].prob.
        # When question resolves YES and the best model said 13% while the
        # worst said 5%, Brier-ranking puts 13 first and 5 last, so
        # ranked[-1] - ranked[0] = -8pp. Spread must be absolute: 8pp.
        rec = _binary_record(
            43131,
            prob_yes=0.065,
            resolution=True,
            title="Opus release question",
            per_model={"gpt-5.2": "13%", "gemini": "5%", "claude": "7%"},
        )
        ranked = rank_our_models_by_accuracy(rec)
        out = tmp_path / "synthesis.md"
        emit_synthesis([{"record": rec, "ranked": ranked}], out)
        spread_values = _percentage_point_values(out.read_text())
        assert 8.0 in spread_values
        assert -8.0 not in spread_values


class TestEmitSynthesisMixedCohort:
    """Phase 0 added numeric ranking via _rank_numeric, which produces entries
    with ``percentiles`` instead of ``prob``. The high-spread section was
    binary-only; passing a mixed binary+numeric cohort previously raised
    ``KeyError: 'prob'``. The fix is a type-aware skip in the spread-section
    loop. This test locks the fix.
    """

    def test_mixed_binary_and_numeric_does_not_raise(self, tmp_path):
        binary_rec = _binary_record(
            41001,
            prob_yes=0.2,
            resolution=True,
            title="binary q",
            per_model={"gpt-5.2": "13%", "claude": "20%"},
        )
        per_model_percentiles = {
            "gpt-5.2": [(10.0, 40.0), (50.0, 50.0), (90.0, 60.0)],
            "claude": [(10.0, 30.0), (50.0, 45.0), (90.0, 55.0)],
        }
        numeric_rec = _numeric_record(41002, resolution=50.0, per_model_percentiles=per_model_percentiles)

        binary_ranked = rank_our_models_by_accuracy(binary_rec)
        numeric_ranked = rank_our_models_by_accuracy(numeric_rec)

        # Mixed cohort: should NOT raise KeyError.
        out = tmp_path / "synthesis.md"
        emit_synthesis(
            [
                {"record": binary_rec, "ranked": binary_ranked},
                {"record": numeric_rec, "ranked": numeric_ranked},
            ],
            out,
        )
        report_post_ids = [row[0] for row in _markdown_table_rows(out.read_text()) if row[0].isdecimal()]
        assert str(binary_rec["post_id"]) in report_post_ids
        assert str(numeric_rec["post_id"]) not in report_post_ids


class TestEmitMissMarkdown:
    """Exercises audit.emit_miss_markdown — the per-question audit file."""

    def test_emits_question_identity_fields(self, tmp_path):
        rec = _binary_record(
            1234,
            prob_yes=0.10,
            resolution=True,
            title="Example question",
            per_model={"gpt-5.5": "15%", "claude-opus-4.7": "25%"},
            nr_forecasters=50,
        )
        rec["_cohort"] = "Q2"
        rec["was_stacked"] = True
        rec["comment_text"] = "*Forecaster 1 (gpt-5.5)*: 15%\n*Forecaster 2 (claude-opus-4.7)*: 25%\n"
        ranked = rank_our_models_by_accuracy(rec)
        per_model_reasoning = {
            "gpt-5.5": "GPT reasoned carefully.",
            "claude-opus-4.7": "Claude took a different angle.",
        }

        out_path = tmp_path / "miss_1234.md"
        emit_miss_markdown(rec, ranked, per_model_reasoning, audit_dir=tmp_path, out_path=out_path)
        content = out_path.read_text()
        fields = _markdown_fields(content)
        title = next(line[2:] for line in content.splitlines() if line.startswith("# "))

        assert title == rec["title"]
        assert fields["post_id"] == str(rec["post_id"])
        assert fields["cohort"] == rec["_cohort"]
        assert fields["type"] == rec["type"]
        assert fields["was_stacked"] == str(rec["was_stacked"])

    def test_was_stacked_unknown_when_none(self, tmp_path):
        rec = _binary_record(1, 0.3, True, per_model={})
        rec["was_stacked"] = None
        out_path = tmp_path / "miss.md"
        emit_miss_markdown(rec, ranked_models=[], per_model_reasoning={}, audit_dir=tmp_path, out_path=out_path)
        assert _stacked_state(out_path.read_text()) is None

    def test_was_stacked_false_is_retained(self, tmp_path):
        rec = _binary_record(1, 0.3, True, per_model={})
        rec["was_stacked"] = False
        out_path = tmp_path / "miss.md"
        emit_miss_markdown(rec, ranked_models=[], per_model_reasoning={}, audit_dir=tmp_path, out_path=out_path)
        assert _stacked_state(out_path.read_text()) is rec["was_stacked"]

    def test_nr_forecasters_three_render_states(self, tmp_path):
        """A real count renders literally, None renders n/a, and the archived 0 renders
        as unknown: every pre-2026-08-25 record carries a fabricated 0 (the collector
        read the field off the question dict, which never carries it), and a bare "0"
        would state an empty crowd nobody measured — on a question this bot itself
        forecast on, a genuine zero cannot occur.
        """
        rendered_counts = {}
        for crowd in (50, None, 0):
            rec = _binary_record(1, 0.3, True, per_model={}, nr_forecasters=crowd)
            out_path = tmp_path / "miss.md"
            emit_miss_markdown(rec, ranked_models=[], per_model_reasoning={}, audit_dir=tmp_path, out_path=out_path)
            rendered_counts[crowd] = _markdown_fields(out_path.read_text())["nr_forecasters"]

        assert int(rendered_counts[50]) == 50
        assert rendered_counts[None] != rendered_counts[0]
        assert rendered_counts[0] != "0"

    def test_selects_external_comment_with_multiple_body_lines(self, tmp_path):
        rec = _binary_record(4242, 0.1, True, per_model={}, title="X")
        ext_dir = tmp_path / EXTERNAL_COMMENTS_DIRNAME
        ext_dir.mkdir()
        curated = "COMMENT_ONE\n\nCOMMENT_TWO\n"
        (ext_dir / "4242.md").write_text(curated)

        selected = audit._load_external_comments(rec["post_id"], tmp_path)

        assert selected is not None
        assert len(selected.splitlines()) > 2

    def test_skips_placeholder_external_comment(self, tmp_path):
        rec = _binary_record(9999, 0.1, True, per_model={})
        ext_dir = tmp_path / EXTERNAL_COMMENTS_DIRNAME
        ext_dir.mkdir()
        (ext_dir / "9999.md").write_text("<!-- PLACEHOLDER -->\n# foo\n")

        assert audit._load_external_comments(rec["post_id"], tmp_path) is None

    def test_reports_when_summary_model_reasoning_is_missing(self, tmp_path):
        # When the comment summary lists a model but the reasoning dict doesn't
        # have a corresponding entry (e.g., because Metaculus truncated the
        # comment at COMMENT_CHAR_LIMIT and dropped the rationale), a caution
        # line should be emitted so the reader knows the audit is partial.
        rec = _binary_record(
            55,
            0.1,
            True,
            per_model={"gpt-5.5": "20%", "claude-opus-4.7": "30%"},
        )
        rec["comment_text"] = "*Forecaster 1 (gpt-5.5)*: 20%\n*Forecaster 2 (claude-opus-4.7)*: 30%\n"
        # Only gpt-5.5 has prose; claude-opus-4.7 is missing.
        per_model_reasoning = {"gpt-5.5": "Body."}

        out_path = tmp_path / "miss_55.md"
        emit_miss_markdown(
            rec, ranked_models=[], per_model_reasoning=per_model_reasoning, audit_dir=tmp_path, out_path=out_path
        )
        warning_lines = [line for line in out_path.read_text().splitlines() if line.startswith("> ")]
        assert len(warning_lines) == 1

    def test_no_truncation_warning_when_all_summary_models_present(self, tmp_path):
        rec = _binary_record(
            56,
            0.1,
            True,
            per_model={"gpt-5.5": "20%"},
        )
        rec["comment_text"] = "*Forecaster 1 (gpt-5.5)*: 20%\n"
        per_model_reasoning = {"gpt-5.5": "Body."}
        out_path = tmp_path / "miss_56.md"
        emit_miss_markdown(
            rec, ranked_models=[], per_model_reasoning=per_model_reasoning, audit_dir=tmp_path, out_path=out_path
        )
        warning_lines = [line for line in out_path.read_text().splitlines() if line.startswith("> ")]
        assert warning_lines == []


class TestEmitExternalCommentStub:
    """Exercises audit.emit_external_comment_stub — the placeholder file."""

    def test_creates_placeholder_when_missing(self, tmp_path):
        rec = _binary_record(321, 0.1, True, title="Pending question")
        out_path = tmp_path / "321.md"
        assert not out_path.exists()

        emit_external_comment_stub(rec, out_path)
        assert out_path.is_file()
        assert out_path.stat().st_size > 0
        fields = _markdown_fields(out_path.read_text())
        assert fields["URL"] == f"https://www.metaculus.com/questions/{rec['post_id']}/"
        assert fields["Resolved"]
        assert audit._load_external_comments(rec["post_id"], out_path.parent) is None

    def test_does_not_overwrite_existing_curated_file(self, tmp_path):
        # Early-return is load-bearing: once a human has pasted real comments,
        # subsequent audit runs MUST NOT clobber that work.
        rec = _binary_record(321, 0.1, True)
        out_path = tmp_path / "321.md"
        curated = "# Curated notes\n\n- post_id: 321\n- note_id: keep-me\n"
        out_path.write_text(curated)

        emit_external_comment_stub(rec, out_path)
        fields = _markdown_fields(out_path.read_text())
        assert fields["post_id"] == "321"
        assert fields["note_id"] == "keep-me"


class TestEmitCombinedReport:
    """Exercises audit.emit_combined_report — the merged output file."""

    def _prepare_miss_files(self, tmp_path, post_ids: list[int]) -> tuple[list[dict], list]:
        entries: list[dict] = []
        paths: list = []
        for i, pid in enumerate(post_ids):
            rec = _binary_record(pid, 0.10 + 0.05 * i, True, title=f"Question {pid}")
            rec["_cohort"] = "Q2"
            ranked = rank_our_models_by_accuracy(rec)
            path = tmp_path / f"miss_{pid}.md"
            emit_miss_markdown(rec, ranked, per_model_reasoning={}, audit_dir=tmp_path, out_path=path)
            entries.append({"record": rec, "ranked": ranked})
            paths.append(path)
        return entries, paths

    def test_toc_anchors_match_body_anchors(self, tmp_path):
        entries, miss_paths = self._prepare_miss_files(tmp_path, [111, 222])
        synthesis_path = tmp_path / "synthesis.md"
        emit_synthesis(entries, synthesis_path)
        combined_path = tmp_path / "combined.md"
        emit_combined_report(entries, miss_paths, synthesis_path, combined_path)

        content = combined_path.read_text()
        toc_ids, anchor_ids = _navigation_ids(content)
        expected_ids = [f"miss-{entry['record']['post_id']}" for entry in entries] + ["synthesis"]

        assert toc_ids == expected_ids
        assert anchor_ids == expected_ids

    def test_ordering_matches_input_order(self, tmp_path):
        # emit_combined_report zips entries + miss_paths in input order. The
        # selection logic (not under test here) is responsible for ordering;
        # this function preserves that ordering verbatim.
        # Deliberately pass them in a specific order to confirm it's preserved.
        entries, miss_paths = self._prepare_miss_files(tmp_path, [555, 111, 333])
        synthesis_path = tmp_path / "synthesis.md"
        emit_synthesis(entries, synthesis_path)
        combined_path = tmp_path / "combined.md"
        emit_combined_report(entries, miss_paths, synthesis_path, combined_path)

        content = combined_path.read_text()
        toc_ids, anchor_ids = _navigation_ids(content)
        expected_ids = [f"miss-{entry['record']['post_id']}" for entry in entries] + ["synthesis"]

        assert toc_ids == expected_ids
        assert anchor_ids == expected_ids


# ---------------------------------------------------------------------------
# Helpers for new (Phase 0) tests below.
# ---------------------------------------------------------------------------


def _numeric_record(
    post_id: int,
    resolution: float | str,
    per_model_percentiles: dict[str, list[Any]] | None = None,
    *,
    lower_bound: float = 0.0,
    upper_bound: float = 100.0,
    open_lower: bool = False,
    open_upper: bool = False,
    zero_point: float | None = None,
    q_type: str = "numeric",
    numeric_log_score: float | None = 0.0,
    title: str | None = None,
) -> dict:
    return {
        "post_id": post_id,
        "type": q_type,
        "title": title or f"Q{post_id}",
        "resolution_raw": str(resolution),
        "resolution_parsed": resolution,
        "our_prob_yes": None,
        "our_forecast_values": [i / 200 for i in range(201)],
        "per_model_forecasts": {},
        "per_model_numeric_percentiles": per_model_percentiles or {},
        "scaling": {"range_min": lower_bound, "range_max": upper_bound, "zero_point": zero_point},
        "open_lower_bound": open_lower,
        "open_upper_bound": open_upper,
        "options": None,
        "comment_text": "",
        "brier_score": None,
        "log_score": None,
        "numeric_log_score": numeric_log_score,
        "mc_log_score": None,
        "metadata": {"category": None, "nr_forecasters": 0},
    }


# ---------------------------------------------------------------------------
# select_cohort: best mode (Change 2)
# ---------------------------------------------------------------------------


class TestSelectCohortBest:
    def test_best_mode_takes_highest_peer_first(self):
        a = _binary_record(1, 0.10, True)  # Brier 0.81 — but huge POSITIVE peer
        a["metaculus_scores"] = {"peer_score": 80.0}
        b = _binary_record(2, 0.95, True)  # Brier 0.0025, mild peer
        b["metaculus_scores"] = {"peer_score": 5.0}
        c = _binary_record(3, 0.5, True)
        c["metaculus_scores"] = {"peer_score": -5.0}
        result = select_cohort([a, b, c], mode="best", n_binary=2, n_numeric=0, n_mc=0)
        assert [r["post_id"] for r in result] == [1, 2]

    def test_best_mode_falls_back_to_lowest_brier_when_peer_missing(self):
        a = _binary_record(1, 0.05, True)  # Brier 0.9025 — worst hit
        b = _binary_record(2, 0.95, True)  # Brier 0.0025 — best hit
        c = _binary_record(3, 0.50, True)  # Brier 0.25
        result = select_cohort([a, b, c], mode="best", n_binary=2, n_numeric=0, n_mc=0)
        assert [r["post_id"] for r in result] == [2, 3]

    def test_best_mode_numeric_falls_back_to_highest_log_score_when_peer_missing(self):
        # _numeric_record's default has no metaculus_scores → no peer_score, so
        # _rank_key's best-mode fallback path (sort descending by
        # numeric_log_score) is what's exercised here. Locks the fallback.
        rs = [
            _numeric_record(10, resolution=50.0, numeric_log_score=-30.0),
            _numeric_record(11, resolution=50.0, numeric_log_score=20.0),
            _numeric_record(12, resolution=50.0, numeric_log_score=5.0),
        ]
        result = select_cohort(rs, mode="best", n_binary=0, n_numeric=2, n_mc=0)
        assert [r["post_id"] for r in result] == [11, 12]

    def test_best_mode_numeric_with_peer_score_takes_highest_peer(self):
        # Sibling to the fallback test above: when peer_score is populated, it
        # wins over the numeric_log_score fallback (peer is more comparable
        # across question types and accounts for difficulty).
        a = _numeric_record(20, resolution=50.0, numeric_log_score=-30.0)
        a["metaculus_scores"] = {"peer_score": 80.0}  # great peer despite bad raw log
        b = _numeric_record(21, resolution=50.0, numeric_log_score=20.0)
        b["metaculus_scores"] = {"peer_score": -5.0}
        c = _numeric_record(22, resolution=50.0, numeric_log_score=5.0)
        c["metaculus_scores"] = {"peer_score": 10.0}
        result = select_cohort([a, b, c], mode="best", n_binary=0, n_numeric=2, n_mc=0)
        # peer_score order desc: a(80) > c(10) > b(-5)
        assert [r["post_id"] for r in result] == [20, 22]

    def test_best_mode_extra_post_ids_appended(self):
        auto = _binary_record(1, 0.95, True)  # auto-picked best
        auto["metaculus_scores"] = {"peer_score": 50.0}
        weak = _binary_record(2, 0.3, True)
        weak["metaculus_scores"] = {"peer_score": -10.0}
        extra = _binary_record(3, 0.6, True)
        extra["metaculus_scores"] = {"peer_score": -2.0}
        result = select_cohort(
            [auto, weak, extra],
            mode="best",
            n_binary=1,
            n_numeric=0,
            n_mc=0,
            extra_post_ids=[3],
        )
        assert [r["post_id"] for r in result] == [1, 3]


# ---------------------------------------------------------------------------
# select_cohort: middle mode (Change 2)
# ---------------------------------------------------------------------------


class TestSelectCohortMiddle:
    def _spread_records(self) -> list[dict]:
        # 20 binary records, peer_score from -19 to 0 (one each), so the
        # 20-80 percentile band will contain peer_scores roughly -16..-3.
        records = []
        for i in range(20):
            r = _binary_record(i, 0.5, True)
            r["metaculus_scores"] = {"peer_score": -float(i)}
            records.append(r)
        return records

    def test_middle_mode_excludes_top_and_bottom_extremes(self):
        records = self._spread_records()
        # Middle 60% of 20 = 12 records. We sample 5 from those 12.
        # The four most-negative (worst tail, post_ids 16..19) and four most-
        # positive (best tail, post_ids 0..3) must be excluded.
        result = select_cohort(records, mode="middle", n_binary=5, n_numeric=0, n_mc=0, seed=42)
        pids = {r["post_id"] for r in result}
        forbidden_extremes = {0, 1, 2, 3, 16, 17, 18, 19}
        assert pids.isdisjoint(forbidden_extremes)
        assert len(pids) == 5

    def test_middle_mode_reproducible_under_same_seed(self):
        records = self._spread_records()
        a = select_cohort(records, mode="middle", n_binary=5, n_numeric=0, n_mc=0, seed=42)
        b = select_cohort(records, mode="middle", n_binary=5, n_numeric=0, n_mc=0, seed=42)
        assert [r["post_id"] for r in a] == [r["post_id"] for r in b]

    def test_middle_mode_different_seed_gives_different_sample(self):
        records = self._spread_records()
        a = select_cohort(records, mode="middle", n_binary=5, n_numeric=0, n_mc=0, seed=42)
        b = select_cohort(records, mode="middle", n_binary=5, n_numeric=0, n_mc=0, seed=1)
        assert [r["post_id"] for r in a] != [r["post_id"] for r in b]

    def test_middle_mode_respects_n_binary_n_numeric_n_mc(self):
        binaries = []
        for i in range(20):
            r = _binary_record(i, 0.5, True)
            r["metaculus_scores"] = {"peer_score": -float(i)}
            binaries.append(r)
        numerics = []
        for i in range(20):
            r = _numeric_record(100 + i, resolution=50.0, numeric_log_score=-float(i))
            r["metaculus_scores"] = {"peer_score": -float(i)}
            numerics.append(r)
        mcs = []
        for i in range(20):
            r = {
                "post_id": 200 + i,
                "type": "multiple_choice",
                "mc_log_score": -float(i),
                "brier_score": None,
                "numeric_log_score": None,
                "metaculus_scores": {"peer_score": -float(i)},
            }
            mcs.append(r)
        result = select_cohort(binaries + numerics + mcs, mode="middle", n_binary=3, n_numeric=2, n_mc=1, seed=42)
        type_counts: dict[str, int] = {}
        for r in result:
            type_counts[r["type"]] = type_counts.get(r["type"], 0) + 1
        assert type_counts.get("binary", 0) == 3
        assert type_counts.get("numeric", 0) == 2
        assert type_counts.get("multiple_choice", 0) == 1

    def test_middle_mode_returns_empty_when_no_peer_scores(self):
        # Middle mode is peer-score-anchored — records without peer_score
        # have no "middle" to land in. The cohort should be empty (not raise).
        records = []
        for i in range(10):
            r = _binary_record(i, 0.5, True)
            # No metaculus_scores → no peer_score
            records.append(r)
        result = select_cohort(records, mode="middle", n_binary=5, n_numeric=0, n_mc=0, seed=42)
        assert result == []

    def test_middle_mode_handles_small_n_without_crashing(self):
        # 3 records: lower_idx = int(0.2*3) = 0, upper_idx = int(0.8*3) = 2,
        # so middle = records[0:2] (2 records). Sample 5 from a pool of 2 must
        # not raise — `min(n_binary, len(pool))` caps the request.
        records = []
        for i in range(3):
            r = _binary_record(i, 0.5, True)
            r["metaculus_scores"] = {"peer_score": -float(i)}
            records.append(r)
        result = select_cohort(records, mode="middle", n_binary=5, n_numeric=0, n_mc=0, seed=42)
        # Must not raise; result is bounded by the middle-band size.
        assert len(result) <= 2

    def test_middle_mode_n_larger_than_pool_returns_pool_size(self):
        # When n_binary > middle-band size, we get the whole band, no crash.
        records = []
        for i in range(10):
            r = _binary_record(i, 0.5, True)
            r["metaculus_scores"] = {"peer_score": -float(i)}
            records.append(r)
        # Middle 60% of 10 = 6 records. Asking for 20 should return ≤6.
        result = select_cohort(records, mode="middle", n_binary=20, n_numeric=0, n_mc=0, seed=42)
        assert 1 <= len(result) <= 6


class TestSpotPeerIsThePrimaryRankingKey:
    """The tournament ranks on spot peer; ``peer_score`` is that quantity scaled by
    coverage, so it orders records partly by how early each was submitted. These tests
    pin the preference and the tier separation that stops the two interleaving.
    """

    def test_spot_peer_decides_the_order_when_both_fields_are_present(self):
        # `mild` looks worst on coverage-scaled peer but is the BETTER spot-peer record.
        # Ranking on peer would invert the pair, which is the bug this pins.
        mild = _binary_record(1, 0.45, True)
        mild["metaculus_scores"] = {"spot_peer_score": -5.0, "peer_score": -40.0}
        severe = _binary_record(2, 0.40, True)
        severe["metaculus_scores"] = {"spot_peer_score": -38.8, "peer_score": -15.0}
        worst = select_worst_misses([mild, severe], n_binary=2, n_numeric=0, n_mc=0)
        assert [r["post_id"] for r in worst] == [2, 1]

    def test_best_mode_also_ranks_on_spot_peer(self):
        good_spot = _binary_record(1, 0.90, True)
        good_spot["metaculus_scores"] = {"spot_peer_score": 40.0, "peer_score": 1.0}
        good_peer = _binary_record(2, 0.90, True)
        good_peer["metaculus_scores"] = {"spot_peer_score": 2.0, "peer_score": 60.0}
        best = select_cohort([good_peer, good_spot], mode="best", n_binary=2, n_numeric=0, n_mc=0)
        assert [r["post_id"] for r in best] == [1, 2]

    def test_a_peer_only_record_never_interleaves_with_spot_scored_ones(self):
        """Spot and coverage-scaled peer are different quantities, so a peer-only record
        sorts in its own tier behind every spot-scored one rather than being compared to
        them numerically. Here the peer-only record's -90 would otherwise rank worst."""
        spot_bad = _binary_record(1, 0.40, True)
        spot_bad["metaculus_scores"] = {"spot_peer_score": -30.0}
        spot_mild = _binary_record(2, 0.45, True)
        spot_mild["metaculus_scores"] = {"spot_peer_score": -1.0}
        peer_only = _binary_record(3, 0.40, True)
        peer_only["metaculus_scores"] = {"peer_score": -90.0}
        worst = select_worst_misses([spot_mild, peer_only, spot_bad], n_binary=3, n_numeric=0, n_mc=0)
        assert [r["post_id"] for r in worst] == [1, 2, 3]

    def test_peer_only_cohorts_still_rank_on_peer(self):
        """Records pulled before spot peer was captured must not silently drop to the
        Brier fallback — coverage-scaled peer still beats an unadjusted Brier."""
        mild = _binary_record(1, 0.45, True)
        mild["metaculus_scores"] = {"peer_score": -1.0}
        severe = _binary_record(2, 0.40, True)
        severe["metaculus_scores"] = {"peer_score": -80.0}
        worst = select_worst_misses([mild, severe], n_binary=1, n_numeric=0, n_mc=0)
        assert worst[0]["post_id"] == 2

    def test_middle_mode_bands_on_spot_peer(self):
        """Peer is deliberately anti-correlated with spot here, so a peer-banded cohort
        would return the complementary set."""
        records = []
        for i in range(10):
            r = _binary_record(i, 0.5, True)
            r["metaculus_scores"] = {"spot_peer_score": float(i), "peer_score": float(-i)}
            records.append(r)
        result = select_cohort(records, mode="middle", n_binary=10, n_numeric=0, n_mc=0, seed=42)
        # Spot-banded middle 60% of 0..9 is spot 2..7; peer-banded would be spot 2..7's
        # complement mirrored, i.e. it would admit 8 and 9.
        assert {r["post_id"] for r in result} == {2, 3, 4, 5, 6, 7}

    def test_middle_mode_drops_peer_only_records_rather_than_banding_two_quantities(self):
        """A mixed cohort bands on spot alone. The peer-only records have no spot value to
        place in the percentile band, and inserting them by their peer value would move the
        band's own 20/80 edges using numbers from a different scale."""
        records = []
        for i in range(10):
            r = _binary_record(i, 0.5, True)
            r["metaculus_scores"] = {"spot_peer_score": float(i)}
            records.append(r)
        peer_only = _binary_record(99, 0.5, True)
        peer_only["metaculus_scores"] = {"peer_score": 4.0}  # would land mid-band on value
        result = select_cohort([*records, peer_only], mode="middle", n_binary=20, n_numeric=0, n_mc=0, seed=42)
        assert 99 not in {r["post_id"] for r in result}
        assert {r["post_id"] for r in result} == {2, 3, 4, 5, 6, 7}

    def test_middle_mode_warns_when_it_has_to_band_on_coverage_scaled_peer(self, caplog):
        records = []
        for i in range(10):
            r = _binary_record(i, 0.5, True)
            r["metaculus_scores"] = {"peer_score": -float(i)}
            records.append(r)
        with caplog.at_level(logging.WARNING):
            result = select_cohort(records, mode="middle", n_binary=10, n_numeric=0, n_mc=0, seed=42)
        assert len(result) == 6
        # Keyed on _middle_band's own marker + producing logger: log_ranking_score_sources
        # emits a sibling "coverage-scaled" WARN first, which used to satisfy this test
        # even with the _middle_band WARN deleted.
        assert any(
            r.name == "metaculus_bot.performance_analysis.audit" and "MIDDLE_BAND_PEER_FALLBACK" in r.message
            for r in caplog.records
            if r.levelno == logging.WARNING
        )

    def test_middle_mode_warns_with_the_count_it_dropped(self, caplog):
        """The drop itself must be logged by _middle_band — it is the only place that
        knows the count, and nothing else records that a peer-only record entered no
        tier at all."""
        records = []
        for i in range(10):
            r = _binary_record(i, 0.5, True)
            r["metaculus_scores"] = {"spot_peer_score": float(i)}
            records.append(r)
        peer_only = _binary_record(99, 0.5, True)
        peer_only["metaculus_scores"] = {"peer_score": 4.0}
        with caplog.at_level(logging.WARNING):
            result = select_cohort([*records, peer_only], mode="middle", n_binary=20, n_numeric=0, n_mc=0, seed=42)
        assert len(result) == 6
        assert any(
            r.name == "metaculus_bot.performance_analysis.audit" and "MIDDLE_BAND_DROPPED_UNSCORED" in r.message
            for r in caplog.records
            if r.levelno == logging.WARNING
        )

    def test_middle_mode_all_spot_cohort_emits_no_drop_warning(self, caplog):
        records = []
        for i in range(10):
            r = _binary_record(i, 0.5, True)
            r["metaculus_scores"] = {"spot_peer_score": float(i)}
            records.append(r)
        with caplog.at_level(logging.WARNING):
            select_cohort(records, mode="middle", n_binary=10, n_numeric=0, n_mc=0, seed=42)
        audit_warnings = [r for r in caplog.records if r.levelno == logging.WARNING and r.name.endswith(".audit")]
        assert audit_warnings == []


class TestSelectCohortValidation:
    def test_invalid_mode_raises_value_error(self):
        # cast() to defeat the Literal type so the runtime guard is reachable
        # in the test (otherwise the type checker rejects "random" at edit time).
        bad_mode = cast(Any, "random")
        with pytest.raises(ValueError, match=r".+"):
            select_cohort([], mode=bad_mode)


# ---------------------------------------------------------------------------
# rank_our_models_by_accuracy: numeric / discrete (Change 1)
# ---------------------------------------------------------------------------


class TestRankNumericPerModel:
    def test_numeric_record_ranks_truth_centered_first(self):
        # Three models against resolution=50. The model centered on truth
        # must rank first (robust by symmetry); the relative order of the
        # two off-center models depends on PCHIP construction details +
        # asymmetric log-score weighting, so we don't pin it. Instead we
        # check that all three models are present and that the truth-
        # centered one is best.
        per_model = {
            "tight_around_truth": [(10, 45.0), (50, 50.0), (90, 55.0)],
            "tight_around_80": [(10, 75.0), (50, 80.0), (90, 85.0)],
            "tight_around_10": [(10, 5.0), (50, 10.0), (90, 15.0)],
        }
        rec = _numeric_record(1, resolution=50.0, per_model_percentiles=per_model)
        ranked = rank_our_models_by_accuracy(rec)
        assert ranked[0]["model"] == "tight_around_truth"
        assert {r["model"] for r in ranked} == set(per_model.keys())
        # higher = better, so first beats last
        assert ranked[0]["score"] > ranked[-1]["score"]

    def test_numeric_skips_model_with_only_one_valid_percentile(self):
        per_model = {
            "good": [(10, 45.0), (50, 50.0), (90, 55.0)],
            "broken": [(50, 50.0)],  # only 1 valid percentile -> PCHIP raises
        }
        rec = _numeric_record(1, resolution=50.0, per_model_percentiles=per_model)
        ranked = rank_our_models_by_accuracy(rec)
        assert {r["model"] for r in ranked} == {"good"}

    def test_numeric_above_upper_bound_resolution(self):
        # PCHIP doesn't extrapolate beyond the highest provided percentile, so
        # cdf[-1] (and therefore the residual above-upper-bound mass) is set by
        # the *largest percentile label* given. wide_upper_tail provides P10/
        # P50/P75 → cdf[-1] ≈ 0.75, leaving 25% of probability mass above the
        # upper bound. narrow_upper_tail provides P10/P50/P95 → cdf[-1] ≈ 0.95
        # leaving only 5% above upper. When the question resolves
        # above_upper_bound, the model that left more residual mass up there
        # wins.
        per_model = {
            "narrow_upper_tail": [(10, 5.0), (50, 10.0), (95, 15.0)],
            "wide_upper_tail": [(10, 90.0), (50, 95.0), (75, 99.0)],
        }
        rec = _numeric_record(
            1,
            resolution="above_upper_bound",
            per_model_percentiles=per_model,
            open_upper=True,
            lower_bound=0.0,
            upper_bound=100.0,
        )
        ranked = rank_our_models_by_accuracy(rec)
        assert ranked[0]["model"] == "wide_upper_tail"

    def test_numeric_below_lower_bound_resolution(self):
        per_model = {
            "narrow_low": [(10, 0.5), (50, 1.0), (90, 5.0)],
            "narrow_high": [(10, 90.0), (50, 95.0), (90, 99.0)],
        }
        rec = _numeric_record(
            1,
            resolution="below_lower_bound",
            per_model_percentiles=per_model,
            open_lower=True,
            lower_bound=0.0,
            upper_bound=100.0,
        )
        ranked = rank_our_models_by_accuracy(rec)
        assert ranked[0]["model"] == "narrow_low"

    def test_discrete_type_is_handled(self):
        per_model = {
            "good": [(10, 45.0), (50, 50.0), (90, 55.0)],
            "bad": [(10, 5.0), (50, 10.0), (90, 15.0)],
        }
        rec = _numeric_record(
            1,
            resolution=50.0,
            per_model_percentiles=per_model,
            q_type="discrete",
        )
        ranked = rank_our_models_by_accuracy(rec)
        assert ranked[0]["model"] == "good"

    def test_numeric_returns_empty_when_no_per_model_percentiles(self):
        rec = _numeric_record(1, resolution=50.0, per_model_percentiles={})
        assert rank_our_models_by_accuracy(rec) == []

    def test_numeric_returns_empty_when_resolution_is_none(self):
        per_model = {"good": [(10, 45.0), (50, 50.0), (90, 55.0)]}
        rec = _numeric_record(1, resolution=50.0, per_model_percentiles=per_model)
        rec["resolution_parsed"] = None
        assert rank_our_models_by_accuracy(rec) == []

    def test_numeric_returns_empty_when_bounds_missing(self):
        per_model = {"good": [(10, 45.0), (50, 50.0), (90, 55.0)]}
        rec = _numeric_record(1, resolution=50.0, per_model_percentiles=per_model)
        rec["scaling"] = {"range_min": None, "range_max": None, "zero_point": None}
        assert rank_our_models_by_accuracy(rec) == []

    def test_numeric_raw_field_summarizes_percentiles(self):
        per_model = {"m1": [(10, 25.0), (50, 50.0), (90, 75.0)]}
        rec = _numeric_record(1, resolution=50.0, per_model_percentiles=per_model)
        ranked = rank_our_models_by_accuracy(rec)
        raw = ranked[0]["raw"]
        rendered_values = [float(value) for value in re.findall(r"≈(-?\d+(?:\.\d+)?)", raw)]
        assert rendered_values == [25.0, 50.0, 75.0]

    def test_numeric_skips_model_when_scoring_raises(self, monkeypatch):
        """A member whose CDF scores degenerately is dropped, and the rest still rank.

        Patched on ``member_replay``, where the scoring call now lives.
        """
        per_model = {
            "good": [(10, 45.0), (50, 50.0), (90, 55.0)],
            "bad_score": [(10, 40.0), (50, 50.0), (90, 60.0)],
        }
        rec = _numeric_record(1, resolution=50.0, per_model_percentiles=per_model)

        original = member_replay.numeric_log_score
        call_state = {"call_idx": 0}

        def flaky_score(*args, **kwargs):
            # per_model iterates in insertion order, so "bad_score" is the second call.
            call_state["call_idx"] += 1
            if call_state["call_idx"] == 2:
                raise ValueError("degenerate CDF")
            return original(*args, **kwargs)

        monkeypatch.setattr(member_replay, "numeric_log_score", flaky_score)
        ranked = audit.rank_our_models_by_accuracy(rec)
        models_ranked = [r["model"] for r in ranked]
        assert models_ranked == ["good"]
        assert "bad_score" not in models_ranked


class TestEmitSynthesisFraming:
    def test_passes_dynamic_fields_into_report_structure(self, tmp_path):
        record = _binary_record(
            42,
            prob_yes=0.10,
            resolution=True,
            per_model={"model-a": "15%", "model-b": "25%"},
        )
        ranked = rank_our_models_by_accuracy(record)
        framing = {
            "title": "TITLE_TOKEN",
            "intro_paragraph": "INTRO_TOKEN",
            "cohort_name": "COHORT_TOKEN",
            "tally_best_label": "BEST_TOKEN",
            "tally_worst_label": "WORST_TOKEN",
            "delta_section_label": "DELTA_TOKEN",
            "spread_section_label": "SPREAD_TOKEN",
        }
        out_path = tmp_path / "synthesis.md"
        emit_synthesis([{"record": record, "ranked": ranked}], out_path, framing=framing)
        lines = out_path.read_text().splitlines()
        headings = [line[3:] for line in lines if line.startswith("## ")]
        tally_heading = headings[1].partition("(")[2].removesuffix(")")
        table_header = next(line for line in lines if line.startswith("|"))
        table_fields = [cell.strip() for cell in table_header.strip("|").split("|")]

        assert next(line for line in lines if line) == f"# {framing['title']}"
        assert next(line for line in lines if line and not line.startswith("#")) == framing["intro_paragraph"]
        assert tally_heading == framing["cohort_name"]
        assert table_fields[1:] == [framing["tally_best_label"], framing["tally_worst_label"]]
        assert headings[2] == framing["delta_section_label"]
        assert headings[3] == framing["spread_section_label"]


# ---------------------------------------------------------------------------
# select_worst_misses backward-compat alias (Change 2)
# ---------------------------------------------------------------------------


class TestSelectWorstMissesAlias:
    def test_alias_matches_select_cohort_worst(self):
        records = []
        for i in range(10):
            r = _binary_record(i, 0.10 + 0.05 * i, True)
            r["metaculus_scores"] = {"peer_score": -float(i)}
            records.append(r)
        # extra_post_ids passed through identically.
        a = select_worst_misses(records, n_binary=5, n_numeric=0, n_mc=0, extra_post_ids=[9])
        b = select_cohort(records, mode="worst", n_binary=5, n_numeric=0, n_mc=0, extra_post_ids=[9])
        assert [r["post_id"] for r in a] == [r["post_id"] for r in b]
