"""Replay the ensemble's aggregation rules on resolved questions and compare them with the median.

Every resolved record that a round pull or a tagged round file holds is re-aggregated from its
members' declared forecasts under each rule (``member_replay``'s shared aggregate), log-scored,
and priced against the median in spot-peer points (``spot_peer_delta``). Numeric and discrete
questions form one family, compared on the median, the mean and their 50/50 blend; binary and
multiple choice are compared on the median and the mean. Rows are never pooled across research
source classes. Per source class and family, three cuts: every eligible question, the triple era
(submitted on or after b4e9df0), and the four-member roster. Each cut gets a tail table (mean
score, mean of the worst 10%, minimum), the numeric score-region split, and, when it spans at
least two tournaments and ``MIN_ROWS_FOR_PAIRED_FIT`` questions, the shared hierarchical paired
fit with questions nested in tournaments. Offline and free: ``make aggregation_replay``.
Detail: docs/performance_analysis.md "Aggregation replay".
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from metaculus_bot.numeric.pchip_cdf import build_cdf_value_grid
from metaculus_bot.performance_analysis.cohorts import parse_exclude_qids
from metaculus_bot.performance_analysis.collector import load_dataset
from metaculus_bot.performance_analysis.declared_value_recovery import _parse_probability
from metaculus_bot.performance_analysis.eras import TRIPLE_ERA, era_of, triple_subera_fine_of
from metaculus_bot.performance_analysis.member_replay import (
    NUMERIC_RECORD_TYPES,
    is_replayable,
    member_scoring_inputs,
    replay_solo_score,
    replay_subset_cdf,
    replay_subset_outcome_probability,
    replay_subset_score,
)
from metaculus_bot.performance_analysis.paired_comparison import PairedScoreRow, compare_paired
from metaculus_bot.performance_analysis.posterior_summary import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TUNE
from metaculus_bot.performance_analysis.stacker_detection import base_or_per_model_forecasts, detect_stacker_fired
from metaculus_bot.scoring_common import resolution_to_bucket_index, spot_peer_delta

logger: logging.Logger = logging.getLogger(__name__)

BASE_ARM = "median"
NUMERIC_FAMILY = "numeric"
FAMILY_ARMS: dict[str, tuple[str, ...]] = {
    NUMERIC_FAMILY: (BASE_ARM, "mean", "median_mean_blend"),
    "binary": (BASE_ARM, "mean"),
    "multiple_choice": (BASE_ARM, "mean"),
}
MIN_MEMBERS = 3
FOUR_MEMBER_SUBERA = "fall_four_member"
MIN_ROWS_FOR_PAIRED_FIT = 20
WORST_SHARE = 0.10
WORST_QUESTIONS_SHOWN = 10
SCORE_REGIONS = ("out_of_range", "in_range_lower_tail", "in_range_upper_tail", "centre")
TAIL_PIT = 0.10
WIDTH_QUANTILES = (0.05, 0.95)
EXCLUDED_QUESTION_IDS = parse_exclude_qids("known_bug,degraded_run,partial_degraded")
ANONYMOUS_MODEL = re.compile(r"^Forecaster\s+\d+$", re.IGNORECASE)
PERF_FILE = re.compile(r"^perf_(?P<tournament>.+)\.json$")


@dataclass(frozen=True)
class FitOptions:
    draws: int = DEFAULT_DRAWS
    tune: int = DEFAULT_TUNE
    chains: int = DEFAULT_CHAINS
    allow_diagnostics_warnings: bool = False


def load_records(paths: list[Path]) -> list[dict[str, Any]]:
    """Every record in ``paths``, a later file winning on a repeated question id.

    A record without the bot's comment never replaces one that has it: an incremental round pull
    returns a stub (scores, no comment) for a question an earlier round already holds, and the
    members are recovered from that comment. A record keeps its own ``source_tournament`` (a
    tagged round file carries one); a round pull takes the slug from its ``perf_<slug>.json`` name.
    """
    if not paths:
        raise ValueError("at least one records file is required")
    by_question: dict[str, dict[str, Any]] = {}
    stubs_kept_out = 0
    for path in paths:
        name_match = PERF_FILE.match(path.name)
        for record in load_dataset(str(path)):
            tagged = dict(record)
            if not tagged.get("source_tournament"):
                if name_match is None:
                    raise ValueError(f"{path} has a record with no source_tournament and is not named perf_<slug>.json")
                tagged["source_tournament"] = name_match["tournament"]
            question_id = str(tagged["question_id"])
            earlier = by_question.get(question_id)
            if earlier is not None and earlier.get("comment_text") and not tagged.get("comment_text"):
                stubs_kept_out += 1
                continue
            by_question[question_id] = tagged
    logger.info(
        "Loaded %d questions; %d comment-less stubs did not replace an earlier record", len(by_question), stubs_kept_out
    )
    return list(by_question.values())


def question_family(record: dict[str, Any]) -> str:
    return NUMERIC_FAMILY if record["type"] in NUMERIC_RECORD_TYPES else record["type"]


def named_members(record: dict[str, Any]) -> dict[str, Any]:
    """Each named member's forecast in the form ``member_replay`` aggregates, unscoreable members dropped."""
    if record["type"] in NUMERIC_RECORD_TYPES:
        raw = record.get("per_model_numeric_percentiles") or {}
    else:
        raw = base_or_per_model_forecasts(record)
    members: dict[str, Any] = {}
    for model, value in raw.items():
        if ANONYMOUS_MODEL.fullmatch(str(model)):
            continue
        member = _parse_probability(value) if record["type"] == "binary" and isinstance(value, str) else value
        if member is not None and replay_solo_score(record, member, model=str(model)) is not None:
            members[str(model)] = member
    return members


def build_rows(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One row per eligible question, and the count of every exclusion reason."""
    rows: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    for record in records:
        reason = _exclusion_reason(record)
        if reason is not None:
            exclusions[reason] += 1
            continue
        members = named_members(record)
        if len(members) < MIN_MEMBERS:
            exclusions["fewer_than_three_scoreable_members"] += 1
            continue
        row = _question_row(record, members)
        if row is None:
            exclusions["replay_failed"] += 1
            continue
        rows.append(row)
    exclusions["eligible"] = len(rows)
    return rows, dict(exclusions)


def _exclusion_reason(record: dict[str, Any]) -> str | None:
    if record["type"] not in (*NUMERIC_RECORD_TYPES, "binary", "multiple_choice"):
        return "unsupported_type"
    if not is_replayable(record):
        return "unresolved_or_unreplayable"
    if str(record["question_id"]) in EXCLUDED_QUESTION_IDS:
        return "exclusion_cohort"
    if detect_stacker_fired(record) == "confirmed_stacker":
        return "confirmed_stacker"
    return None


def _question_row(record: dict[str, Any], members: dict[str, Any]) -> dict[str, Any] | None:
    family = question_family(record)
    arms = FAMILY_ARMS[family]
    models = list(members)
    scores: dict[str, float] = {}
    probabilities: dict[str, float] = {}
    for arm in arms:
        score = replay_subset_score(record, members, models, method=arm)
        probability = replay_subset_outcome_probability(record, members, models, method=arm)
        if score is None or probability is None:
            return None
        scores[arm], probabilities[arm] = score, probability
    row: dict[str, Any] = {
        "question_id": str(record["question_id"]),
        "post_id": str(record.get("post_id")),
        "title": record.get("title"),
        "type": record["type"],
        "family": family,
        "tournament": record["source_tournament"],
        "research_source_class": record.get("research_source_class") or "not_recorded",
        "era": era_of(record),
        "fine_subera": triple_subera_fine_of(record),
        "n_members": len(models),
        "member_models": ",".join(models),
        "published_spot_baseline_score": (record.get("metaculus_scores") or {}).get("spot_baseline_score"),
        "score_region": None,
        "width_ratio_mean_to_median": None,
    }
    for arm in arms:
        row[f"score_{arm}"] = scores[arm]
        row[f"probability_{arm}"] = probabilities[arm]
        if arm != BASE_ARM:
            row[f"spot_peer_delta_{arm}"] = spot_peer_delta(
                old_prob=probabilities[BASE_ARM], new_prob=probabilities[arm], question_type=record["type"]
            )
    if family == NUMERIC_FAMILY:
        row.update(_numeric_shape(record, members, models))
    return row


def _numeric_shape(record: dict[str, Any], members: dict[str, Any], models: list[str]) -> dict[str, Any]:
    """Where the outcome fell under the median, and how much wider the mean is from P5 to P95."""
    inputs = member_scoring_inputs(record)
    median_cdf = replay_subset_cdf(record, members, models, method=BASE_ARM)
    mean_cdf = replay_subset_cdf(record, members, models, method="mean")
    if inputs is None or median_cdf is None or mean_cdf is None:
        return {}
    n_inbound = len(median_cdf) - 1
    bucket = resolution_to_bucket_index(
        inputs.resolution, inputs.lower_bound, inputs.upper_bound, n_inbound=n_inbound, zero_point=inputs.zero_point
    )
    if bucket in (0, n_inbound + 1):
        region = "out_of_range"
    else:
        pit = float((median_cdf[bucket - 1] + median_cdf[bucket]) / 2)
        region = (
            "in_range_lower_tail" if pit <= TAIL_PIT else "in_range_upper_tail" if pit >= 1 - TAIL_PIT else "centre"
        )
    grid = build_cdf_value_grid(inputs.lower_bound, inputs.upper_bound, inputs.zero_point, len(median_cdf))
    median_width, mean_width = _width(median_cdf, grid), _width(mean_cdf, grid)
    ratio = mean_width / median_width if median_width and mean_width is not None else None
    return {"score_region": region, "width_ratio_mean_to_median": ratio}


def _width(cdf: np.ndarray, grid: np.ndarray) -> float | None:
    low, high = WIDTH_QUANTILES
    if cdf[0] > low or cdf[-1] < high:
        return None
    return float(np.interp(high, cdf, grid) - np.interp(low, cdf, grid))


def summarize(rows: list[dict[str, Any]], exclusions: dict[str, int], fit_options: FitOptions) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["research_source_class"], row["family"])].append(row)
    sections: dict[str, Any] = {}
    for (source_class, family), group_rows in sorted(groups.items()):
        arms = FAMILY_ARMS[family]
        cuts = {
            "all": group_rows,
            "triple_era": [row for row in group_rows if row["era"] == TRIPLE_ERA],
            "four_member_roster": [row for row in group_rows if row["fine_subera"] == FOUR_MEMBER_SUBERA],
        }
        sections[f"{source_class} / {family}"] = {
            cut: _cut_summary(cut_rows, arms, family, fit_options) for cut, cut_rows in cuts.items() if cut_rows
        }
    return {"exclusion_counts": exclusions, "sections": sections}


def _cut_summary(
    rows: list[dict[str, Any]], arms: tuple[str, ...], family: str, fit_options: FitOptions
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n": len(rows),
        "tournaments": sorted({row["tournament"] for row in rows}),
        "arms": {arm: _arm_summary(rows, arm) for arm in arms},
        "paired_fit": {arm: _paired_fit(rows, arm, fit_options) for arm in arms if arm != BASE_ARM},
        "worst_under_median": [
            {key: row[key] for key in ("question_id", "title", *(f"score_{arm}" for arm in arms))}
            for row in sorted(rows, key=lambda row: row[f"score_{BASE_ARM}"])[:WORST_QUESTIONS_SHOWN]
        ],
    }
    if family == NUMERIC_FAMILY:
        summary["score_regions"] = {
            region: {
                "n": len(region_rows := [row for row in rows if row["score_region"] == region]),
                **{
                    f"sum_spot_peer_delta_{arm}": float(sum(row[f"spot_peer_delta_{arm}"] for row in region_rows))
                    for arm in arms
                    if arm != BASE_ARM
                },
            }
            for region in SCORE_REGIONS
        }
    return summary


def _arm_summary(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    scores = np.sort(np.asarray([row[f"score_{arm}"] for row in rows], dtype=float))
    n_worst = max(1, math.ceil(len(scores) * WORST_SHARE))
    summary: dict[str, Any] = {
        "mean_score": float(scores.mean()),
        "worst_10_percent_mean_score": float(scores[:n_worst].mean()),
        "minimum_score": float(scores[0]),
    }
    if arm != BASE_ARM:
        deltas = np.asarray([row[f"spot_peer_delta_{arm}"] for row in rows], dtype=float)
        summary["mean_spot_peer_delta"] = float(deltas.mean())
        summary["sum_spot_peer_delta"] = float(deltas.sum())
    return summary


def _paired_fit(rows: list[dict[str, Any]], arm: str, fit_options: FitOptions) -> dict[str, Any]:
    n_tournaments = len({row["tournament"] for row in rows})
    if len(rows) < MIN_ROWS_FOR_PAIRED_FIT or n_tournaments < 2:
        return {"skipped": f"{len(rows)} questions in {n_tournaments} tournament(s)"}
    paired_rows = [
        PairedScoreRow(
            unit_id=row["question_id"],
            cluster_id=row["tournament"],
            group=row["family"],
            replicate=0,
            difference=float(row[f"spot_peer_delta_{arm}"]),
        )
        for row in rows
    ]
    fit = compare_paired(
        paired_rows,
        draws=fit_options.draws,
        tune=fit_options.tune,
        chains=fit_options.chains,
        allow_diagnostics_warnings=fit_options.allow_diagnostics_warnings,
    )
    return {
        likelihood: {
            "effect": {key: value for key, value in fit[likelihood]["effect"].items() if key != "draws"},
            "diagnostics": fit[likelihood]["diagnostics"],
        }
        for likelihood in ("student_t", "normal")
    } | {"fits_disagree": fit["fits_disagree"], "influential_units": fit["influential_units"]}


def render_report(summary: dict[str, Any]) -> str:
    lines = ["# Aggregation replay", "", "## Eligibility", "", "| Reason | Questions |", "|---|---:|"]
    lines += [f"| {reason} | {count} |" for reason, count in sorted(summary["exclusion_counts"].items())]
    for section, cuts in summary["sections"].items():
        for cut, data in cuts.items():
            lines += ["", f"## {section}: {cut} ({data['n']} questions)", ""]
            lines += [
                "| Rule | Mean score | Worst 10% mean | Minimum | Mean spot-peer change vs median | "
                "Posterior mean [95%] | P(better) |",
                "|---|---:|---:|---:|---:|---|---:|",
            ]
            for arm, arm_data in data["arms"].items():
                lines.append(_arm_line(arm, arm_data, data["paired_fit"].get(arm)))
            if "score_regions" in data:
                lines += [
                    "",
                    "| Where the outcome fell | Questions | Summed spot-peer change, mean vs median |",
                    "|---|---:|---:|",
                ]
                lines += [
                    f"| {region} | {values['n']} | {values['sum_spot_peer_delta_mean']:+.1f} |"
                    for region, values in data["score_regions"].items()
                ]
    return "\n".join(lines) + "\n"


def _arm_line(arm: str, arm_data: dict[str, Any], fit: dict[str, Any] | None) -> str:
    change = "" if arm == BASE_ARM else f"{arm_data['mean_spot_peer_delta']:+.2f}"
    posterior, probability = "", ""
    if fit is not None and "skipped" in fit:
        posterior = f"not fitted: {fit['skipped']}"
    elif fit is not None:
        effect = fit["student_t"]["effect"]
        low, high = effect["interval_95"]
        posterior, probability = f"{effect['mean']:+.2f} [{low:+.2f}, {high:+.2f}]", f"{effect['p_above_zero']:.2f}"
    return (
        f"| {arm} | {arm_data['mean_score']:.2f} | {arm_data['worst_10_percent_mean_score']:.2f} | "
        f"{arm_data['minimum_score']:.2f} | {change} | {posterior} | {probability} |"
    )


def run(paths: list[Path], output_dir: Path, fit_options: FitOptions) -> dict[str, Any]:
    rows, exclusions = build_rows(load_records(paths))
    if not rows:
        raise ValueError(f"no eligible questions in {paths}; exclusions: {exclusions}")
    summary = summarize(rows, exclusions, fit_options)
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row}, key=lambda key: (key not in rows[0], key))
    with (output_dir / "per_question.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (output_dir / "report.md").write_text(render_report(summary))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay median, mean and blend aggregation on resolved questions")
    parser.add_argument("--records", nargs="+", required=True, type=Path, help="Round pulls or tagged round files")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--tune", type=int, default=DEFAULT_TUNE)
    parser.add_argument("--chains", type=int, default=DEFAULT_CHAINS)
    parser.add_argument(
        "--allow-diagnostics-warnings",
        action="store_true",
        help="Smoke runs only: a real run keeps the strict sampler gate",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stderr)
    fit_options = FitOptions(args.draws, args.tune, args.chains, args.allow_diagnostics_warnings)
    summary = run(args.records, args.output_dir, fit_options)
    logger.info("Aggregation replay: %s; outputs in %s", summary["exclusion_counts"], args.output_dir)


if __name__ == "__main__":
    main()
