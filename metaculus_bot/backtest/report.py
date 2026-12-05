"""Reports comparing backtest arms and their scores on the peer scale."""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from forecasting_tools import MetaculusQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import OutOfBoundsResolution

from metaculus_bot.backtest.ensemble import mean_forecast, median_forecast, production_forecast, score_forecast
from metaculus_bot.backtest.manifest import (
    Manifest,
    ManifestQuestion,
    manifest_resolution,
    rebuild_question,
)
from metaculus_bot.backtest.model_call import EMPTY_REPLY_ERROR
from metaculus_bot.backtest.reply_scoring import (
    STATUS_API_ERROR,
    STATUS_SCORED,
    Resolution,
    resolution_label,
    score_published,
)
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.constants import (
    BACKTEST_REPORT_BOOTSTRAP_RESAMPLES,
    BACKTEST_REPORT_ENSEMBLE_MISSING_STATUS,
    BACKTEST_REPORT_MAX_INLINE_LIST,
)
from metaculus_bot.llm_configs import PARSER_LLM
from metaculus_bot.performance_analysis.paired_comparison import PairedScoreRow, compare_paired
from metaculus_bot.scoring_common import baseline_to_peer_factor, brier_score, resolution_to_bucket_index


def forecast_distance(qtype: str, a: float | Sequence[float], b: float | Sequence[float]) -> float:
    if qtype == "binary":
        if isinstance(a, Sequence) or isinstance(b, Sequence):
            raise TypeError("binary forecasts must be scalar")
        return abs(float(a) - float(b)) * 100.0
    if not isinstance(a, Sequence) or not isinstance(b, Sequence):
        raise TypeError(f"{qtype} forecasts must be vectors")
    if qtype == "multiple_choice":
        if len(a) != len(b) or not a:
            raise ValueError("multiple-choice forecast vectors must have the same nonzero length")
        differences = [abs(float(left) - float(right)) for left, right in zip(a, b, strict=True)]
        return sum(differences) * 50.0
    if qtype in {"numeric", "discrete"}:
        if len(a) < 2 or len(b) < 2:
            raise ValueError(f"{qtype} CDFs must contain at least two points")

        def interpolate(values: Sequence[float], index: int, count: int) -> float:
            position = index * (len(values) - 1) / (count - 1)
            lower = math.floor(position)
            upper = min(math.ceil(position), len(values) - 1)
            fraction = position - lower
            return float(values[lower]) * (1 - fraction) + float(values[upper]) * fraction

        point_count = max(len(a), len(b))
        differences = [
            abs(interpolate(a, index, point_count) - interpolate(b, index, point_count)) for index in range(point_count)
        ]
        return statistics.fmean(differences) * 100.0
    raise ValueError(f"unknown question type {qtype!r}")


def _interval(summary: dict[str, Any]) -> str:
    interval = summary.get("interval_90", [None, None])
    return f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval[0] is not None else "n/a"


logger = logging.getLogger(__name__)


def first_rows(rows: Sequence[CallRow], models: Sequence[str]) -> dict[str, dict[int, dict[int, CallRow]]]:
    selected: dict[str, dict[int, dict[int, CallRow]]] = {model: defaultdict(dict) for model in models}
    if len(set(models)) != len(models):
        raise ValueError("models must be unique")
    for saved_row in rows:
        if saved_row.model not in selected:
            continue
        by_question = selected[saved_row.model]
        row = _without_empty_reply_score(saved_row)
        if row.draw in by_question[row.question_id]:
            raise ValueError(f"duplicate {row.model} first row for question {row.question_id}, draw {row.draw}")
        by_question[row.question_id][row.draw] = row
    return {model: {qid: dict(draws) for qid, draws in by_question.items()} for model, by_question in selected.items()}


def _without_empty_reply_score(row: CallRow) -> CallRow:
    """A row saved before the empty-reply guard may hold a forecast the salvage parser made up from no text."""
    if row.status != STATUS_SCORED or not (row.reply_text is not None and not row.reply_text.strip()):
        return row
    logger.warning("Question %s %s draw %s was scored from an empty reply", row.question_id, row.model, row.draw)
    return replace(row, status=STATUS_API_ERROR, score=None, forecast=None, rung=None, error=EMPTY_REPLY_ERROR)


def _validate_scored_rows(rows_by_question: dict[int, dict[int, CallRow]], arm: str) -> None:
    for question_id, draws in rows_by_question.items():
        for draw, row in draws.items():
            if row.status == STATUS_SCORED and (row.score is None or row.forecast is None):
                raise ValueError(f"{arm} question {question_id}, draw {draw}: scored row needs score and forecast")


def _rows_for_arm(rows_by_question: dict[int, dict[int, CallRow]]) -> list[CallRow]:
    return [row for draws in rows_by_question.values() for row in draws.values()]


def _mean_median(values: Sequence[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
    }


def _cost_summary(rows: Sequence[CallRow]) -> dict[str, Any]:
    # A question the ensemble lacks a member for made no ensemble call; counting it as zero tokens dilutes the means.
    rows = [row for row in rows if row.status != BACKTEST_REPORT_ENSEMBLE_MISSING_STATUS]
    result: dict[str, Any] = {"n_calls": len(rows)}
    for metric in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "elapsed_s"):
        values = [float(getattr(row, metric)) for row in rows]
        summary = _mean_median(values)
        result[metric] = {"mean": summary["mean"], "median": summary["median"]}
    costs = [row.cost_usd for row in rows if row.cost_usd is not None]
    result["cost_usd"] = {"total": sum(costs), "mean": statistics.fmean(costs) if costs else None}
    result["cost_usd_n"] = len(costs)
    return result


def _arm_status(rows: Sequence[CallRow]) -> dict[str, Any]:
    scored = [row for row in rows if row.status == STATUS_SCORED]
    return {
        "statuses": dict(Counter(row.status for row in rows)),
        "scored_rungs": dict(Counter(row.rung or "missing" for row in scored)),
        "failed_question_ids": sorted({row.question_id for row in rows if row.status != STATUS_SCORED}),
    }


def anchored_peer_points(
    entry: ManifestQuestion, question: MetaculusQuestion, resolution: Resolution, score: float
) -> float:
    """Spot-peer points for a replayed score: the published spot peer plus the peer-scaled score difference."""
    if entry.production_spot_peer_score is None:
        raise ValueError(f"question {entry.question_id} has no published spot-peer anchor")
    published = score_published(entry.production_forecast, question, resolution)
    factor = baseline_to_peer_factor(entry.qtype, n_options=entry.n_options)
    return entry.production_spot_peer_score + factor * (score - published)


def _peer_value(row: CallRow, entry: ManifestQuestion) -> float:
    if row.score is None:
        raise ValueError(f"scored row for question {row.question_id} has no score")
    return row.score * baseline_to_peer_factor(entry.qtype, n_options=entry.n_options)


def _scored(row: CallRow | None) -> bool:
    return row is not None and row.status == STATUS_SCORED


def _reliability(observations: Sequence[tuple[float, float]]) -> dict[str, Any]:
    bins: list[list[tuple[float, float]]] = [[] for _ in range(5)]
    for probability, outcome in observations:
        if not 0 <= probability <= 1:
            raise ValueError(f"calibration probability outside [0, 1]: {probability}")
        index = min(int(probability * 5), 4)
        bins[index].append((probability, outcome))
    table = [
        {
            "lower": index / 5,
            "upper": (index + 1) / 5,
            "count": len(values),
            "mean_forecast": statistics.fmean(p for p, _ in values) if values else None,
            "observed_frequency": statistics.fmean(y for _, y in values) if values else None,
        }
        for index, values in enumerate(bins)
    ]
    total = len(observations)
    ece = (
        sum(
            len(values) / total * abs(statistics.fmean(p for p, _ in values) - statistics.fmean(y for _, y in values))
            for values in bins
            if values
        )
        if total
        else None
    )
    return {"reliability": table, "ece": ece, "n_observations": total}


def _bootstrap_ece(
    question_observations: dict[int, list[tuple[float, float]]],
    *,
    seed: int,
    resamples: int = BACKTEST_REPORT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    question_ids = sorted(qid for qid, observations in question_observations.items() if observations)
    if not question_ids:
        return {"interval_90": None, "resamples": resamples, "bootstrap_unit": "question"}
    counts = np.zeros((len(question_ids), 5))
    differences = np.zeros((len(question_ids), 5))
    for index, question_id in enumerate(question_ids):
        for probability, outcome in question_observations[question_id]:
            if not 0 <= probability <= 1:
                raise ValueError(f"calibration probability outside [0, 1]: {probability}")
            bin_index = min(int(probability * 5), 4)
            counts[index, bin_index] += 1
            differences[index, bin_index] += probability - outcome
    generator = np.random.default_rng(seed)
    sampled = generator.choice(len(question_ids), size=(resamples, len(question_ids)), replace=True)
    weights = np.zeros((resamples, len(question_ids)))
    np.add.at(weights, (np.arange(resamples)[:, None], sampled), 1)
    estimates = np.abs(weights @ differences).sum(axis=1) / (weights @ counts).sum(axis=1)
    lower, upper = np.quantile(estimates, [0.05, 0.95])
    return {
        "interval_90": [float(lower), float(upper)],
        "resamples": resamples,
        "bootstrap_unit": "question",
    }


def _calibration_summary(question_observations: dict[int, list[tuple[float, float]]], *, seed: int) -> dict[str, Any]:
    observations = [observation for values in question_observations.values() for observation in values]
    return {**_reliability(observations), **_bootstrap_ece(question_observations, seed=seed)}


def _binary_summary(
    entries: dict[int, ManifestQuestion], rows_by_question: dict[int, dict[int, CallRow]], *, seed: int
) -> dict[str, Any]:
    def summarize(forecasts: dict[int, list[float]]) -> dict[str, Any]:
        briers: list[float] = []
        observations: dict[int, list[tuple[float, float]]] = {}
        for qid, probabilities in forecasts.items():
            outcome = float(bool(entries[qid].resolution_parsed))
            observations[qid] = [(probability, outcome) for probability in probabilities]
            briers.extend(brier_score(probability, bool(outcome)) for probability in probabilities)
        flattened = [pair for values in observations.values() for pair in values]
        calibration = _calibration_summary(observations, seed=seed)
        mean_forecast = statistics.fmean(probability for probability, _ in flattened) if flattened else None
        yes_rate = statistics.fmean(outcome for _, outcome in flattened) if flattened else None
        return {
            "mean_brier": statistics.fmean(briers) if briers else None,
            "mean_forecast": mean_forecast,
            "yes_rate": yes_rate,
            "forecast_minus_yes_rate": mean_forecast - yes_rate
            if mean_forecast is not None and yes_rate is not None
            else None,
            "n_forecasts": len(briers),
            **calibration,
        }

    draw_forecasts: dict[int, list[float]] = defaultdict(list)
    mean_forecasts: dict[int, list[float]] = {}
    for qid, draws in rows_by_question.items():
        entry = entries.get(qid)
        if entry is None or entry.qtype != "binary":
            continue
        probabilities = [float(cast(float, row.forecast)) for row in draws.values() if _scored(row)]
        draw_forecasts[qid].extend(probabilities)
        if probabilities:
            mean_forecasts[qid] = [statistics.fmean(probabilities)]
    return {
        "reference_draws": summarize(dict(draw_forecasts)),
        "reference_per_question_mean": summarize(mean_forecasts),
    }


def _mc_summary(
    entries: dict[int, ManifestQuestion], rows_by_question: dict[int, dict[int, CallRow]], *, seed: int
) -> dict[str, Any]:
    resolved: list[float] = []
    hit: list[float] = []
    briers: list[float] = []
    question_observations: dict[int, list[tuple[float, float]]] = {}
    for qid, draws in rows_by_question.items():
        entry = entries.get(qid)
        if entry is None or entry.qtype != "multiple_choice":
            continue
        question = rebuild_question(entry)
        if not isinstance(question, MultipleChoiceQuestion):
            raise TypeError(f"question {qid}: expected multiple-choice question")
        outcome_index = question.options.index(str(entry.resolution_parsed))
        for row in draws.values():
            if not _scored(row):
                continue
            if not isinstance(row.forecast, list) or len(row.forecast) != len(question.options):
                raise ValueError(f"question {qid}: multiple-choice forecast must match option count")
            probabilities = [float(value) for value in row.forecast]
            resolved.append(probabilities[outcome_index])
            hit.append(float(max(range(len(probabilities)), key=probabilities.__getitem__) == outcome_index))
            briers.append(
                sum(
                    (probability - float(index == outcome_index)) ** 2
                    for index, probability in enumerate(probabilities)
                )
            )
            question_observations.setdefault(qid, []).extend(
                (probability, float(index == outcome_index)) for index, probability in enumerate(probabilities)
            )
    calibration = _calibration_summary(question_observations, seed=seed)
    return {
        "mean_resolved_probability": statistics.fmean(resolved) if resolved else None,
        "top_option_hit_rate": statistics.fmean(hit) if hit else None,
        "mean_multiclass_brier": statistics.fmean(briers) if briers else None,
        "n_forecasts": len(resolved),
        "calibration_observations": calibration["n_observations"],
        **calibration,
    }


def _pit(row: CallRow, entry: ManifestQuestion) -> float:
    if not isinstance(row.forecast, list):
        raise ValueError(f"question {row.question_id}: continuous forecast must be a CDF list")
    question = rebuild_question(entry)
    if not isinstance(question, NumericQuestion):
        raise TypeError(f"question {row.question_id}: expected numeric question")
    cdf = [float(value) for value in row.forecast]
    if len(cdf) < 2:
        raise ValueError(f"question {row.question_id}: CDF must have at least two values")
    resolution = manifest_resolution(entry, question)
    if resolution is OutOfBoundsResolution.BELOW_LOWER_BOUND:
        bucket = 0
    elif resolution is OutOfBoundsResolution.ABOVE_UPPER_BOUND:
        bucket = len(cdf)
    elif isinstance(resolution, OutOfBoundsResolution):
        raise ValueError(f"question {row.question_id}: unknown out-of-bounds resolution {resolution}")
    else:
        bucket = resolution_to_bucket_index(
            float(resolution),
            question.lower_bound,
            question.upper_bound,
            n_inbound=len(cdf) - 1,
            zero_point=question.zero_point,
        )
    if bucket == 0:
        return cdf[0] / 2
    if bucket == len(cdf):
        return (cdf[-1] + 1) / 2
    return (cdf[bucket - 1] + cdf[bucket]) / 2


def _pit_summary(pits: list[float]) -> dict[str, Any]:
    histogram = [sum(index / 5 <= pit < (index + 1) / 5 for pit in pits) for index in range(5)]
    if pits:
        histogram[-1] += sum(pit == 1.0 for pit in pits)
    return {
        "pits": pits,
        "mean_absolute_deviation_from_half": statistics.fmean(abs(pit - 0.5) for pit in pits) if pits else None,
        "coverage": {
            str(level): statistics.fmean(lower <= pit <= upper for pit in pits) if pits else None
            for level, lower, upper in ((50, 0.25, 0.75), (80, 0.1, 0.9), (90, 0.05, 0.95))
        },
        "histogram_5_bins": histogram,
        "n": len(pits),
    }


def _continuous_summary(
    entries: dict[int, ManifestQuestion], rows_by_question: dict[int, dict[int, CallRow]]
) -> dict[str, Any]:
    pits_by_type: dict[str, list[float]] = defaultdict(list)
    all_pits: list[float] = []
    for qid, draws in rows_by_question.items():
        entry = entries.get(qid)
        if entry is None or entry.qtype not in {"numeric", "discrete"}:
            continue
        for row in draws.values():
            if _scored(row):
                pit = _pit(row, entry)
                pits_by_type[entry.qtype].append(pit)
                all_pits.append(pit)
    return {
        "overall": _pit_summary(all_pits),
        "by_type": {qtype: _pit_summary(pits) for qtype, pits in sorted(pits_by_type.items())},
    }


def _movement_summary(
    entries: dict[int, ManifestQuestion],
    reference: dict[int, dict[int, CallRow]],
    treatment: dict[int, dict[int, CallRow]],
) -> dict[str, Any]:
    observations: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    shifts: dict[str, list[float]] = defaultdict(list)
    for qid, entry in entries.items():
        reference_one = reference.get(qid, {}).get(1)
        reference_two = reference.get(qid, {}).get(2)
        treatment_one = treatment.get(qid, {}).get(1)
        if (
            reference_one is not None
            and reference_one.status == STATUS_SCORED
            and treatment_one is not None
            and treatment_one.status == STATUS_SCORED
        ):
            observations[entry.qtype]["treatment_vs_reference_draw_1"].append(
                forecast_distance(entry.qtype, cast(Any, treatment_one.forecast), cast(Any, reference_one.forecast))
            )
            if entry.qtype == "binary":
                reference_probabilities = [
                    float(cast(float, row.forecast)) for row in reference.get(qid, {}).values() if _scored(row)
                ]
                shifts[entry.qtype].append(
                    (float(cast(float, treatment_one.forecast)) - statistics.fmean(reference_probabilities)) * 100
                )
        if (
            reference_one is not None
            and reference_one.status == STATUS_SCORED
            and reference_two is not None
            and reference_two.status == STATUS_SCORED
        ):
            observations[entry.qtype]["reference_draw_1_vs_draw_2"].append(
                forecast_distance(entry.qtype, cast(Any, reference_one.forecast), cast(Any, reference_two.forecast))
            )
    result: dict[str, Any] = {}
    for name in {"treatment_vs_reference_draw_1", "reference_draw_1_vs_draw_2"}:
        values = [value for by_type in observations.values() for value in by_type[name]]
        result.setdefault("overall", {})[name] = _mean_median(values)
    result["overall"]["binary_signed_shift_percentage_points"] = _mean_median(shifts["binary"])
    for qtype, by_name in observations.items():
        result[qtype] = {
            name: _mean_median(by_name[name])
            for name in ("treatment_vs_reference_draw_1", "reference_draw_1_vs_draw_2")
        }
        result[qtype]["binary_signed_shift_percentage_points"] = (
            _mean_median(shifts[qtype]) if qtype == "binary" else None
        )
    return result


def _question_result(
    entry: ManifestQuestion,
    reference_draws: dict[int, CallRow],
    treatment_draws: dict[int, CallRow],
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    scored_reference = {draw: row for draw, row in reference_draws.items() if _scored(row)}
    reference_peer = {draw: _peer_value(row, entry) for draw, row in scored_reference.items()}
    treatment_scores = [_peer_value(row, entry) for row in treatment_draws.values() if _scored(row)]
    treatment_peer = statistics.fmean(treatment_scores) if treatment_scores else None
    treatment_row = treatment_draws.get(1)
    reference_mean = statistics.fmean(reference_peer.values()) if reference_peer else None
    difference = treatment_peer - reference_mean if treatment_peer is not None and reference_mean is not None else None
    question = rebuild_question(entry)
    item: dict[str, Any] = {
        "question_id": entry.question_id,
        "cluster_id": entry.event_key,
        "qtype": entry.qtype,
        "title": entry.title,
        "resolution": resolution_label(manifest_resolution(entry, question)),
        "reference_draw_scores": reference_peer,
        "reference_mean": reference_mean,
        "treatment": treatment_peer,
        "difference": difference,
        "treatment_vs_reference_draw_1": None,
        "reference_draw_1_vs_draw_2": None,
    }
    if entry.qtype == "binary":
        item["reference_draw_probabilities"] = {draw: row.forecast for draw, row in scored_reference.items()}
        item["treatment_probability"] = (
            treatment_row.forecast if treatment_row is not None and treatment_row.status == STATUS_SCORED else None
        )
    reference_one, reference_two = reference_draws.get(1), reference_draws.get(2)
    if (
        treatment_row is not None
        and treatment_row.status == STATUS_SCORED
        and reference_one is not None
        and reference_one.status == STATUS_SCORED
    ):
        item["treatment_vs_reference_draw_1"] = forecast_distance(
            entry.qtype, cast(Any, treatment_row.forecast), cast(Any, reference_one.forecast)
        )
    if (
        reference_one is not None
        and reference_one.status == STATUS_SCORED
        and reference_two is not None
        and reference_two.status == STATUS_SCORED
    ):
        item["reference_draw_1_vs_draw_2"] = forecast_distance(
            entry.qtype, cast(Any, reference_one.forecast), cast(Any, reference_two.forecast)
        )
    paired = (
        {
            "unit_id": str(entry.question_id),
            "cluster_id": entry.event_key,
            "group": entry.qtype,
            "replicate": 1,
            "difference": difference,
        }
        if difference is not None
        else None
    )
    reasons = []
    if treatment_peer is None:
        reasons.append("treatment missing or unscored")
    if reference_mean is None:
        reasons.append("reference missing or unscored")
    excluded = {"question_id": entry.question_id, "reason": "; ".join(reasons)} if reasons else None
    return item, paired, excluded


def _paired_and_question_rows(
    manifest: Manifest,
    reference: dict[int, dict[int, CallRow]],
    treatment: dict[int, dict[int, CallRow]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    per_question: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for entry in manifest.questions:
        item, paired_row, excluded_row = _question_result(
            entry, reference.get(entry.question_id, {}), treatment.get(entry.question_id, {})
        )
        per_question.append(item)
        if paired_row is not None:
            paired.append(paired_row)
        if excluded_row is not None:
            excluded.append(excluded_row)
    return per_question, paired, excluded


def _absolute_arm(
    rows_by_qid: dict[int, dict[int, CallRow]], entries: dict[int, ManifestQuestion], *, reference_arm: bool
) -> dict[str, Any]:
    by_type: dict[str, list[CallRow]] = defaultdict(list)
    for qid, draws in rows_by_qid.items():
        for row in draws.values():
            if _scored(row):
                by_type[entries[qid].qtype].append(row)
    flat = [row for rows in by_type.values() for row in rows]
    result: dict[str, Any] = {
        "mean_peer_points": statistics.fmean(_peer_value(row, entries[row.question_id]) for row in flat)
        if flat
        else None,
        "n": len(flat),
        "by_type": {
            qtype: {
                "n": len(rows),
                "mean_peer_points": statistics.fmean(_peer_value(row, entries[row.question_id]) for row in rows),
            }
            for qtype, rows in by_type.items()
        },
    }
    if reference_arm:
        first_draw = [row for row in flat if row.draw == 1]
        per_question_means = [
            statistics.fmean(_peer_value(row, entries[qid]) for row in draws.values() if _scored(row))
            for qid, draws in rows_by_qid.items()
            if any(_scored(row) for row in draws.values())
        ]
        result["reference_draw_1"] = {
            "mean_peer_points": statistics.fmean(_peer_value(row, entries[row.question_id]) for row in first_draw)
            if first_draw
            else None,
            "n": len(first_draw),
        }
        result["reference_mean_of_draws"] = {
            "mean_peer_points": statistics.fmean(per_question_means) if per_question_means else None,
            "n": len(per_question_means),
        }
    return result


def _paired_difference_by_type(paired: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        qtype: {
            "mean_difference": statistics.fmean(float(row["difference"]) for row in paired if row["group"] == qtype),
            "n": sum(row["group"] == qtype for row in paired),
        }
        for qtype in sorted({str(row["group"]) for row in paired})
    }


def _pooled_observations(
    sources: Sequence[dict[int, dict[int, CallRow]]], entries: dict[int, ManifestQuestion]
) -> list[dict[int, list[tuple[float, float]]]]:
    observations_by_arm: list[dict[int, list[tuple[float, float]]]] = []
    for source in sources:
        observations: dict[int, list[tuple[float, float]]] = {}
        for qid, draws in source.items():
            entry = entries.get(qid)
            if entry is None:
                continue
            if entry.qtype == "binary":
                outcome = float(bool(entry.resolution_parsed))
                observations[qid] = [
                    (float(cast(float, row.forecast)), outcome) for row in draws.values() if _scored(row)
                ]
            elif entry.qtype == "multiple_choice":
                question = rebuild_question(entry)
                if not isinstance(question, MultipleChoiceQuestion):
                    raise TypeError(f"question {qid}: expected multiple-choice question")
                resolved_index = question.options.index(str(entry.resolution_parsed))
                observations[qid] = [
                    (float(probability), float(option_index == resolved_index))
                    for row in draws.values()
                    if _scored(row) and isinstance(row.forecast, list)
                    for option_index, probability in enumerate(row.forecast)
                ]
        observations_by_arm.append(observations)
    return observations_by_arm


def _build_model_results(
    *,
    manifest: Manifest,
    reference: dict[int, dict[int, CallRow]],
    treatment: dict[int, dict[int, CallRow]],
    seed: int,
) -> dict[str, Any]:
    _validate_scored_rows(reference, "reference")
    _validate_scored_rows(treatment, "treatment")
    entries = {entry.question_id: entry for entry in manifest.questions}
    unknown = (set(reference) | set(treatment)) - entries.keys()
    if unknown:
        raise ValueError(f"call rows contain questions absent from manifest: {sorted(unknown)}")
    per_question, paired, excluded = _paired_and_question_rows(manifest, reference, treatment)
    reference_rows_selected, treatment_rows_selected = _rows_for_arm(reference), _rows_for_arm(treatment)
    pooled_reference, pooled_treatment = _pooled_observations((reference, treatment), entries)
    binary_reference = _binary_summary(entries, reference, seed=seed)
    binary_treatment = _binary_summary(entries, treatment, seed=seed)
    pooled_reference_summary, pooled_treatment_summary = (
        _calibration_summary(pooled_reference, seed=seed),
        _calibration_summary(pooled_treatment, seed=seed),
    )
    result = {
        "status": {
            "reference": _arm_status(reference_rows_selected),
            "treatment": _arm_status(treatment_rows_selected),
        },
        "cost": {
            "reference": _cost_summary(reference_rows_selected),
            "treatment": _cost_summary(treatment_rows_selected),
        },
        "per_question": per_question,
        "paired_rows": paired,
        "excluded": excluded,
        "absolute": {
            "reference": _absolute_arm(reference, entries, reference_arm=True),
            "treatment": _absolute_arm(treatment, entries, reference_arm=False),
            "paired_difference_by_type": _paired_difference_by_type(paired),
        },
        "binary": {
            "reference": {
                "draws": binary_reference["reference_draws"],
                "per_question_mean": binary_reference["reference_per_question_mean"],
            },
            "treatment": binary_treatment["reference_draws"],
        },
        "multiple_choice": {
            "reference": _mc_summary(entries, reference, seed=seed),
            "treatment": _mc_summary(entries, treatment, seed=seed),
        },
        "pooled_calibration": {"reference": pooled_reference_summary, "treatment": pooled_treatment_summary},
        "continuous": {
            "reference": _continuous_summary(entries, reference),
            "treatment": _continuous_summary(entries, treatment),
        },
        "movement": _movement_summary(entries, reference, treatment),
    }
    result["tails"] = _tail_metrics(per_question, paired, seed=seed)
    return result


def _tail_metrics(
    per_question: Sequence[dict[str, Any]],
    paired_rows: Sequence[dict[str, Any]],
    *,
    seed: int,
    resamples: int = BACKTEST_REPORT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Summarize extreme peer scores and paired draw swings with event-level Bayesian intervals."""
    forecasts, swings = _tail_observations(per_question, paired_rows)
    catastrophic = {arm: _tail_rates(values) for arm, values in forecasts.items()}
    large_swing = {name: _tail_rates(values) for name, values in swings.items()}
    cluster_names = tuple(
        sorted({cluster for observations in (*forecasts.values(), *swings.values()) for cluster, _ in observations})
    )
    rng = np.random.default_rng(seed)
    bootstrap_weights = (
        rng.dirichlet(np.ones(len(cluster_names)), size=resamples) if cluster_names else np.empty((resamples, 0))
    )
    cluster_index = {cluster: index for index, cluster in enumerate(cluster_names)}

    catastrophic["treatment_minus_reference"] = _tail_rate_differences(
        forecasts["treatment"],
        forecasts["reference"],
        catastrophic["treatment"],
        catastrophic["reference"],
        threshold_weights=bootstrap_weights,
        cluster_index=cluster_index,
        resamples=resamples,
    )
    large_swing["difference_from_reference"] = _tail_rate_differences(
        swings["treatment_minus_reference_draw_1"],
        swings["reference_draw_2_minus_draw_1"],
        large_swing["treatment_minus_reference_draw_1"],
        large_swing["reference_draw_2_minus_draw_1"],
        threshold_weights=bootstrap_weights,
        cluster_index=cluster_index,
        resamples=resamples,
    )
    return {"catastrophic_forecast_rate": catastrophic, "large_swing_rate": large_swing}


def _tail_observations(
    per_question: Sequence[dict[str, Any]], paired_rows: Sequence[dict[str, Any]]
) -> tuple[dict[str, list[tuple[str, float]]], dict[str, list[tuple[str, float]]]]:
    clusters = {str(row["unit_id"]): str(row["cluster_id"]) for row in paired_rows}
    forecasts: dict[str, list[tuple[str, float]]] = {"reference": [], "treatment": []}
    swings: dict[str, list[tuple[str, float]]] = {
        "treatment_minus_reference_draw_1": [],
        "reference_draw_2_minus_draw_1": [],
    }
    for question in per_question:
        question_id = str(question["question_id"])
        cluster = str(question.get("cluster_id", clusters.get(question_id, "")))
        if not cluster:
            continue
        reference_scores = question["reference_draw_scores"]
        forecasts["reference"].extend((cluster, float(value)) for value in reference_scores.values())
        treatment = question["treatment"]
        if treatment is not None:
            forecasts["treatment"].append((cluster, float(treatment)))
            if 1 in reference_scores:
                swings["treatment_minus_reference_draw_1"].append((cluster, float(treatment) - reference_scores[1]))
        if 1 in reference_scores and 2 in reference_scores:
            swings["reference_draw_2_minus_draw_1"].append((cluster, reference_scores[2] - reference_scores[1]))
    return forecasts, swings


def _tail_rates(observations: Sequence[tuple[str, float]]) -> dict[str, Any]:
    result = {}
    for threshold in (30, 50):
        for direction in ("below", "above"):
            key = f"{direction}_-{threshold}" if direction == "below" else f"above_{threshold}"
            selected = (
                [value for _, value in observations if value < -threshold]
                if direction == "below"
                else [value for _, value in observations if value > threshold]
            )
            result[key] = {
                "count": len(selected),
                "n": len(observations),
                "rate": len(selected) / len(observations) if observations else None,
            }
    return result


def _tail_rate_differences(
    left: Sequence[tuple[str, float]],
    right: Sequence[tuple[str, float]],
    left_rates: dict[str, Any],
    right_rates: dict[str, Any],
    *,
    threshold_weights: np.ndarray,
    cluster_index: dict[str, int],
    resamples: int,
) -> dict[str, Any]:
    def estimates(observations: Sequence[tuple[str, float]], threshold: int, direction: str) -> np.ndarray:
        if not observations:
            return np.full(resamples, np.nan)
        weights = np.asarray([threshold_weights[:, cluster_index[cluster]] for cluster, _ in observations]).T
        flags = np.asarray(
            [value < -threshold if direction == "below" else value > threshold for _, value in observations]
        )
        return (weights @ flags) / weights.sum(axis=1)

    result = {}
    for threshold in (30, 50):
        for direction in ("below", "above"):
            key = f"{direction}_-{threshold}" if direction == "below" else f"above_{threshold}"
            left_rate, right_rate = left_rates[key]["rate"], right_rates[key]["rate"]
            if left_rate is None or right_rate is None:
                result[key] = {"rate_difference": None, "interval_90": None}
                continue
            delta_draws = estimates(left, threshold, direction) - estimates(right, threshold, direction)
            lower, upper = np.quantile(delta_draws[np.isfinite(delta_draws)], [0.05, 0.95])
            result[key] = {"rate_difference": left_rate - right_rate, "interval_90": [float(lower), float(upper)]}
    return result


def _ensemble_row(*, entry: ManifestQuestion, draw: int, rows: Sequence[CallRow], method: str) -> CallRow:
    if not all(_scored(row) and row.forecast is not None for row in rows):
        missing = [row.model for row in rows if not _scored(row) or row.forecast is None]
        return CallRow(
            question_id=entry.question_id,
            qtype=entry.qtype,
            model=f"ensemble_{method}",
            draw=draw,
            arm="ensemble",
            status=BACKTEST_REPORT_ENSEMBLE_MISSING_STATUS,
            prompt_sha256=f"ensemble_{method}",
            rung="aggregate",
            error=f"missing or unscored models: {', '.join(missing)}",
        )
    question = rebuild_question(entry)
    forecast_fn = mean_forecast if method == "mean" else median_forecast
    forecast = forecast_fn(question, [cast(float | list[float], row.forecast) for row in rows])
    resolution = manifest_resolution(entry, question)
    return CallRow(
        question_id=entry.question_id,
        qtype=entry.qtype,
        model=f"ensemble_{method}",
        draw=draw,
        arm="ensemble",
        status=STATUS_SCORED,
        prompt_sha256=f"ensemble_{method}",
        forecast=forecast,
        score=score_forecast(question, resolution, forecast),
        rung="aggregate",
        prompt_tokens=sum(row.prompt_tokens for row in rows),
        completion_tokens=sum(row.completion_tokens for row in rows),
        reasoning_tokens=sum(row.reasoning_tokens for row in rows),
        cached_tokens=sum(row.cached_tokens for row in rows),
        cache_write_tokens=sum(row.cache_write_tokens for row in rows),
        cost_usd=sum(row.cost_usd or 0 for row in rows),
        elapsed_s=sum(row.elapsed_s for row in rows),
    )


def _build_ensemble_rows(
    manifest: Manifest,
    selected: dict[str, dict[int, dict[int, CallRow]]],
    models: Sequence[str],
    *,
    reference_arm: bool,
    method: str,
) -> dict[int, dict[int, CallRow]]:
    ensemble: dict[int, dict[int, CallRow]] = {}
    for entry in manifest.questions:
        question_rows: dict[int, CallRow] = {}
        draw_values = {draw for model in models for draw in selected[model].get(entry.question_id, {})}
        if not reference_arm:
            draw_values.add(1)
        for draw in sorted(draw_values):
            member_rows = [selected[model].get(entry.question_id, {}).get(draw) for model in models]
            available_rows = [row for row in member_rows if row is not None]
            # Preserve absent members as explicit failed rows so the shared results path records the exclusion.
            for model, row in zip(models, member_rows, strict=True):
                if row is None:
                    available_rows.append(
                        CallRow(
                            question_id=entry.question_id,
                            qtype=entry.qtype,
                            model=model,
                            draw=draw,
                            arm="ensemble",
                            status="missing",
                            prompt_sha256="missing",
                        )
                    )
            question_rows[draw] = _ensemble_row(entry=entry, draw=draw, rows=available_rows, method=method)
        if question_rows:
            ensemble[entry.question_id] = question_rows
    return ensemble


def _comparison_row(label: str, block: dict[str, Any]) -> dict[str, Any]:
    paired = block["paired_rows"]
    binary_reference, binary_treatment = block["binary"]["reference"], block["binary"]["treatment"]
    mc_reference, mc_treatment = block["multiple_choice"]["reference"], block["multiple_choice"]["treatment"]
    continuous_reference, continuous_treatment = block["continuous"]["reference"], block["continuous"]["treatment"]
    return {
        "model": label,
        "n_paired": len(paired),
        "mean_difference": statistics.fmean(float(row["difference"]) for row in paired) if paired else None,
        "difference_by_qtype": _paired_difference_by_type(paired),
        "mean_peer_points": {arm: block["absolute"][arm]["mean_peer_points"] for arm in ("reference", "treatment")},
        "binary_brier": {
            "reference": binary_reference["draws"]["mean_brier"],
            "treatment": binary_treatment["mean_brier"],
        },
        "binary_forecast_minus_yes_rate": {
            "reference": binary_reference["draws"]["forecast_minus_yes_rate"],
            "treatment": binary_treatment["forecast_minus_yes_rate"],
        },
        "mc_resolved_probability": {
            "reference": mc_reference["mean_resolved_probability"],
            "treatment": mc_treatment["mean_resolved_probability"],
        },
        "continuous_80_coverage": {
            "reference": continuous_reference["overall"]["coverage"]["80"],
            "treatment": continuous_treatment["overall"]["coverage"]["80"],
        },
        "completion_tokens": {
            arm: block["cost"][arm]["completion_tokens"]["mean"] for arm in ("reference", "treatment")
        },
        "reasoning_tokens": {arm: block["cost"][arm]["reasoning_tokens"]["mean"] for arm in ("reference", "treatment")},
        "movement": block["movement"]["overall"],
    }


def _build_batched_results(
    manifest: Manifest,
    batches: Sequence[tuple[str, Manifest, Sequence[CallRow], Sequence[CallRow]]],
    models: Sequence[str],
    seed: int,
    *,
    method: str,
) -> dict[str, Any]:
    seen_ids: set[int] = set()
    questions: list[ManifestQuestion] = []
    reference_rows: list[CallRow] = []
    treatment_rows: list[CallRow] = []
    batch_ids: dict[int, str] = {}
    for label, batch_manifest, reference, treatment in batches:
        question_ids = {entry.question_id for entry in batch_manifest.questions}
        overlap = seen_ids & question_ids
        if overlap:
            raise ValueError(f"question ids appear in more than one batch: {sorted(overlap)}")
        seen_ids.update(question_ids)
        questions.extend(batch_manifest.questions)
        reference_rows.extend(reference)
        treatment_rows.extend(treatment)
        batch_ids.update(dict.fromkeys(question_ids, label))
    combined = _build_results(
        manifest=replace(manifest, questions=questions),
        reference_rows=reference_rows,
        treatment_rows=treatment_rows,
        models=models,
        seed=seed,
        method=method,
    )
    for block in [*combined["by_model"].values(), combined["ensemble"]]:
        for item in block["per_question"]:
            item["batch"] = batch_ids[item["question_id"]]
        for row in block["paired_rows"]:
            row["batch"] = batch_ids[int(row["unit_id"])]
    for row in combined["member_paired_rows"]:
        row["batch"] = batch_ids[int(row["unit_id"])]
    combined["batch_summary"] = _batch_summaries(batches, models, seed, method)
    return combined


def _batch_summaries(
    batches: Sequence[tuple[str, Manifest, Sequence[CallRow], Sequence[CallRow]]],
    models: Sequence[str],
    seed: int,
    method: str,
) -> list[dict[str, Any]]:
    summaries = []
    for label, manifest, reference, treatment in batches:
        batch = _build_results(
            manifest=manifest,
            reference_rows=reference,
            treatment_rows=treatment,
            models=models,
            seed=seed,
            method=method,
        )
        for model in models:
            block = batch["by_model"][model]
            summaries.append(
                {
                    "batch": label,
                    "model": model,
                    "n": len(block["paired_rows"]),
                    "mean_difference": _comparison_row(model, block)["mean_difference"],
                }
            )
    return summaries


def _build_results(
    *,
    manifest: Manifest,
    reference_rows: Sequence[CallRow],
    treatment_rows: Sequence[CallRow],
    models: Sequence[str],
    seed: int = 0,
    method: str = "mean",
    batches: Sequence[tuple[str, Manifest, Sequence[CallRow], Sequence[CallRow]]] | None = None,
) -> dict[str, Any]:
    if not models or len(set(models)) != len(models):
        raise ValueError("models must be a non-empty sequence of unique labels")
    if batches is not None:
        return _build_batched_results(manifest, batches, models, seed, method=method)
    reference_by_model, treatment_by_model = first_rows(reference_rows, models), first_rows(treatment_rows, models)
    by_model = {
        model: _build_model_results(
            manifest=manifest, reference=reference_by_model[model], treatment=treatment_by_model[model], seed=seed
        )
        for model in models
    }
    ensemble_reference = _build_ensemble_rows(manifest, reference_by_model, models, reference_arm=True, method=method)
    ensemble_treatment = _build_ensemble_rows(manifest, treatment_by_model, models, reference_arm=False, method=method)
    ensemble = _build_model_results(
        manifest=manifest, reference=ensemble_reference, treatment=ensemble_treatment, seed=seed
    )
    ensemble["forecasts"] = {
        arm: {qid: {draw: row.forecast for draw, row in draws.items() if _scored(row)} for qid, draws in source.items()}
        for arm, source in (("reference", ensemble_reference), ("treatment", ensemble_treatment))
    }
    member_paired_rows = []
    for model in models:
        per_question = {item["question_id"]: item for item in by_model[model]["per_question"]}
        for row in by_model[model]["paired_rows"]:
            detail = per_question[int(row["unit_id"])]
            member_paired_rows.append(
                {
                    **row,
                    "member": model,
                    "reference_peer_points": detail["reference_mean"],
                    "treatment_peer_points": detail["treatment"],
                }
            )
    comparison = [_comparison_row(model, by_model[model]) for model in models]
    comparison.append(_comparison_row(f"ensemble_{method}", ensemble))
    pooled_questions = [item for block in by_model.values() for item in block["per_question"]]
    pooled_paired_rows = [row for block in by_model.values() for row in block["paired_rows"]]
    return {
        "models": list(models),
        "by_model": by_model,
        "ensemble": ensemble,
        "member_paired_rows": member_paired_rows,
        "comparison": comparison,
        "tails": {
            "pooled": _tail_metrics(pooled_questions, pooled_paired_rows, seed=seed),
            "by_model": {model: by_model[model]["tails"] for model in models},
        },
    }


def _run_analysis(
    results: dict[str, Any],
    *,
    manifest: Manifest,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    allow_diagnostics_warnings: bool,
    group_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    fit_options = {
        "draws": draws,
        "tune": tune,
        "chains": chains,
        "seed": seed,
        "allow_diagnostics_warnings": allow_diagnostics_warnings,
        "thresholds": (2.0,),
        "group_weights": group_weights,
    }

    def paired_records(rows: Sequence[dict[str, Any]]) -> list[PairedScoreRow]:
        fields = ("unit_id", "cluster_id", "group", "replicate", "difference")
        return [PairedScoreRow(**{key: row[key] for key in fields}, member=row.get("member")) for row in rows]

    member_rows = paired_records(results["member_paired_rows"])
    pooled_fit = compare_paired(member_rows, **fit_options)
    per_model = {
        model: compare_paired(paired_records(block["paired_rows"]), **fit_options)
        for model, block in results["by_model"].items()
    }
    ensemble_fit = compare_paired(paired_records(results["ensemble"]["paired_rows"]), **fit_options)
    result: dict[str, Any] = {
        "type_weights_requested": group_weights,
        "pooled_by_model": pooled_fit,
        "per_model": per_model,
        "ensemble": ensemble_fit,
    }
    after_ids = {str(entry.question_id) for entry in manifest.questions if entry.after_release}
    after = [row for row in member_rows if row.unit_id in after_ids]
    if len({row.unit_id for row in after}) >= 10:
        result["pooled_by_model_after_release"] = compare_paired(after, **fit_options)
    return result


def _display(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if value is None:
        return "—"
    if isinstance(value, list) and len(value) > BACKTEST_REPORT_MAX_INLINE_LIST:
        return f"({len(value)} values, in results.json)"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value).replace("|", "\\|").replace("\n", " ")


def _flatten(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        rows: list[tuple[str, Any]] = []
        for key, nested in value.items():
            rows.extend(_flatten(nested, f"{prefix}.{key}" if prefix else str(key)))
        return rows
    return [(prefix, value)]


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(_display(value) for value in row) + " |" for row in rows),
    ]


def render_markdown(results: dict[str, Any], analysis: dict[str, Any] | None = None) -> str:
    if results.get("level_report"):
        rows = [
            [
                model,
                block["n"],
                block["mean_peer_points"],
                block["published_peer_points"],
                block["mean_difference"],
                len(block["excluded"]),
            ]
            for model, block in results["by_model"].items()
        ]
        release_rows = []
        for model, block in results["by_model"].items():
            for label, after_release in (("Before release", False), ("After release", True)):
                values = [item for item in block["questions"] if item["after_release"] == after_release]
                difference = (
                    statistics.fmean(item["peer_points"] - item["published_peer_points"] for item in values)
                    if values
                    else None
                )
                release_rows.append([model, label, len(values), difference])
        return "\n".join(
            [
                "# Single-arm level report",
                "",
                "Levels use the published forecast as the spot-peer reference.",
                "",
                *_markdown_table(
                    ["Model", "Questions", "Mean peer points", "Published peer points", "Difference", "Excluded"], rows
                ),
                "",
                "## After-release sensitivity",
                "",
                *_markdown_table(["Model", "Period", "Questions", "Mean difference"], release_rows),
                "",
                "## Fidelity limits",
                "",
                "Research is archived rather than rerun, including the prediction-market and resolution-source text.",
                "Deadlines, retries and key fallback are not replayed; outright call failures can reduce the ensemble.",
                "Batch calls are pinned to one provider. Date questions and Mantic per-bin elicitation are excluded.",
                "Stacking is disabled. One replay draw is compared with one published draw from that day's models and prompt.",
                "Models may know later outcomes; the leak cutoff and after-release split are sensitivity checks, not proof.",
                "Batch and sync equivalence is assumed. The comment and publish path is not exercised; make test_e2e covers it with mocked models.",
                "",
            ]
        )
    lines = [
        "# Backtest report",
        "",
        "Effect sign: treatment minus reference (positive = treatment better).",
        "",
    ]
    comparison_rows = []
    for item in results["comparison"]:
        comparison_rows.append(
            [
                item["model"],
                item["n_paired"],
                item["mean_difference"],
                item["difference_by_qtype"],
                item["mean_peer_points"],
                item["binary_brier"],
                item["binary_forecast_minus_yes_rate"],
                item["mc_resolved_probability"],
                item["continuous_80_coverage"],
                item["completion_tokens"],
                item["reasoning_tokens"],
                item["movement"],
            ]
        )
    lines.extend(["## Comparison by model", ""])
    lines.extend(
        _markdown_table(
            [
                "Model",
                "Paired",
                "Mean difference",
                "Difference by type",
                "Mean peer points",
                "Binary Brier",
                "Binary forecast minus yes rate",
                "MC resolved probability",
                "Continuous 80% coverage",
                "Completion tokens",
                "Reasoning tokens",
                "Movement",
            ],
            comparison_rows,
        )
    )
    lines.append("")
    if results.get("batch_summary"):
        lines.extend(["## Batch summary", ""])
        lines.extend(
            _markdown_table(
                ["Batch", "Model", "Paired", "Mean difference"],
                [
                    [item["batch"], item["model"], item["n"], item["mean_difference"]]
                    for item in results["batch_summary"]
                ],
            )
        )
        lines.append("")
    if analysis is not None:
        lines.extend(_render_analysis(analysis))
    if results.get("tails"):
        lines.extend(
            _render_tails({"Pooled across models": results["tails"]["pooled"], **results["tails"]["by_model"]})
        )
    for model in results["models"]:
        lines.extend(_render_result_block(f"{model}", results["by_model"][model]))
    lines.extend(_render_result_block(results["comparison"][-1]["model"], results["ensemble"]))
    return "\n".join(lines)


def _render_result_block(title: str, results: dict[str, Any]) -> list[str]:
    lines = [f"## {title}", ""]
    sections = (
        ("Status", "status"),
        ("Cost", "cost"),
        ("Per question", "per_question"),
        ("Paired rows and exclusions", "paired_rows"),
        ("Absolute scores", "absolute"),
        ("Binary", "binary"),
        ("Multiple choice", "multiple_choice"),
        ("Pooled calibration", "pooled_calibration"),
        ("Continuous forecasts", "continuous"),
        ("Movement", "movement"),
    )
    for section_title, key in sections:
        lines.extend([f"### {section_title}", ""])
        value = results.get(key)
        if key == "per_question":
            rows = [
                [
                    item["question_id"],
                    item.get("batch"),
                    item["qtype"],
                    item["title"],
                    item["resolution"],
                    item["reference_mean"],
                    item["treatment"],
                    item["difference"],
                    item["treatment_vs_reference_draw_1"],
                    item["reference_draw_1_vs_draw_2"],
                ]
                for item in cast(list[dict[str, Any]], value or [])
            ]
            lines.extend(
                _markdown_table(
                    [
                        "Question",
                        "Batch",
                        "Type",
                        "Title",
                        "Resolution",
                        "Reference mean",
                        "Treatment",
                        "Difference",
                        "Treatment vs draw 1",
                        "Draw 1 vs 2",
                    ],
                    rows,
                )
            )
        elif key == "paired_rows":
            paired = cast(list[dict[str, Any]], value or [])
            excluded = cast(list[dict[str, Any]], results.get("excluded", []))
            lines.extend(_markdown_table(["Paired units", "Excluded questions"], [[len(paired), len(excluded)]]))
            if excluded:
                lines.extend(
                    [
                        "",
                        *_markdown_table(
                            ["Question", "Reason"], [[item["question_id"], item["reason"]] for item in excluded]
                        ),
                    ]
                )
        else:
            lines.extend(_markdown_table(["Metric", "Value"], _flatten(value)))
        lines.append("")
    return lines


def _render_analysis(analysis: dict[str, Any]) -> list[str]:
    pooled = analysis["pooled_by_model"]
    weights = pooled.get("group_weights", {})
    lines = [
        "## Hierarchical analysis",
        "",
        f"Type weights used: {_display(weights)}.",
        "",
        "### Pooled across models",
        "",
    ]
    lines.extend(
        _render_prompt_trim_effect_table(f"{pooled['n_units']} questions, {pooled['n_clusters']} events", pooled)
    )
    member_rows = [[name, summary["mean"], _interval(summary)] for name, summary in pooled["normal"]["members"].items()]
    lines.extend(
        ["", "Model effects (normal fit):", "", *_markdown_table(["Model", "Mean", "90% interval"], member_rows)]
    )
    group_rows = [[name, summary["mean"], _interval(summary)] for name, summary in pooled["normal"]["groups"].items()]
    lines.extend(["", "Type effects (normal fit):", "", *_markdown_table(["Type", "Mean", "90% interval"], group_rows)])
    compact_rows = []
    fits_by_name = [
        *((f"Model: {name}", fit) for name, fit in analysis["per_model"].items()),
        ("Ensemble", analysis["ensemble"]),
    ]
    for name, fits in fits_by_name:
        for likelihood in ("normal", "bootstrap", "student_t"):
            effect = fits[likelihood]["effect"]
            label = "Student-t (robust location, not the mean)" if likelihood == "student_t" else likelihood
            compact_rows.append([name, label, effect["mean"], _interval(effect), effect["p_above_zero"]])
    lines.extend(
        [
            "",
            "Individual comparisons:",
            "",
            *_markdown_table(["Comparison", "Likelihood", "Mean", "90% interval", "P(effect > 0)"], compact_rows),
        ]
    )
    for name, fits in [("Pooled after release", analysis.get("pooled_by_model_after_release"))]:
        if fits is not None:
            lines.extend(
                [
                    "",
                    f"### {name}",
                    "",
                    *_render_prompt_trim_effect_table(
                        f"{fits['n_units']} questions, {fits['n_clusters']} events", fits
                    ),
                ]
            )
    for name, fits in fits_by_name:
        influential = [[row["unit_id"], row["mean"]] for row in fits["influential_units"]]
        lines.extend(
            [
                "",
                f"### {name}",
                "",
                "Most influential questions:",
                "",
                *_markdown_table(["Question", "Difference"], influential),
            ]
        )
        lines.append(
            f"Fits disagree: {fits['fits_disagree']}. Sampling diagnostics: "
            + "; ".join(
                f"{likelihood} divergences {fits[likelihood]['diagnostics']['divergences']}, "
                f"max r-hat {fits[likelihood]['diagnostics']['max_r_hat']:.3f}, "
                f"min bulk ESS {fits[likelihood]['diagnostics']['min_ess_bulk']:.0f}"
                for likelihood in ("student_t", "normal")
            )
            + "."
        )
    return lines


def _render_prompt_trim_effect_table(name: str, fits: dict[str, Any]) -> list[str]:
    labels = ("Normal fit", "Bayesian bootstrap", "Student-t (robust location, not the mean)")
    effects = (fits["normal"]["effect"], fits["bootstrap"]["effect"], fits["student_t"]["effect"])
    rows = [
        [label, effect["mean"], _interval(effect), effect["p_above_zero"]]
        for label, effect in zip(labels, effects, strict=True)
    ]
    return [f"### {name}", "", *_markdown_table(["Fit", "Mean", "90% interval", "P(effect > 0)"], rows), ""]


def _render_tails(tails: dict[str, Any]) -> list[str]:
    rows = []
    for scope, summary in tails.items():
        catastrophic = summary["catastrophic_forecast_rate"]
        swing = summary["large_swing_rate"]
        for arm in ("reference", "treatment"):
            for metric, value in catastrophic[arm].items():
                if metric != "treatment_minus_reference":
                    rows.append([scope, f"{arm} forecasts {metric}", value["count"], value["n"], value["rate"], None])
        for comparison in ("treatment_minus_reference_draw_1", "reference_draw_2_minus_draw_1"):
            for metric, value in swing[comparison].items():
                if metric != "difference_from_reference":
                    rows.append([scope, f"{comparison} {metric}", value["count"], value["n"], value["rate"], None])
        for metric, value in catastrophic["treatment_minus_reference"].items():
            rows.append(
                [
                    scope,
                    f"treatment minus reference forecasts {metric}",
                    "",
                    "",
                    value["rate_difference"],
                    value["interval_90"],
                ]
            )
        for metric, value in swing["difference_from_reference"].items():
            rows.append(
                [scope, f"swing rate minus reference {metric}", "", "", value["rate_difference"], value["interval_90"]]
            )
    return [
        "## Tail behaviour",
        "",
        "Rates count individual scored forecasts or paired questions beyond 30 or 50 peer points. Intervals use an event-level Bayesian bootstrap.",
        "",
        *_markdown_table(["Scope", "Measure", "Count", "N", "Rate or difference", "90% interval"], rows),
        "",
    ]


def write_outputs(run_dir: Path, results: dict[str, Any], analysis: dict[str, Any] | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if analysis is not None:
        (run_dir / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "SUMMARY.md").write_text(render_markdown(results, analysis), encoding="utf-8")
    logger.info("Wrote backtest report to %s", run_dir)


@dataclass(frozen=True)
class RunData:
    label: str
    manifest: Manifest
    rows: list[CallRow]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReportInputs:
    runs: list[RunData]
    treatment_arm: str | None
    reference_arm: str
    models: tuple[str, ...]
    question_ids: tuple[int, ...] | None
    ensemble_method: Literal["median", "mean", "production"]
    type_weights: dict[str, float] | None
    mcmc_draws: int
    mcmc_tune: int
    mcmc_chains: int
    mcmc_seed: int
    output_dir: Path
    smoke_checks: bool = False
    model_ability: bool = False
    model_ability_arm: str | None = None


def _selected_runs(inputs: ReportInputs) -> list[RunData]:
    if not inputs.runs:
        raise ValueError("report requires at least one run")
    seen: set[int] = set()
    selected: list[RunData] = []
    for run in inputs.runs:
        ids = {entry.question_id for entry in run.manifest.questions}
        overlap = seen & ids
        if overlap:
            raise ValueError(f"question ids appear in more than one batch: {sorted(overlap)}")
        seen.update(ids)
        chosen = ids if inputs.question_ids is None else ids.intersection(inputs.question_ids)
        manifest = replace(run.manifest, questions=[q for q in run.manifest.questions if q.question_id in chosen])
        selected.append(
            RunData(run.label, manifest, [row for row in run.rows if row.question_id in chosen], run.metadata)
        )
    if inputs.question_ids is not None and set(inputs.question_ids) - seen:
        raise ValueError("question selection contains ids absent from the manifests")
    return selected


def _level_results(inputs: ReportInputs, runs: list[RunData]) -> dict[str, Any]:
    entries = {entry.question_id: entry for run in runs for entry in run.manifest.questions}
    rows = [
        row
        for run in runs
        for row in run.rows
        if row.arm == inputs.reference_arm
        and row.model in inputs.models
        and (inputs.ensemble_method != "production" or row.draw == 1)
    ]
    selected = first_rows(rows, inputs.models)
    by_model: dict[str, Any] = {}
    for model, by_question in selected.items():
        _validate_scored_rows(by_question, inputs.reference_arm)
        levels = []
        excluded = []
        for question_id, entry in entries.items():
            scores = [row.score for row in by_question.get(question_id, {}).values() if _scored(row)]
            if entry.production_spot_peer_score is None or not scores:
                excluded.append(question_id)
                continue
            question = rebuild_question(entry)
            score = statistics.fmean(cast(list[float], scores))
            level = anchored_peer_points(entry, question, manifest_resolution(entry, question), score)
            levels.append(
                {
                    "question_id": question_id,
                    "qtype": entry.qtype,
                    "peer_points": level,
                    "published_peer_points": entry.production_spot_peer_score,
                    "after_release": entry.after_release,
                }
            )
        by_model[model] = {
            "questions": levels,
            "excluded": excluded,
            "n": len(levels),
            "mean_peer_points": statistics.fmean(item["peer_points"] for item in levels) if levels else None,
            "published_peer_points": statistics.fmean(item["published_peer_points"] for item in levels)
            if levels
            else None,
            "mean_difference": statistics.fmean(item["peer_points"] - item["published_peer_points"] for item in levels)
            if levels
            else None,
        }
    if inputs.ensemble_method != "production":
        return {"models": list(inputs.models), "by_model": by_model, "level_report": True}
    ensemble_levels = []
    excluded = []
    for question_id, entry in entries.items():
        members = [
            row
            for model in inputs.models
            for row in selected.get(model, {}).get(question_id, {}).values()
            if _scored(row)
        ]
        if entry.production_spot_peer_score is None or not members:
            excluded.append(question_id)
            continue
        question = rebuild_question(entry)
        resolution = manifest_resolution(entry, question)
        forecast = production_forecast(
            question,
            [cast(float | list[float], row.forecast) for row in members],
            [row.discrete_vote for row in members],
            parser_llm=PARSER_LLM,
        )
        level = anchored_peer_points(entry, question, resolution, score_forecast(question, resolution, forecast))
        ensemble_levels.append(
            {
                "question_id": question_id,
                "qtype": entry.qtype,
                "peer_points": level,
                "published_peer_points": entry.production_spot_peer_score,
                "after_release": entry.after_release,
            }
        )
    by_model["production ensemble"] = {
        "questions": ensemble_levels,
        "excluded": excluded,
        "n": len(ensemble_levels),
        "published_peer_points": statistics.fmean(item["published_peer_points"] for item in ensemble_levels)
        if ensemble_levels
        else None,
        "mean_difference": statistics.fmean(
            item["peer_points"] - item["published_peer_points"] for item in ensemble_levels
        )
        if ensemble_levels
        else None,
        "mean_peer_points": statistics.fmean(item["peer_points"] for item in ensemble_levels)
        if ensemble_levels
        else None,
    }
    return {"models": list(inputs.models), "by_model": by_model, "level_report": True}


def build_results(inputs: ReportInputs) -> dict[str, Any]:
    runs = _selected_runs(inputs)
    if inputs.treatment_arm is None:
        return _level_results(inputs, runs)
    if inputs.ensemble_method == "production":
        raise ValueError("the production experiment writes a single-arm level report and does not support --compare")
    batches = [
        (
            run.label,
            run.manifest,
            [row for row in run.rows if row.arm == inputs.reference_arm],
            [row for row in run.rows if row.arm == inputs.treatment_arm],
        )
        for run in runs
    ]
    return _build_results(
        manifest=runs[0].manifest,
        reference_rows=batches[0][2],
        treatment_rows=batches[0][3],
        models=inputs.models,
        seed=inputs.mcmc_seed,
        method=inputs.ensemble_method,
        batches=batches if len(batches) > 1 else None,
    )


def run_analysis(results: dict[str, Any], inputs: ReportInputs) -> dict[str, Any]:
    runs = _selected_runs(inputs)
    manifest = replace(runs[0].manifest, questions=[entry for run in runs for entry in run.manifest.questions])
    return _run_analysis(
        results,
        manifest=manifest,
        draws=inputs.mcmc_draws,
        tune=inputs.mcmc_tune,
        chains=inputs.mcmc_chains,
        seed=inputs.mcmc_seed,
        allow_diagnostics_warnings=False,
        group_weights=inputs.type_weights,
    )


def write_report(inputs: ReportInputs) -> None:
    results = build_results(inputs)
    analysis = run_analysis(results, inputs) if inputs.treatment_arm is not None else None
    write_outputs(inputs.output_dir, results, analysis)
    if inputs.treatment_arm is not None:
        (inputs.output_dir / "paired_rows.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in results["member_paired_rows"]), encoding="utf-8"
        )
