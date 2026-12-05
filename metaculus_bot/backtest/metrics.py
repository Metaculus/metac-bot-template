"""Scoring summaries and movement metrics for backtest reports."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from forecasting_tools import MetaculusQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import OutOfBoundsResolution

from metaculus_bot.backtest.manifest import (
    Manifest,
    ManifestQuestion,
    manifest_resolution,
    rebuild_question,
)
from metaculus_bot.backtest.reply_scoring import (
    STATUS_SCORED,
    Resolution,
    resolution_label,
    score_published,
)
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.constants import (
    BACKTEST_REPORT_BOOTSTRAP_RESAMPLES,
    BACKTEST_REPORT_ENSEMBLE_MISSING_STATUS,
)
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


def _movement_summary(per_question: Sequence[dict[str, Any]]) -> dict[str, Any]:
    observations: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    shifts: dict[str, list[float]] = defaultdict(list)
    for question in per_question:
        qtype = question["qtype"]
        for name in ("treatment_vs_reference_draw_1", "reference_draw_1_vs_draw_2"):
            value = question[name]
            if value is not None:
                observations[qtype][name].append(float(value))
        if qtype == "binary" and question["treatment_probability"] is not None:
            reference_probabilities = question["reference_draw_probabilities"].values()
            if reference_probabilities:
                shifts[qtype].append(
                    (
                        float(question["treatment_probability"])
                        - statistics.fmean(float(value) for value in reference_probabilities)
                    )
                    * 100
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
        "treatment_draw_scores": {
            draw: _peer_value(row, entry) for draw, row in treatment_draws.items() if _scored(row)
        },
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
        "movement": _movement_summary(per_question),
    }
    result["tails"] = _tail_metrics(per_question, paired, seed=seed)
    result["_tail_details"] = per_question
    result["per_question"] = [
        {key: value for key, value in item.items() if key != "treatment_draw_scores"} for item in per_question
    ]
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
        treatment_draw_scores = question["treatment_draw_scores"]
        forecasts["treatment"].extend((cluster, float(value)) for value in treatment_draw_scores.values())
        if 1 in reference_scores and 1 in treatment_draw_scores:
            swings["treatment_minus_reference_draw_1"].append(
                (cluster, float(treatment_draw_scores[1]) - float(reference_scores[1]))
            )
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
