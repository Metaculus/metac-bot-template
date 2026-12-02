"""Descriptive reports for the DeepSeek prompt-trim benchmark."""

from __future__ import annotations

import json
import logging
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from forecasting_tools import MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import OutOfBoundsResolution

from metaculus_bot.performance_analysis.paired_comparison import PairedScoreRow, compare_paired
from metaculus_bot.scoring_common import baseline_to_peer_factor, brier_score, resolution_to_bucket_index
from scripts.probes.bench_common.records import STATUS_SCORED, resolution_label
from scripts.probes.cross_pollination_bench.manifest import (
    Manifest,
    ManifestQuestion,
    bench_resolution,
    rebuild_question,
)
from scripts.probes.cross_pollination_bench.movement import forecast_distance
from scripts.probes.cross_pollination_bench.report import _interval, _render_effect_table
from scripts.probes.cross_pollination_bench.rows import STAGE_FIRST, BenchCallRow

logger = logging.getLogger(__name__)
BOOTSTRAP_RESAMPLES = 5_000
MAX_INLINE_LIST = 12


def deepseek_first_rows(rows: Sequence[BenchCallRow]) -> dict[int, dict[int, BenchCallRow]]:
    selected: dict[int, dict[int, BenchCallRow]] = defaultdict(dict)
    for row in rows:
        if row.model != "deepseek" or row.stage != STAGE_FIRST:
            continue
        if row.draw in selected[row.question_id]:
            raise ValueError(f"duplicate DeepSeek first row for question {row.question_id}, draw {row.draw}")
        selected[row.question_id][row.draw] = row
    return dict(selected)


def _validate_scored_rows(rows_by_question: dict[int, dict[int, BenchCallRow]], arm: str) -> None:
    for question_id, draws in rows_by_question.items():
        for draw, row in draws.items():
            if row.status == STATUS_SCORED and (row.score is None or row.forecast is None):
                raise ValueError(f"{arm} question {question_id}, draw {draw}: scored row needs score and forecast")


def _rows_for_arm(rows_by_question: dict[int, dict[int, BenchCallRow]]) -> list[BenchCallRow]:
    return [row for draws in rows_by_question.values() for row in draws.values()]


def _mean_median(values: Sequence[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
    }


def _cost_summary(rows: Sequence[BenchCallRow]) -> dict[str, Any]:
    result: dict[str, Any] = {"n_calls": len(rows)}
    for field in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "elapsed_s"):
        values = [float(getattr(row, field)) for row in rows]
        summary = _mean_median(values)
        result[field] = {"mean": summary["mean"], "median": summary["median"]}
    costs = [row.cost_usd for row in rows if row.cost_usd is not None]
    result["cost_usd"] = {"total": sum(costs), "mean": statistics.fmean(costs) if costs else None}
    result["cost_usd_n"] = len(costs)
    return result


def _arm_status(rows: Sequence[BenchCallRow]) -> dict[str, Any]:
    scored = [row for row in rows if row.status == STATUS_SCORED]
    return {
        "statuses": dict(Counter(row.status for row in rows)),
        "scored_rungs": dict(Counter(row.rung or "missing" for row in scored)),
        "failed_question_ids": sorted({row.question_id for row in rows if row.status != STATUS_SCORED}),
    }


def _peer_value(row: BenchCallRow, entry: ManifestQuestion) -> float:
    if row.score is None:
        raise ValueError(f"scored row for question {row.question_id} has no score")
    return row.score * baseline_to_peer_factor(entry.qtype, n_options=entry.n_options)


def _scored(row: BenchCallRow | None) -> bool:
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
    question_observations: dict[int, list[tuple[float, float]]], *, seed: int, resamples: int = BOOTSTRAP_RESAMPLES
) -> dict[str, Any]:
    question_ids = sorted(question_observations)
    if not question_ids:
        return {"interval_90": None, "resamples": resamples, "bootstrap_unit": "question"}
    generator = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sampled_ids = generator.choice(question_ids, size=len(question_ids), replace=True)
        sampled = [observation for qid in sampled_ids for observation in question_observations[int(qid)]]
        ece = _reliability(sampled)["ece"]
        estimates[index] = float(cast(float, ece))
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
    entries: dict[int, ManifestQuestion], rows_by_question: dict[int, dict[int, BenchCallRow]], *, seed: int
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
        "current_draws": summarize(dict(draw_forecasts)),
        "current_per_question_mean": summarize(mean_forecasts),
    }


def _mc_summary(
    entries: dict[int, ManifestQuestion], rows_by_question: dict[int, dict[int, BenchCallRow]], *, seed: int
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


def _pit(row: BenchCallRow, entry: ManifestQuestion) -> float:
    if not isinstance(row.forecast, list):
        raise ValueError(f"question {row.question_id}: continuous forecast must be a CDF list")
    question = rebuild_question(entry)
    if not isinstance(question, NumericQuestion):
        raise TypeError(f"question {row.question_id}: expected numeric question")
    cdf = [float(value) for value in row.forecast]
    if len(cdf) < 2:
        raise ValueError(f"question {row.question_id}: CDF must have at least two values")
    resolution = bench_resolution(entry, question)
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
    entries: dict[int, ManifestQuestion], rows_by_question: dict[int, dict[int, BenchCallRow]]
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
    current: dict[int, dict[int, BenchCallRow]],
    trimmed: dict[int, dict[int, BenchCallRow]],
) -> dict[str, Any]:
    observations: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    shifts: dict[str, list[float]] = defaultdict(list)
    for qid, entry in entries.items():
        current_one = current.get(qid, {}).get(1)
        current_two = current.get(qid, {}).get(2)
        trimmed_one = trimmed.get(qid, {}).get(1)
        if (
            current_one is not None
            and current_one.status == STATUS_SCORED
            and trimmed_one is not None
            and trimmed_one.status == STATUS_SCORED
        ):
            observations[entry.qtype]["trimmed_vs_current_draw_1"].append(
                forecast_distance(entry.qtype, cast(Any, trimmed_one.forecast), cast(Any, current_one.forecast))
            )
            if entry.qtype == "binary":
                current_probabilities = [
                    float(cast(float, row.forecast)) for row in current.get(qid, {}).values() if _scored(row)
                ]
                shifts[entry.qtype].append(
                    (float(cast(float, trimmed_one.forecast)) - statistics.fmean(current_probabilities)) * 100
                )
        if (
            current_one is not None
            and current_one.status == STATUS_SCORED
            and current_two is not None
            and current_two.status == STATUS_SCORED
        ):
            observations[entry.qtype]["current_draw_1_vs_draw_2"].append(
                forecast_distance(entry.qtype, cast(Any, current_one.forecast), cast(Any, current_two.forecast))
            )
    result: dict[str, Any] = {}
    for name in {"trimmed_vs_current_draw_1", "current_draw_1_vs_draw_2"}:
        values = [value for by_type in observations.values() for value in by_type[name]]
        result.setdefault("overall", {})[name] = _mean_median(values)
    result["overall"]["binary_signed_shift_percentage_points"] = _mean_median(shifts["binary"])
    for qtype, by_name in observations.items():
        result[qtype] = {
            name: _mean_median(by_name[name]) for name in ("trimmed_vs_current_draw_1", "current_draw_1_vs_draw_2")
        }
        result[qtype]["binary_signed_shift_percentage_points"] = (
            _mean_median(shifts[qtype]) if qtype == "binary" else None
        )
    return result


def _question_result(
    entry: ManifestQuestion,
    current_draws: dict[int, BenchCallRow],
    trimmed_row: BenchCallRow | None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    scored_current = {draw: row for draw, row in current_draws.items() if _scored(row)}
    current_peer = {draw: _peer_value(row, entry) for draw, row in scored_current.items()}
    trimmed_peer = (
        _peer_value(trimmed_row, entry) if trimmed_row is not None and trimmed_row.status == STATUS_SCORED else None
    )
    current_mean = statistics.fmean(current_peer.values()) if current_peer else None
    difference = trimmed_peer - current_mean if trimmed_peer is not None and current_mean is not None else None
    question = rebuild_question(entry)
    item: dict[str, Any] = {
        "question_id": entry.question_id,
        "qtype": entry.qtype,
        "title": entry.title,
        "resolution": resolution_label(bench_resolution(entry, question)),
        "current_draw_scores": current_peer,
        "current_mean": current_mean,
        "trimmed": trimmed_peer,
        "difference": difference,
        "trimmed_vs_current_draw_1": None,
        "current_draw_1_vs_draw_2": None,
    }
    if entry.qtype == "binary":
        item["current_draw_probabilities"] = {draw: row.forecast for draw, row in scored_current.items()}
        item["trimmed_probability"] = (
            trimmed_row.forecast if trimmed_row is not None and trimmed_row.status == STATUS_SCORED else None
        )
    current_one, current_two = current_draws.get(1), current_draws.get(2)
    if (
        trimmed_row is not None
        and trimmed_row.status == STATUS_SCORED
        and current_one is not None
        and current_one.status == STATUS_SCORED
    ):
        item["trimmed_vs_current_draw_1"] = forecast_distance(
            entry.qtype, cast(Any, trimmed_row.forecast), cast(Any, current_one.forecast)
        )
    if (
        current_one is not None
        and current_one.status == STATUS_SCORED
        and current_two is not None
        and current_two.status == STATUS_SCORED
    ):
        item["current_draw_1_vs_draw_2"] = forecast_distance(
            entry.qtype, cast(Any, current_one.forecast), cast(Any, current_two.forecast)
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
    if trimmed_peer is None:
        reasons.append("trimmed missing or unscored")
    if current_mean is None:
        reasons.append("current missing or unscored")
    excluded = {"question_id": entry.question_id, "reason": "; ".join(reasons)} if reasons else None
    return item, paired, excluded


def _paired_and_question_rows(
    manifest: Manifest,
    current: dict[int, dict[int, BenchCallRow]],
    trimmed: dict[int, dict[int, BenchCallRow]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    per_question: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for entry in manifest.questions:
        item, paired_row, excluded_row = _question_result(
            entry, current.get(entry.question_id, {}), trimmed.get(entry.question_id, {}).get(1)
        )
        per_question.append(item)
        if paired_row is not None:
            paired.append(paired_row)
        if excluded_row is not None:
            excluded.append(excluded_row)
    return per_question, paired, excluded


def _absolute_arm(
    rows_by_qid: dict[int, dict[int, BenchCallRow]], entries: dict[int, ManifestQuestion], *, current_arm: bool
) -> dict[str, Any]:
    by_type: dict[str, list[BenchCallRow]] = defaultdict(list)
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
    if current_arm:
        first_draw = [row for row in flat if row.draw == 1]
        per_question_means = [
            statistics.fmean(_peer_value(row, entries[qid]) for row in draws.values() if _scored(row))
            for qid, draws in rows_by_qid.items()
            if any(_scored(row) for row in draws.values())
        ]
        result["current_draw_1"] = {
            "mean_peer_points": statistics.fmean(_peer_value(row, entries[row.question_id]) for row in first_draw)
            if first_draw
            else None,
            "n": len(first_draw),
        }
        result["current_mean_of_draws"] = {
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
    sources: Sequence[dict[int, dict[int, BenchCallRow]]], entries: dict[int, ManifestQuestion]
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


def build_results(
    *, manifest: Manifest, current_rows: Sequence[BenchCallRow], trimmed_rows: Sequence[BenchCallRow], seed: int = 0
) -> dict[str, Any]:
    current, trimmed = deepseek_first_rows(current_rows), deepseek_first_rows(trimmed_rows)
    _validate_scored_rows(current, "current")
    _validate_scored_rows(trimmed, "trimmed")
    entries = {entry.question_id: entry for entry in manifest.questions}
    unknown = (set(current) | set(trimmed)) - entries.keys()
    if unknown:
        raise ValueError(f"call rows contain questions absent from manifest: {sorted(unknown)}")
    per_question, paired, excluded = _paired_and_question_rows(manifest, current, trimmed)
    current_rows_selected, trimmed_rows_selected = _rows_for_arm(current), _rows_for_arm(trimmed)
    pooled_current, pooled_trimmed = _pooled_observations((current, trimmed), entries)
    binary_current = _binary_summary(entries, current, seed=seed)
    binary_trimmed = _binary_summary(entries, trimmed, seed=seed)
    pooled_current_summary, pooled_trimmed_summary = (
        _calibration_summary(pooled_current, seed=seed),
        _calibration_summary(pooled_trimmed, seed=seed),
    )
    return {
        "status": {"current": _arm_status(current_rows_selected), "trimmed": _arm_status(trimmed_rows_selected)},
        "cost": {"current": _cost_summary(current_rows_selected), "trimmed": _cost_summary(trimmed_rows_selected)},
        "per_question": per_question,
        "paired_rows": paired,
        "excluded": excluded,
        "absolute": {
            "current": _absolute_arm(current, entries, current_arm=True),
            "trimmed": _absolute_arm(trimmed, entries, current_arm=False),
            "paired_difference_by_type": _paired_difference_by_type(paired),
        },
        "binary": {
            "current": {
                "draws": binary_current["current_draws"],
                "per_question_mean": binary_current["current_per_question_mean"],
            },
            "trimmed": binary_trimmed["current_draws"],
        },
        "multiple_choice": {
            "current": _mc_summary(entries, current, seed=seed),
            "trimmed": _mc_summary(entries, trimmed, seed=seed),
        },
        "pooled_calibration": {"current": pooled_current_summary, "trimmed": pooled_trimmed_summary},
        "continuous": {
            "current": _continuous_summary(entries, current),
            "trimmed": _continuous_summary(entries, trimmed),
        },
        "movement": _movement_summary(entries, current, trimmed),
    }


def run_analysis(
    paired_rows: Sequence[dict[str, Any]],
    *,
    manifest: Manifest,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    allow_diagnostics_warnings: bool,
) -> dict[str, Any]:
    fit_options = {
        "draws": draws,
        "tune": tune,
        "chains": chains,
        "seed": seed,
        "allow_diagnostics_warnings": allow_diagnostics_warnings,
        "thresholds": (2.0,),
    }
    model_rows = [
        PairedScoreRow(**{key: row[key] for key in ("unit_id", "cluster_id", "group", "replicate", "difference")})
        for row in paired_rows
    ]
    result: dict[str, Any] = {"paired": compare_paired(model_rows, **fit_options)}
    after_ids = {str(entry.question_id) for entry in manifest.questions if entry.after_release}
    after = [row for row in model_rows if row.unit_id in after_ids]
    if len(after) >= 10:
        result["after_release"] = compare_paired(after, **fit_options)
    return result


def _display(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if value is None:
        return "—"
    if isinstance(value, list) and len(value) > MAX_INLINE_LIST:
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
    lines = ["# Prompt-trim bench report", "", "Effect sign: trimmed minus current (positive = trimmed better).", ""]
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
    for title, key in sections:
        lines.extend([f"## {title}", ""])
        value = results.get(key)
        if key == "per_question":
            rows = [
                [
                    item["question_id"],
                    item["qtype"],
                    item["title"],
                    item["resolution"],
                    item["current_mean"],
                    item["trimmed"],
                    item["difference"],
                    item["trimmed_vs_current_draw_1"],
                    item["current_draw_1_vs_draw_2"],
                ]
                for item in cast(list[dict[str, Any]], value or [])
            ]
            lines.extend(
                _markdown_table(
                    [
                        "Question",
                        "Type",
                        "Title",
                        "Resolution",
                        "Current mean",
                        "Trimmed",
                        "Difference",
                        "Trimmed vs draw 1",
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
    if analysis is not None:
        lines.extend(_render_analysis(analysis))
    return "\n".join(lines)


def _render_analysis(analysis: dict[str, Any]) -> list[str]:
    lines = ["## Paired analysis (trimmed minus mean of the two current draws, peer points per question)", ""]
    for name, fits in analysis.items():
        lines.extend(_render_effect_table(f"{name}: {fits['n_units']} questions, {fits['n_clusters']} events", fits))
        group_rows = [
            [group, summary["mean"], _interval(summary)] for group, summary in fits["student_t"]["groups"].items()
        ]
        lines.extend(
            ["Type effects (Student-t model):", "", *_markdown_table(["Type", "Mean", "90% interval"], group_rows)]
        )
        influential = [[row["unit_id"], row["mean"]] for row in fits["influential_units"]]
        lines.extend(["", "Most influential questions:", "", *_markdown_table(["Question", "Difference"], influential)])
        lines.extend(
            [
                "",
                f"Fits disagree: {fits['fits_disagree']}. Sampling diagnostics: "
                + "; ".join(
                    f"{likelihood} divergences {fits[likelihood]['diagnostics']['divergences']}, "
                    f"max r-hat {fits[likelihood]['diagnostics']['max_r_hat']:.3f}, "
                    f"min bulk ESS {fits[likelihood]['diagnostics']['min_ess_bulk']:.0f}"
                    for likelihood in ("student_t", "normal")
                )
                + ".",
                "",
            ]
        )
    return lines


def write_outputs(run_dir: Path, results: dict[str, Any], analysis: dict[str, Any] | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if analysis is not None:
        (run_dir / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "SUMMARY.md").write_text(render_markdown(results, analysis), encoding="utf-8")
    logger.info("Wrote prompt-trim report to %s", run_dir)
