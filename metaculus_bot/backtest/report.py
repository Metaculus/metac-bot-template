"""Reports comparing backtest arms and their scores on the peer scale."""

from __future__ import annotations

import json
import logging
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

from metaculus_bot.backtest.ensemble import mean_forecast, median_forecast, production_forecast, score_forecast
from metaculus_bot.backtest.manifest import (
    Manifest,
    ManifestQuestion,
    manifest_resolution,
    rebuild_question,
)
from metaculus_bot.backtest.metrics import (
    _build_model_results,
    _paired_difference_by_type,
    _scored,
    _tail_metrics,
    _validate_scored_rows,
    anchored_peer_points,
)
from metaculus_bot.backtest.model_call import EMPTY_REPLY_ERROR
from metaculus_bot.backtest.reply_scoring import (
    STATUS_API_ERROR,
    STATUS_SCORED,
)
from metaculus_bot.backtest.report_render import write_outputs
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.constants import (
    BACKTEST_REPORT_ENSEMBLE_MISSING_STATUS,
)
from metaculus_bot.llm_configs import PARSER_LLM
from metaculus_bot.performance_analysis.paired_comparison import PairedScoreRow, compare_paired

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
    pooled_questions = [item for block in by_model.values() for item in block["_tail_details"]]
    pooled_paired_rows = [row for block in by_model.values() for row in block["paired_rows"]]
    tails = {
        "pooled": _tail_metrics(pooled_questions, pooled_paired_rows, seed=seed),
        "by_model": {model: by_model[model]["tails"] for model in models},
    }
    for block in [*by_model.values(), ensemble]:
        del block["_tail_details"]
    return {
        "models": list(models),
        "by_model": by_model,
        "ensemble": ensemble,
        "member_paired_rows": member_paired_rows,
        "comparison": comparison,
        "tails": tails,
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
