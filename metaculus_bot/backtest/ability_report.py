"""Optional pooled ability fit on saved backtest scores, with question offsets shared across arms."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import polars as pl

from metaculus_bot.backtest.reply_scoring import STATUS_SCORED
from metaculus_bot.backtest.report import ReportInputs, _selected_runs, first_rows
from metaculus_bot.performance_analysis.model_ability import (
    AbilityData,
    Spec,
    ability_draws,
    all_pairs,
    fit_ability,
    fit_diagnostics,
    linking_components,
    pairwise_table,
    type_weights,
)
from metaculus_bot.performance_analysis.posterior_summary import interval_summary


def _scored_records(inputs: ReportInputs) -> list[dict[str, Any]]:
    records = []
    for run in _selected_runs(inputs):
        entries = {entry.question_id: entry for entry in run.manifest.questions}
        arms = sorted({row.arm for row in run.rows}) if inputs.model_ability_arm is None else [inputs.model_ability_arm]
        for arm in arms:
            selected = first_rows([row for row in run.rows if row.arm == arm], inputs.models)
            rows = [
                row for by_question in selected.values() for draws in by_question.values() for row in draws.values()
            ]
            for row in rows:
                if row.status != STATUS_SCORED:
                    continue
                if row.score is None or not np.isfinite(row.score):
                    raise ValueError(
                        f"scored row has no finite score: {row.question_id}, {row.model}, {arm}, {row.draw}"
                    )
                records.append(
                    {
                        "forecast_key": str(row.question_id),
                        "question_id": row.question_id,
                        "model": json.dumps([row.model, arm]),
                        "question_type": entries[row.question_id].qtype,
                        "score": row.score,
                    }
                )
    return records


def prepare_report_ability_data(inputs: ReportInputs) -> tuple[AbilityData, dict[str, dict[str, str]]]:
    """Average scored draws per question and model/arm, retaining shared questions and exact saved scores."""
    records = _scored_records(inputs)
    if not records:
        raise ValueError("model ability selection has no scored rows")
    frame = (
        pl.DataFrame(records)
        .group_by("forecast_key", "question_id", "model", "question_type")
        .agg(pl.col("score").mean())
        .sort("forecast_key", "model")
    )
    n_entity_rows = frame.height
    frame = frame.filter(pl.len().over("forecast_key") >= 2)
    if frame.is_empty():
        raise ValueError("model ability needs questions with at least two scored model/arm entities")
    question_keys, question_index = np.unique(frame["forecast_key"].to_numpy(), return_inverse=True)
    models, model_index = np.unique(frame["model"].to_numpy(), return_inverse=True)
    question_types = frame.unique("forecast_key").sort("forecast_key")["question_type"].to_numpy()
    types, question_type_index = np.unique(question_types, return_inverse=True)
    data = AbilityData(
        scores=frame["score"].to_numpy(),
        question_index=question_index,
        model_index=model_index,
        question_keys=tuple(question_keys),
        question_type_index=question_type_index,
        models=tuple(models),
        types=tuple(types),
        rows=frame.to_pandas(),
        excluded={"single_entity_rows": n_entity_rows - frame.height},
    )
    components = linking_components(data)
    if len(components) > 1:
        raise ValueError(f"model ability graph is disconnected: {components}")
    return data, {entity: dict(zip(("model", "arm"), json.loads(entity), strict=True)) for entity in data.models}


def write_model_ability_report(inputs: ReportInputs) -> None:
    """Append the opt-in pooled analysis after any experiment's ordinary report writer."""
    if not inputs.model_ability:
        return
    data, entities = prepare_report_ability_data(inputs)
    inference = fit_ability(
        data,
        spec=Spec.POOLED,
        draws=inputs.mcmc_draws,
        tune=inputs.mcmc_tune,
        chains=inputs.mcmc_chains,
        seed=inputs.mcmc_seed,
    )
    diagnostics = fit_diagnostics(inference)
    weights = type_weights(data, inference).to_dict(orient="records")
    draws = ability_draws(data, inference)
    abilities = [
        {"entity": entity, **entities[entity], **interval_summary(draws[:, index])}
        for index, entity in enumerate(data.models)
    ]
    output: dict[str, Any] = {
        "spec": Spec.POOLED.value,
        "score_scale": "saved own-score points",
        "arm": inputs.model_ability_arm,
        "draw_reduction": "mean scored draws per question and model/arm",
        "n_questions": len(data.question_keys),
        "n_rows": len(data.scores),
        "excluded": data.excluded,
        "entities": entities,
        "abilities": abilities,
        "type_weights": weights,
        "pairwise": pairwise_table(data, inference, all_pairs(data.models)).to_dict(orient="records"),
        "diagnostics": diagnostics,
    }
    inputs.output_dir.mkdir(parents=True, exist_ok=True)
    (inputs.output_dir / "model_ability.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    lines = [
        "",
        "## Model ability",
        "",
        "This pooled fit uses saved own-score points with one shared offset per question. "
        "Each model/arm is a separate entity; repeated scored draws are averaged per entity and question.",
        "",
        "| Model | Arm | Ability | 90% interval |",
        "| --- | --- | ---: | --- |",
    ]
    for row in abilities:
        low, high = row["interval_90"]
        lines.append(f"| {row['model']} | {row['arm']} | {row['mean']:.3f} | [{low:.3f}, {high:.3f}] |")
    lines.extend(["", "| Question type | Rows | Share of weight |", "| --- | ---: | ---: |"])
    for row in weights:
        lines.append(f"| {row['question_type']} | {row['rows']} | {row['share_of_weight']:.3f} |")
    lines.extend(
        [
            "",
            "### Limitations",
            "",
            "Ability is relative to the fitted entities' mean. The fit uses type-specific noise and a single "
            "ability per entity, without the production hierarchy's vendor, release-date or type-specific ability terms. "
            "Questions with one scored entity carry no contrast and are excluded. Missing forecasts are not imputed. "
            "The fit does not model dependence among distinct questions from the same event.",
            "The pooled fit weights types by their row counts divided by noise variance, rather than the paired report's type mix.",
            "",
        ]
    )
    with (inputs.output_dir / "SUMMARY.md").open("a", encoding="utf-8") as summary:
        summary.write("\n".join(lines))
