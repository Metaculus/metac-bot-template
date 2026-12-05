"""Explicit, offline ability fitting for the questions in a residual round."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from metaculus_bot.performance_analysis import model_ability
from metaculus_bot.performance_analysis.id_mapping import record_platform
from metaculus_bot.performance_analysis.posterior_summary import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TUNE
from metaculus_bot.performance_analysis.round_dataset import RoundDataset


def fit_round_ability(
    dataset: RoundDataset,
    *,
    index_dir: Path | None = None,
    spec: model_ability.Spec = model_ability.Spec.HIERARCHICAL,
    draws: int = DEFAULT_DRAWS,
    tune: int = DEFAULT_TUNE,
    chains: int = DEFAULT_CHAINS,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Fit shared model abilities only when a trace index is explicitly supplied.

    The trace index supplies scored member rows; the round controls question membership and era tags.
    Output goes under the round's ``model_ability`` directory, including coverage before fit exclusions.
    """
    if index_dir is None:
        return None
    records = {
        str(record["question_id"]): record
        for record in dataset.records
        if record_platform(record) == model_ability.PLATFORM
    }
    rows = model_ability.load_member_rows(index_dir)
    rows = rows.loc[rows["platform"] == model_ability.PLATFORM].copy()
    index_ids = set(rows["question_id"].astype(str))
    selected = rows.loc[rows["question_id"].astype(str).isin(records)].copy()
    if selected.empty:
        raise ValueError("the trace index has no rankable member rows for this round")
    question_ids = selected["question_id"].astype(str)
    for column, record_field in (("question_type", "type"), ("config_era", "config_era")):
        expected = question_ids.map({qid: record[record_field] for qid, record in records.items()})
        mismatched = selected[column] != expected
        if mismatched.any():
            raise ValueError(
                f"trace index {column} differs from the round for questions "
                f"{question_ids.loc[mismatched].unique().tolist()}"
            )
    coverage = {
        "metaculus_round_questions": len(records),
        "round_questions_with_rankable_members": int(selected["question_id"].nunique()),
        "round_questions_without_rankable_members": sorted(set(records) - index_ids),
        "index_questions_outside_round": len(index_ids - set(records)),
        "selected_member_rows_before_fit_exclusions": len(selected),
    }
    data = model_ability.prepare_ability_data(selected, merge_free_routes=spec is model_ability.Spec.HIERARCHICAL)
    inference = model_ability.fit_ability(data, spec=spec, draws=draws, tune=tune, chains=chains, seed=seed)
    output_dir = dataset.spec.round_dir / "model_ability"
    summary = model_ability.write_outputs(data, inference, output_dir)
    summary["round_coverage"] = coverage
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
