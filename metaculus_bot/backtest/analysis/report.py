"""Build offline member, correlation and ensemble analysis tables."""

import math
from itertools import combinations
from statistics import fmean
from typing import Any

from metaculus_bot.backtest.analysis.correlations import correlations, filter_members
from metaculus_bot.backtest.analysis.data import AnalysisRun
from metaculus_bot.backtest.analysis.ensembles import evaluate
from metaculus_bot.backtest.analysis.summary import member_summary


def analyze(
    runs: list[AnalysisRun],
    *,
    arms: list[str] | None = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    qtypes: set[str] | None = None,
    min_size: int = 1,
    max_size: int | None = None,
    max_cost: float = float("inf"),
    top: int = 10,
) -> dict[str, Any]:
    available = {arm for run in runs for arm in run.metadata.get("arms", {})}
    chosen = set(arms or (["production_prompt"] if "production_prompt" in available else sorted(available)[:1]))
    if chosen - available:
        raise ValueError(f"unknown arms: {sorted(chosen - available)}")
    members = sorted(
        {
            (arm, model)
            for run in runs
            for arm, metadata in run.metadata.get("arms", {}).items()
            if arm in chosen
            for model in metadata["models"]
        }
    )
    members, unmatched = filter_members(members, include or [], exclude or [])
    if not members:
        raise ValueError("no members selected")
    entries = {
        entry.question_id: entry
        for run in runs
        for entry in run.manifest.questions
        if not qtypes or entry.qtype in qtypes
    }
    rows = [row for run in runs for row in run.rows if row.question_id in entries and (row.arm, row.model) in members]
    summaries = [member_summary(runs, member, qtypes) for member in members]
    matrices = correlations(rows, members)
    all_members = evaluate(entries, rows, members)
    common = {item["question_id"]: entries[item["question_id"]] for item in all_members["per_question"]}
    shared_rows = _panel_shared_rows(rows, all_members)
    candidates = _search_ensembles(
        common,
        shared_rows,
        members,
        summaries=summaries,
        matrices=matrices,
        sizes=range(min_size, min(max_size or len(members), len(members)) + 1),
        max_cost=max_cost,
    )
    per_type = {
        qtype: fmean(item["production"] for item in all_members["per_question"] if item["qtype"] == qtype)
        for qtype in sorted({item["qtype"] for item in all_members["per_question"]})
    }
    leave_one_out = _leave_one_out_results(entries, rows, members, all_members, shared_rows=shared_rows)
    spreads = _score_spreads(entries, summaries)
    return {
        "unmatched_tokens": unmatched,
        "members": summaries,
        "correlations": [{"left": left, "right": right, **value} for (left, right), value in matrices.items()],
        "correlation_matrices": _correlation_matrices(members, matrices),
        "ensemble_questions": len(common),
        "ensembles": candidates[:top],
        "all_members": all_members,
        "per_type": per_type,
        "leave_one_out": leave_one_out,
        "score_spreads": spreads,
        "unanchored_questions": [
            entry.question_id for entry in entries.values() if entry.production_spot_peer_score is None
        ],
    }


def _search_ensembles(
    common: dict[int, Any],
    rows: list,
    members: list,
    *,
    summaries: list[dict[str, Any]],
    matrices: dict,
    sizes: range,
    max_cost: float,
) -> list[dict[str, Any]]:
    """Score every subset on the questions and draws shared by the full panel."""
    candidates = []
    for size in sizes:
        for subset in combinations(members, size):
            cost = _subset_cost(subset, summaries)
            if (cost is None and math.isfinite(max_cost)) or (cost is not None and cost > max_cost):
                continue
            candidates.append(_candidate(subset, cost, evaluate(common, rows, list(subset)), matrices))
    candidates.sort(key=lambda item: (item["production"] is not None, item["production"] or 0), reverse=True)
    return candidates


def _score_spreads(entries: dict[int, Any], summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    spreads = []
    for qid in entries:
        values = [item["per_question"][qid] for item in summaries if qid in item["per_question"]]
        if len(values) > 1:
            spreads.append({"question_id": qid, "members": len(values), "spread": max(values) - min(values)})
    return spreads


def _panel_shared_rows(rows: list, all_members: dict) -> list:
    shared = {(item["question_id"], draw) for item in all_members["per_question"] for draw in item["draw_indices"]}
    return [row for row in rows if (row.question_id, row.draw) in shared]


def _candidate(subset: tuple, cost: float | None, result: dict, matrices: dict) -> dict:
    values = [matrices[pair]["component_pearson"] for pair in combinations(subset, 2)]
    observed = [value for value in values if value is not None]
    diversity = 1 - fmean(observed) if observed else None
    efficiency = (
        result["production"] / cost if result["production"] is not None and cost is not None and cost > 0 else None
    )
    return {"members": list(subset), "cost": cost, "diversity": diversity, "efficiency": efficiency, **result}


def _leave_one_out(member: tuple, result: dict, paired: dict, all_members: dict) -> dict:
    full = {item["question_id"]: item["production"] for item in all_members["per_question"]}
    changes = [
        item["production"] - full[item["question_id"]] for item in paired["per_question"] if item["question_id"] in full
    ]
    return {
        "removed": member,
        "paired_questions": len(changes),
        "paired_draws": paired["draws"],
        "change": fmean(changes) if changes else None,
        **result,
    }


def _subset_cost(subset: tuple, summaries: list[dict[str, Any]]) -> float | None:
    costs = [item["mean_cost_per_question"] for item in summaries if (item["arm"], item["model"]) in subset]
    return None if any(value is None for value in costs) else sum(costs)


def _correlation_matrices(members: list[tuple[str, str]], pairs: dict) -> dict[str, Any]:
    fields = next(iter(pairs.values())).keys()
    return {
        "members": members,
        **{
            field: [[pairs[tuple(sorted((left, right)))][field] for right in members] for left in members]
            for field in fields
        },
    }


def _leave_one_out_results(
    entries: dict, rows: list, members: list, all_members: dict, *, shared_rows: list
) -> list[dict]:
    if len(members) < 2:
        return []
    results = []
    for member in members:
        remaining = [item for item in members if item != member]
        result = evaluate(entries, rows, remaining)
        paired = evaluate(entries, shared_rows, remaining)
        results.append(_leave_one_out(member, result, paired, all_members))
    return results
