"""Summarize planned calls, outcomes and scores by member."""

from collections import Counter, defaultdict
from statistics import fmean, median
from typing import Any

from metaculus_bot.backtest.analysis.correlations import Member
from metaculus_bot.backtest.analysis.data import AnalysisRun
from metaculus_bot.backtest.analysis.ensembles import peer_score


def member_summary(runs: list[AnalysisRun], member: Member, qtypes: set[str] | None = None) -> dict[str, Any]:
    arm, model = member
    statuses: Counter[str] = Counter()
    scores: dict[int, list[float]] = defaultdict(list)
    types: dict[int, str] = {}
    costs: dict[int, float] = defaultdict(float)
    unanchored: dict[int, list[float]] = defaultdict(list)
    planned = 0
    unknown_costs = 0
    for run in runs:
        metadata = run.metadata.get("arms", {}).get(arm)
        if metadata is None or model not in metadata["models"]:
            continue
        entries = {entry.question_id: entry for entry in run.manifest.questions if not qtypes or entry.qtype in qtypes}
        planned += len(entries) * metadata["draws"]
        types.update({qid: entry.qtype for qid, entry in entries.items()})
        for row in run.rows:
            if row.arm != arm or row.model != model or row.question_id not in entries:
                continue
            statuses[row.status] += 1
            if row.cost_usd is not None:
                costs[row.question_id] += row.cost_usd
            else:
                unknown_costs += 1
            if row.status == "scored":
                if row.score is None or row.forecast is None:
                    raise ValueError(f"scored row for question {row.question_id} needs score and forecast")
                value = peer_score(entries[row.question_id], row.score)
                if value is not None:
                    scores[row.question_id].append(value)
                else:
                    unanchored[row.question_id].append(row.score)
    result = _summarize(
        member, planned=planned, statuses=statuses, scores=scores, types=types, costs=costs, unknown_costs=unknown_costs
    )
    result["unanchored_resolution_log_score"] = _unanchored_scores(unanchored, types)
    return result


def _summarize(
    member: Member,
    *,
    planned: int,
    statuses: Counter[str],
    scores: dict[int, list[float]],
    types: dict[int, str],
    costs: dict[int, float],
    unknown_costs: int,
) -> dict[str, Any]:
    arm, model = member
    statuses["missing"] = planned - sum(statuses.values())
    if statuses["missing"] < 0:
        raise ValueError(f"more rows than planned for {member}")
    if statuses["missing"] == 0:
        del statuses["missing"]
    per_question = {qid: fmean(values) for qid, values in scores.items()}
    values = list(per_question.values())
    by_type = {}
    for qtype in sorted({types[qid] for qid in per_question}):
        type_scores = [value for qid, value in per_question.items() if types[qid] == qtype]
        by_type[qtype] = {"questions": len(type_scores), "mean": fmean(type_scores), "median": median(type_scores)}
    return {
        "arm": arm,
        "model": model,
        "planned": planned,
        "scored": statuses["scored"],
        "coverage": statuses["scored"] / planned if planned else None,
        "mean": fmean(values) if values else None,
        "median": median(values) if values else None,
        "per_type": by_type,
        "per_question": per_question,
        "statuses": dict(statuses),
        "mean_cost_per_question": sum(costs.values()) / len(costs) if costs and not unknown_costs else None,
        "unknown_costs": unknown_costs,
    }


def _unanchored_scores(scores: dict[int, list[float]], types: dict[int, str]) -> dict[str, dict[str, float | int]]:
    question_scores = {qid: fmean(values) for qid, values in scores.items()}
    result = {}
    for qtype in sorted({types[qid] for qid in question_scores}):
        values = [value for qid, value in question_scores.items() if types[qid] == qtype]
        result[qtype] = {"questions": len(values), "mean": fmean(values), "median": median(values)}
    return result
