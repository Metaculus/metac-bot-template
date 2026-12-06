"""Score ensembles on matching draws for each resolved question."""

from collections import defaultdict
from statistics import fmean
from typing import Any, cast

from metaculus_bot.backtest.analysis.correlations import Member
from metaculus_bot.backtest.ensemble import mean_forecast, median_forecast, production_forecast, score_forecast
from metaculus_bot.backtest.manifest import ManifestQuestion, manifest_resolution, rebuild_question
from metaculus_bot.backtest.metrics import anchored_peer_points
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.llm_configs import PARSER_LLM


def evaluate(entries: dict[int, ManifestQuestion], rows: list[CallRow], members: list[Member]) -> dict[str, Any]:
    """Aggregate matching draws and average scores within questions before averaging questions."""
    if not members:
        raise ValueError("an ensemble requires at least one member")
    selected = set(members)
    by_question: dict[int, dict[Member, dict[int, CallRow]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        member = (row.arm, row.model)
        if member in selected and row.status == "scored" and row.forecast is not None:
            by_question[row.question_id][member][row.draw] = row
    results = []
    for qid, per_member in by_question.items():
        if any(member not in per_member for member in members):
            continue
        common_draws = set.intersection(*(set(per_member[member]) for member in members))
        if not common_draws:
            continue
        entry = entries[qid]
        if entry.production_spot_peer_score is None:
            continue
        question = rebuild_question(entry)
        resolution = manifest_resolution(entry, question)
        scores: dict[str, list[float]] = defaultdict(list)
        for draw in sorted(common_draws):
            panel = [per_member[member][draw] for member in members]
            forecasts = [cast(float | list[float], row.forecast) for row in panel]
            aggregates = {
                "mean": mean_forecast(question, forecasts),
                "median": median_forecast(question, forecasts),
                "production": production_forecast(
                    question, forecasts, [r.discrete_vote for r in panel], parser_llm=PARSER_LLM
                ),
            }
            for method, forecast in aggregates.items():
                scores[method].append(
                    anchored_peer_points(entry, question, resolution, score_forecast(question, resolution, forecast))
                )
        results.append(
            {
                "question_id": qid,
                "qtype": entry.qtype,
                "draws": len(common_draws),
                "draw_indices": sorted(common_draws),
                **{method: fmean(values) for method, values in scores.items()},
            }
        )
    return {
        "questions": len(results),
        "draws": sum(item["draws"] for item in results),
        **{
            method: fmean(item[method] for item in results) if results else None
            for method in ("production", "mean", "median")
        },
        "per_question": results,
    }
