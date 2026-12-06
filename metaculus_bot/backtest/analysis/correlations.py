"""Correlate member forecasts after reducing draws within each question."""

from collections import defaultdict
from itertools import combinations_with_replacement
from statistics import fmean

import numpy as np
from scipy.stats import rankdata

from metaculus_bot.backtest.run_dir import CallRow

Member = tuple[str, str]


def filter_members(members: list[Member], includes: list[str], excludes: list[str]) -> tuple[list[Member], list[str]]:
    """Select model labels by case-insensitive substrings and identify unmatched tokens."""
    tokens = includes + excludes
    unmatched = [token for token in tokens if not any(token.casefold() in model.casefold() for _, model in members)]
    selected = [
        member
        for member in members
        if (not includes or any(token.casefold() in member[1].casefold() for token in includes))
        and not any(token.casefold() in member[1].casefold() for token in excludes)
    ]
    return selected, unmatched


def _correlation(left: list[float], right: list[float], *, rank: bool = False) -> float | None:
    if len(left) < 2:
        return None
    x = np.asarray(rankdata(left) if rank else left, dtype=float)
    y = np.asarray(rankdata(right) if rank else right, dtype=float)
    x -= x.mean()
    y -= y.mean()
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.clip(np.dot(x, y) / denominator, -1, 1)) if denominator else None


def correlations(
    rows: list[CallRow], members: list[Member] | None = None
) -> dict[tuple[Member, Member], dict[str, float | int | None]]:
    """Return binary, numeric median-position and multiple-choice component correlations."""
    draws: dict[tuple[int, Member], list[float | list[float]]] = defaultdict(list)
    question_types: dict[int, str] = {}
    for row in rows:
        question_types[row.question_id] = row.qtype
        if row.forecast is not None:
            draws[(row.question_id, (row.arm, row.model))].append(row.forecast)
    forecasts: dict[tuple[int, Member], list[float]] = {}
    for key, values in draws.items():
        vectors = [value if isinstance(value, list) else [value] for value in values]
        if len({len(vector) for vector in vectors}) != 1:
            raise ValueError(f"inconsistent forecast dimensions for {key}")
        forecasts[key] = [fmean(component) for component in zip(*vectors, strict=True)]
    members = sorted(members if members is not None else {member for _, member in forecasts})
    question_ids = sorted({qid for qid, _ in forecasts})
    return {
        (left, right): _pair_correlations(left, right, question_ids, forecasts, question_types=question_types)
        for left, right in combinations_with_replacement(members, 2)
    }


def _pair_correlations(
    left: Member,
    right: Member,
    question_ids: list[int],
    forecasts: dict[tuple[int, Member], list[float]],
    *,
    question_types: dict[int, str],
) -> dict[str, float | int | None]:
    scalar_left: list[float] = []
    scalar_right: list[float] = []
    numeric_left: list[float] = []
    numeric_right: list[float] = []
    component_pearson: list[float] = []
    component_spearman: list[float] = []
    component_questions = 0
    for qid in question_ids:
        a, b = forecasts.get((qid, left)), forecasts.get((qid, right))
        if a is None or b is None:
            continue
        if len(a) != len(b):
            raise ValueError(f"inconsistent forecast dimensions for question {qid}")
        qtype = question_types[qid]
        if qtype == "binary":
            scalar_left.append(a[0])
            scalar_right.append(b[0])
        elif qtype == "multiple_choice":
            component_questions += 1
            pearson = _correlation(a, b)
            spearman = _correlation(a, b, rank=True)
            if pearson is not None:
                component_pearson.append(pearson)
            if spearman is not None:
                component_spearman.append(spearman)
        elif qtype in {"numeric", "discrete"}:
            numeric_left.append(_cdf_median_position(a))
            numeric_right.append(_cdf_median_position(b))
        else:
            raise ValueError(f"unsupported question type for correlations: {qtype}")
    return {
        "binary_questions": len(scalar_left),
        "pearson": _correlation(scalar_left, scalar_right),
        "spearman": _correlation(scalar_left, scalar_right, rank=True),
        "numeric_questions": len(numeric_left),
        "numeric_pearson": _correlation(numeric_left, numeric_right),
        "numeric_spearman": _correlation(numeric_left, numeric_right, rank=True),
        "component_questions": component_questions,
        "component_pearson_questions": len(component_pearson),
        "component_spearman_questions": len(component_spearman),
        "component_pearson": fmean(component_pearson) if component_pearson else None,
        "component_spearman": fmean(component_spearman) if component_spearman else None,
    }


def _cdf_median_position(cdf: list[float]) -> float:
    """Return the CDF median's position on a zero-to-one grid scale."""
    return float(np.interp(0.5, cdf, np.linspace(0, 1, len(cdf))))
