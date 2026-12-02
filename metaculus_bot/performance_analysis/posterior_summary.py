"""Shared posterior summaries and sampler diagnostics for offline analyses."""

from __future__ import annotations

import logging
from typing import Any, cast

import arviz as az
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Strict on purpose (operator ruling 2026-12-02): a fit with any divergence, R-hat at 1.01 or thin effective samples
# is a model defect to fix, not a caveat to report.
MAX_R_HAT = 1.005
MIN_EFFECTIVE_SAMPLE_SIZE = 1000.0
MAX_DIVERGENCES = 0

# Eight parallel chains of 4,000 draws: the strict sampler gate needs bulk and tail ESS of at least 1,000 on every
# parameter, and the question-level scale in the paired Student-t fits and the type-pooling fit mixes slowly (bulk ESS 1,100-1,400 at 2,000 draws per
# chain, R-hat 1.003-1.006 across seeds with no divergences). Chains run in parallel processes (cores=chains).
# 0.999 rather than 0.99: the member scale in the three-model cross-pollination fit rests on two degrees of freedom,
# and at 0.99 its prior-driven upper tail still produced 2-7 divergences per seed; at 0.999, none on three seeds.
TARGET_ACCEPT = 0.999
DEFAULT_CHAINS = 8
DEFAULT_DRAWS = 4000
DEFAULT_TUNE = 2000


def interval_summary(values: np.ndarray) -> dict[str, Any]:
    return {
        "mean": float(np.mean(values)),
        "interval_90": np.quantile(values, [0.05, 0.95]).tolist(),
        "interval_95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def sampling_diagnostics(inference: Any, *, allow_diagnostics_warnings: bool) -> dict[str, Any]:
    summary = cast(pd.DataFrame, az.summary(inference, kind="diagnostics", round_to="none"))
    rhat = summary["r_hat"]
    ess_bulk = summary["ess_bulk"]
    ess_tail = summary["ess_tail"]
    divergences = int(inference.sample_stats["diverging"].sum())
    sample_count = int(inference.sample_stats["diverging"].size)
    invalid = bool(
        rhat.isna().any()
        or (rhat > MAX_R_HAT).any()
        or ess_bulk.isna().any()
        or (ess_bulk < MIN_EFFECTIVE_SAMPLE_SIZE).any()
        or ess_tail.isna().any()
        or (ess_tail < MIN_EFFECTIVE_SAMPLE_SIZE).any()
        or divergences > MAX_DIVERGENCES
    )
    if invalid:
        message = (
            f"Sampling diagnostics failed: {divergences} divergences, max R-hat {rhat.max():.4f} (limit {MAX_R_HAT}), "
            f"min bulk ESS {ess_bulk.min():.0f} and tail ESS {ess_tail.min():.0f} (floor {MIN_EFFECTIVE_SAMPLE_SIZE:.0f})"
        )
        if not allow_diagnostics_warnings:
            raise ValueError(message)
        logger.warning(message)
    clean_summary = summary.replace([np.inf, -np.inf], np.nan).reset_index()
    return {
        "max_r_hat": finite_or_none(rhat.max()),
        "min_ess_bulk": finite_or_none(ess_bulk.min()),
        "min_ess_tail": finite_or_none(ess_tail.min()),
        "divergences": divergences,
        "draws": sample_count,
        "passed": not invalid,
        "parameters": clean_summary.astype(object).where(clean_summary.notna(), None).to_dict(orient="records"),
    }


def finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None
