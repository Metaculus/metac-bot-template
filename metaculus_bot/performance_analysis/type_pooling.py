"""Bayesian partial pooling of spot-peer scores by question type and era."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pymc as pm

from metaculus_bot.performance_analysis.collector import load_dataset
from metaculus_bot.performance_analysis.era_gap import ERA_FIELD, SECONDS_PER_DAY, in_exclusion_cohort
from metaculus_bot.performance_analysis.markdown import markdown_table
from metaculus_bot.performance_analysis.platform_scores import spot_peer_score
from metaculus_bot.performance_analysis.posterior_summary import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TUNE
from metaculus_bot.performance_analysis.posterior_summary import interval_summary as _interval
from metaculus_bot.performance_analysis.posterior_summary import sampling_diagnostics as _diagnostics
from metaculus_bot.time_utils import parse_iso_utc

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoolingData:
    types: tuple[str, ...]
    eras: tuple[str, ...]
    days: tuple[str, ...]
    scores: np.ndarray
    type_index: np.ndarray
    era_index: np.ndarray
    day_index: np.ndarray
    standardized_horizon: np.ndarray
    horizon_observed: np.ndarray
    dropped_missing_score: int
    missing_horizon: int
    excluded: int
    log_horizon_mean: float
    log_horizon_sd: float


def prepare_data(
    records: list[dict], *, era_field: str = ERA_FIELD, eras: list[str] | None = None, strict: bool = False
) -> PoolingData:
    selected = [record for record in records if eras is None or record.get(era_field) in eras]
    excluded = sum(in_exclusion_cohort(record) for record in selected) if strict else 0
    if strict:
        selected = [record for record in selected if not in_exclusion_cohort(record)]
    scored = [(record, spot_peer_score(record)) for record in selected]
    dropped = sum(score is None for _, score in scored)
    scored = [(record, score) for record, score in scored if score is not None]
    if not scored:
        raise ValueError("no scored records in selection")
    if eras is not None:
        absent = set(eras) - {record.get(era_field) for record, _ in scored}
        if absent:
            logger.warning("Eras without scored records: %s", sorted(absent))
    if any(
        not isinstance(record.get("type"), str) or not isinstance(record.get(era_field), str) for record, _ in scored
    ):
        raise ValueError("scored records require a question type and era")
    types = tuple(sorted({record["type"] for record, _ in scored}))
    era_names = tuple(sorted({record[era_field] for record, _ in scored}))
    days, day_values, standardized, observed, mean, sd = _horizons(scored)
    missing = int((~observed).sum())
    logger.info("Dropped %d records without spot peer; excluded %d records", dropped, excluded)
    return PoolingData(
        types,
        era_names,
        days,
        np.asarray([score for _, score in scored], dtype=float),
        np.asarray([types.index(record["type"]) for record, _ in scored]),
        np.asarray([era_names.index(record[era_field]) for record, _ in scored]),
        np.asarray([days.index(day) for day in day_values]),
        standardized,
        observed,
        dropped,
        missing,
        excluded,
        mean,
        sd,
    )


def _horizons(scored: list[tuple[dict, float]]) -> tuple:
    day_values = []
    log_horizons = []
    for record, _ in scored:
        resolved = parse_iso_utc((record.get("metadata") or {}).get("actual_resolve_time"))
        if resolved is None:
            raise ValueError(f"question {record['question_id']} lacks actual resolution time for day effect")
        day_values.append(resolved.date().isoformat())
        submitted = parse_iso_utc(record.get("bot_comment_created_at"))
        if submitted is None:
            log_horizons.append(np.nan)
            continue
        horizon = (resolved - submitted).total_seconds() / SECONDS_PER_DAY
        if horizon <= 0:
            raise ValueError(f"question {record['question_id']} has nonpositive horizon")
        log_horizons.append(np.log(horizon))
    days = tuple(sorted(set(day_values)))
    horizons = np.asarray(log_horizons, dtype=float)
    observed = np.isfinite(horizons)
    mean = float(horizons[observed].mean()) if observed.any() else 0.0
    sd = float(horizons[observed].std()) if observed.any() else 0.0
    standardized = np.zeros(len(horizons))
    if sd > 0:
        standardized[observed] = (horizons[observed] - mean) / sd
    missing = int((~observed).sum())
    if missing:
        logger.warning("Omitting horizon term for %d records lacking submission time", missing)
    if sd == 0:
        logger.warning("Horizon term has no variation and is omitted")
    return days, day_values, standardized, observed, mean, sd


def fit_model(data: PoolingData, *, draws: int, tune: int, chains: int, seed: int):
    with pm.Model():
        alpha = pm.Normal("alpha", 10, 20)
        effects: dict[str, Any] = {}
        # Type, era and interaction offsets sum to zero: with four eras, free offsets traded off against alpha and
        # the sampler diverged where tau_era was large and alpha far from the data (2026-12-02). The reported cell
        # means (alpha + type + era + interaction) are the same quantities either way.
        for name, shape, zero_sum_axes in (
            ("type", (len(data.types),), 1),
            ("era", (len(data.eras),), 1),
            ("interaction", (len(data.types), len(data.eras)), 2),
        ):
            tau = pm.HalfNormal(f"tau_{name}", 20)
            standardized = pm.ZeroSumNormal(f"z_{name}", sigma=1, shape=shape, n_zerosum_axes=zero_sum_axes)
            effects[name] = pm.Deterministic(name, tau * standardized)
        tau_day = pm.HalfNormal("tau_day", 20)
        day_offsets: Any = pm.Deterministic("day", tau_day * pm.Normal("z_day", 0, 1, shape=len(data.days)))
        sigma: Any = pm.HalfNormal("sigma_type", 40, shape=len(data.types))
        nu = pm.Gamma("nu", 2, 0.1)
        mu = (
            alpha
            + effects["type"][data.type_index]
            + effects["era"][data.era_index]
            + effects["interaction"][data.type_index, data.era_index]
            + day_offsets[data.day_index]
        )
        if data.log_horizon_sd > 0:
            beta = pm.Normal("beta", 0, 20)
            mu = mu + beta * data.standardized_horizon
        pm.StudentT("score", nu=nu, mu=mu, sigma=sigma[data.type_index], observed=data.scores)
        inference = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=chains,
            random_seed=seed,
            target_accept=0.99,
            return_inferencedata=True,
        )
        pm.sample_posterior_predictive(inference, var_names=["score"], random_seed=seed, extend_inferencedata=True)
    return inference


def make_report(data: PoolingData, inference, *, allow_diagnostics_warnings: bool = False) -> dict:
    diagnostics = _diagnostics(inference, allow_diagnostics_warnings=allow_diagnostics_warnings)
    posterior = inference.posterior
    alpha = posterior["alpha"].values[..., None, None]
    cells = (
        alpha
        + posterior["type"].values[..., :, None]
        + posterior["era"].values[..., None, :]
        + posterior["interaction"].values
    )
    cell_rows, contrasts = _cell_summaries(data, cells)
    predictive = inference.posterior_predictive["score"].values
    ppc_means = predictive.mean(axis=-1)
    ppc_sds = predictive.std(axis=-1)
    return {
        "counts": {
            "scored": len(data.scores),
            "missing_score": data.dropped_missing_score,
            "missing_horizon": data.missing_horizon,
            "excluded": data.excluded,
        },
        "horizon": {"log_mean": data.log_horizon_mean, "log_sd": data.log_horizon_sd},
        "cells": cell_rows,
        "contrasts": contrasts,
        "tau_interaction": _interval(posterior["tau_interaction"].values),
        "diagnostics": diagnostics,
        "posterior_predictive": {
            "observed_mean": float(data.scores.mean()),
            "observed_sd": float(data.scores.std()),
            "mean": _interval(ppc_means),
            "sd": _interval(ppc_sds),
        },
    }


def _cell_summaries(data: PoolingData, cells: np.ndarray) -> tuple[list[dict], list[dict]]:
    cell_rows = []
    for type_index, type_name in enumerate(data.types):
        for era_index, era_name in enumerate(data.eras):
            mask = (data.type_index == type_index) & (data.era_index == era_index)
            n = int(mask.sum())
            raw_mean = float(data.scores[mask].mean()) if n else None
            posterior_summary = _interval(cells[..., type_index, era_index])
            cell_rows.append(
                {
                    "type": type_name,
                    "era": era_name,
                    "n": n,
                    "raw_mean": raw_mean,
                    "posterior": posterior_summary,
                    "shrinkage": None if raw_mean is None else raw_mean - posterior_summary["mean"],
                }
            )
    contrasts = []
    for era_index, era_name in enumerate(data.eras):
        for first, second in itertools.combinations(range(len(data.types)), 2):
            # Reverse lexical order so multiple_choice minus binary has the requested direction.
            values = cells[..., second, era_index] - cells[..., first, era_index]
            contrasts.append(
                {
                    "era": era_name,
                    "type": data.types[second],
                    "minus_type": data.types[first],
                    **_interval(values),
                    "probability_below_zero": float((values < 0).mean()),
                }
            )
    return cell_rows, contrasts


def render_report(report: dict) -> str:
    lines = [
        "# Type and era partial pooling",
        "",
        f"Counts: {report['counts']}",
        "",
        "Cell estimates at mean observed log horizon, with the day effect set to zero.",
        "",
    ]
    rows = []
    for cell in report["cells"]:
        posterior = cell["posterior"]
        rows.append(
            [
                cell["type"],
                cell["era"],
                cell["n"],
                cell["raw_mean"],
                posterior["mean"],
                posterior["interval_90"],
                posterior["interval_95"],
                cell["shrinkage"],
            ]
        )
    lines.extend(
        markdown_table(
            ["Type", "Era", "N", "Raw mean", "Posterior mean", "90% interval", "95% interval", "Raw minus posterior"],
            [[str(value) for value in row] for row in rows],
        )
    )
    lines.extend(["", "## Type contrasts", ""])
    rows = [
        [
            c["era"],
            c["type"],
            c["minus_type"],
            c["mean"],
            c["interval_90"],
            c["interval_95"],
            c["probability_below_zero"],
        ]
        for c in report["contrasts"]
    ]
    lines.extend(
        markdown_table(
            ["Era", "Type", "Minus type", "Mean", "90% interval", "95% interval", "P(<0)"],
            [[str(value) for value in row] for row in rows],
        )
    )
    lines.extend(
        [
            "",
            f"Interaction scale: {report['tau_interaction']}",
            "",
            f"Diagnostics: {report['diagnostics']}",
            "",
            f"Posterior predictive: {report['posterior_predictive']}",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--era-field", default=ERA_FIELD)
    parser.add_argument("--eras", nargs="+")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--tune", type=int, default=DEFAULT_TUNE)
    parser.add_argument("--chains", type=int, default=DEFAULT_CHAINS)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    data = prepare_data(load_dataset(args.dataset), era_field=args.era_field, eras=args.eras, strict=args.strict)
    inference = fit_model(data, draws=args.draws, tune=args.tune, chains=args.chains, seed=args.seed)
    report = make_report(data, inference)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "type_pooling.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / "type_pooling.md").write_text(render_report(report))


if __name__ == "__main__":
    main()
