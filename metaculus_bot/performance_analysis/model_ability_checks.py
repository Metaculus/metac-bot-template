"""Checks for the model-ability fit: simulation recovery, a non-model generator, and predictive checks.

The recovery runs fit simulated scores on the real model-by-question incidence, so they test the design the
real fit rests on, chains of shared questions included. `docs/performance_analysis.md` "Model ability on one
scale" says how to read each.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
from scipy.special import expit

from metaculus_bot.performance_analysis.model_ability import (
    ABILITY_PRIOR_SD,
    LOG_KAPPA_PRIOR_SD,
    TYPE_SCALE_PRIOR_SD,
    AbilityData,
    binary_score_on_outcome,
    fit_ability,
    fit_diagnostics,
    posterior_draws,
    relabel_with_scores,
)

PREDICTIVE_DRAWS = 400
LOWER_TAIL_QUANTILE = 0.05
LATENT_LOGIT_SD = 1.5
TRUTH_MONTE_CARLO_DRAWS = 400_000
BOOTSTRAP_DRAWS = 4000


def simulate_model_scores(
    data: AbilityData, *, theta: np.ndarray, sigma_type: np.ndarray, kappa: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Scores drawn from the fitted model's own generator on the data's incidence; offsets are arbitrary."""
    offsets = rng.normal(30.0, 60.0, size=len(data.question_keys))
    scale = sigma_type[data.row_type_index] * kappa[data.model_index]
    return offsets[data.question_index] + theta[data.model_index] + rng.normal(0.0, 1.0, len(data.scores)) * scale


@dataclass(frozen=True)
class CalibrationTruth:
    """A non-model generator: binary forecasts around a latent probability, scored by the real rule."""

    sharpness: np.ndarray
    noise_sd: np.ndarray
    expected_score: np.ndarray

    @property
    def ability(self) -> np.ndarray:
        """Expected score against the models' mean, the quantity the fit's zero-sum ability estimates."""
        return self.expected_score - self.expected_score.mean()


def calibration_truth(sharpness: np.ndarray, noise_sd: np.ndarray, rng: np.random.Generator) -> CalibrationTruth:
    """Each model's expected binary score over the question population, by Monte Carlo."""
    latent = rng.normal(0.0, LATENT_LOGIT_SD, TRUTH_MONTE_CARLO_DRAWS)
    truth = expit(latent)
    expected = []
    for model_sharpness, model_noise in zip(sharpness, noise_sd, strict=True):
        forecast = expit(model_sharpness * latent + model_noise * rng.normal(size=latent.size))
        score_yes = binary_score_on_outcome(forecast)
        score_no = binary_score_on_outcome(1.0 - forecast)
        expected.append(float(np.mean(truth * score_yes + (1.0 - truth) * score_no)))
    return CalibrationTruth(np.asarray(sharpness), np.asarray(noise_sd), np.asarray(expected))


def simulate_calibration_scores(data: AbilityData, truth: CalibrationTruth, rng: np.random.Generator) -> np.ndarray:
    """One binary question per real question: a latent probability, an outcome, and each member's scored forecast."""
    latent = rng.normal(0.0, LATENT_LOGIT_SD, len(data.question_keys))
    happened = rng.random(len(data.question_keys)) < expit(latent)
    row_latent = latent[data.question_index]
    forecast = expit(
        truth.sharpness[data.model_index] * row_latent
        + truth.noise_sd[data.model_index] * rng.normal(size=len(data.scores))
    )
    on_outcome = np.where(happened[data.question_index], forecast, 1.0 - forecast)
    return binary_score_on_outcome(on_outcome)


def recovery_table(models: tuple[str, ...], true_ability: np.ndarray, inference: az.InferenceData) -> pd.DataFrame:
    """Per model: true ability, posterior mean and 90% interval, and whether the interval covers the truth."""
    theta = posterior_draws(inference, "theta")
    low, high = np.quantile(theta, [0.05, 0.95], axis=0)
    return pd.DataFrame(
        {
            "model": models,
            "true_ability": true_ability,
            "estimate": theta.mean(axis=0),
            "low_90": low,
            "high_90": high,
            "covered": (low <= true_ability) & (true_ability <= high),
        }
    )


def within_question_deviations(data: AbilityData, scores: np.ndarray) -> np.ndarray:
    """Each score minus its question's mean score: the part of the data the offsets do not absorb."""
    totals = np.bincount(data.question_index, weights=scores, minlength=len(data.question_keys))
    counts = np.bincount(data.question_index, minlength=len(data.question_keys))
    return scores - (totals / counts)[data.question_index]


def _statistics(data: AbilityData, scores: np.ndarray) -> dict[str, float]:
    deviations = within_question_deviations(data, scores)
    stats: dict[str, float] = {}
    for index, model in enumerate(data.models):
        own = deviations[data.model_index == index]
        stats[f"{model} | mean deviation"] = float(own.mean())
        stats[f"{model} | sd of deviation"] = float(own.std())
        stats[f"{model} | 5th percentile of deviation"] = float(np.quantile(own, LOWER_TAIL_QUANTILE))
    for index, question_type in enumerate(data.types):
        own = deviations[data.row_type_index == index]
        stats[f"{question_type} | sd of deviation"] = float(own.std())
        stats[f"{question_type} | 5th percentile of deviation"] = float(np.quantile(own, LOWER_TAIL_QUANTILE))
    absolute = np.abs(deviations)
    stats["all | median absolute deviation"] = float(np.median(absolute))
    stats["all | 99th percentile absolute deviation"] = float(np.quantile(absolute, 0.99))
    return stats


def _predictive_table(observed: dict[str, float], replicated: list[dict[str, float]]) -> pd.DataFrame:
    records = []
    for name, value in observed.items():
        draws = np.asarray([replicate[name] for replicate in replicated])
        records.append(
            {
                "group": name.split(" | ")[0],
                "statistic": name.split(" | ")[1],
                "observed": value,
                "replicated_low_90": float(np.quantile(draws, 0.05)),
                "replicated_median": float(np.median(draws)),
                "replicated_high_90": float(np.quantile(draws, 0.95)),
                "predictive_p": float((draws < value).mean() + 0.5 * (draws == value).mean()),
            }
        )
    return pd.DataFrame.from_records(records)


def posterior_predictive_table(
    data: AbilityData, inference: az.InferenceData, rng: np.random.Generator, *, draws: int = PREDICTIVE_DRAWS
) -> pd.DataFrame:
    """Observed within-question statistics against their posterior predictive distribution (mid p-values)."""
    theta = posterior_draws(inference, "theta")
    sigma_type = posterior_draws(inference, "sigma_type")
    kappa = posterior_draws(inference, "kappa")
    chosen = rng.choice(theta.shape[0], size=draws, replace=False)
    replicated = [
        _statistics(
            data,
            simulate_model_scores(data, theta=theta[i], sigma_type=sigma_type[i], kappa=kappa[i], rng=rng),
        )
        for i in chosen
    ]
    return _predictive_table(_statistics(data, data.scores), replicated)


def prior_predictive_table(
    data: AbilityData, rng: np.random.Generator, *, draws: int = PREDICTIVE_DRAWS
) -> pd.DataFrame:
    """Observed within-question statistics against the priors' predictive distribution."""
    n_models = len(data.models)
    replicated = []
    for _ in range(draws):
        theta = _zero_sum(rng.normal(0.0, ABILITY_PRIOR_SD, n_models))
        log_kappa = _zero_sum(rng.normal(0.0, LOG_KAPPA_PRIOR_SD, n_models))
        sigma_type = np.abs(rng.normal(0.0, TYPE_SCALE_PRIOR_SD, len(data.types)))
        scores = simulate_model_scores(data, theta=theta, sigma_type=sigma_type, kappa=np.exp(log_kappa), rng=rng)
        replicated.append(_statistics(data, scores))
    return _predictive_table(_statistics(data, data.scores), replicated)


def _zero_sum(values: np.ndarray) -> np.ndarray:
    """Centered iid normals: the same distribution as a ZeroSumNormal of the same sigma."""
    return values - values.mean()


def model_recovery_replications(
    data: AbilityData, inference: az.InferenceData, *, replications: int, seed: int, **fit_settings: Any
) -> pd.DataFrame:
    """Refit scores simulated from the fitted posterior means on the real incidence; one recovery table per replicate."""
    theta = posterior_draws(inference, "theta").mean(axis=0)
    sigma_type = posterior_draws(inference, "sigma_type").mean(axis=0)
    kappa = posterior_draws(inference, "kappa").mean(axis=0)
    rng = np.random.default_rng(seed)
    tables = []
    for replicate in range(replications):
        scores = simulate_model_scores(data, theta=theta, sigma_type=sigma_type, kappa=kappa, rng=rng)
        tables.append(_refit(data, scores, theta, replicate=replicate, seed=seed, fit_settings=fit_settings))
    return pd.concat(tables, ignore_index=True)


def calibration_recovery_replications(
    data: AbilityData, truth: CalibrationTruth, *, replications: int, seed: int, **fit_settings: Any
) -> pd.DataFrame:
    """Refit binary forecasts scored by the real rule on the real incidence; one recovery table per replicate."""
    rng = np.random.default_rng(seed)
    tables = []
    for replicate in range(replications):
        scores = simulate_calibration_scores(data, truth, rng)
        tables.append(_refit(data, scores, truth.ability, replicate=replicate, seed=seed, fit_settings=fit_settings))
    return pd.concat(tables, ignore_index=True)


def _refit(
    data: AbilityData, scores: np.ndarray, true_ability: np.ndarray, *, replicate: int, seed: int, fit_settings: dict
) -> pd.DataFrame:
    inference = fit_ability(relabel_with_scores(data, scores), seed=seed + replicate, **fit_settings)
    diagnostics = fit_diagnostics(inference, allow_diagnostics_warnings=True)
    table = recovery_table(data.models, true_ability, inference)
    return table.assign(replicate=replicate, sampler_passed=diagnostics["passed"], max_r_hat=diagnostics["max_r_hat"])


def paired_mean_differences(
    data: AbilityData, pairs: Sequence[tuple[str, str]], rng: np.random.Generator
) -> pd.DataFrame:
    """Raw mean score difference on the questions each pair shared, with a question-level bootstrap 90% interval."""
    wide = data.rows.pivot(index="forecast_key", columns="model", values="score")
    records = []
    for model_a, model_b in pairs:
        differences = (wide[model_a] - wide[model_b]).dropna().to_numpy()
        if len(differences) == 0:
            raise ValueError(f"{model_a} and {model_b} share no question")
        resampled = differences[rng.integers(0, len(differences), (BOOTSTRAP_DRAWS, len(differences)))].mean(axis=1)
        low, high = np.quantile(resampled, [0.05, 0.95])
        records.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "shared_questions": len(differences),
                "raw_difference": float(differences.mean()),
                "raw_low_90": float(low),
                "raw_high_90": float(high),
            }
        )
    return pd.DataFrame.from_records(records)


def worst_rows(data: AbilityData, model: str, count: int) -> pd.DataFrame:
    """A model's rows furthest below its co-members, with the question and the probability it gave the outcome."""
    rows = data.rows.assign(deviation=within_question_deviations(data, data.scores))
    own = rows[rows["model"] == model]
    if own.empty:
        raise ValueError(f"no fitted rows for {model=}")
    columns = ["question_id", "title", "question_type", "submitted_at", "prob_on_outcome", "score", "deviation"]
    return own.nsmallest(count, "deviation")[columns].reset_index(drop=True)
