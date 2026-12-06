"""Every ensemble member on one ability scale: an IRT-style fit of member scores across eras.

Each resolved question scores every member that forecast it with the same rule, so a per-question offset
absorbs how hard the question was and how lucky its outcome, and a model's ability is what is left: its
expected advantage on the same question in spot-peer point units. Models that never met are linked through chains of
shared questions. Design, evidence for the choices and reading rules: `docs/performance_analysis.md`
"Model ability on one scale"; the reference design is Epoch's ECI (github.com/epoch-research/eci-public).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro import handlers
from numpyro.infer import MCMC, NUTS
from numpyro.infer.reparam import ExplicitReparam
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import halfnorm

from metaculus_bot.constants import MODEL_RELEASES, SMALL_TIER, ModelRelease
from metaculus_bot.performance_analysis import eras
from metaculus_bot.performance_analysis.cohorts import DEGRADED_RUN_QIDS, KNOWN_BUG_QIDS
from metaculus_bot.performance_analysis.posterior_summary import (
    DEFAULT_CHAINS,
    DEFAULT_DRAWS,
    DEFAULT_TUNE,
    interval_summary,
    sampling_diagnostics,
)
from metaculus_bot.scoring_common import baseline_to_peer_factor

logger = logging.getLogger(__name__)

# Offsets reach -500 points, and the integrated-out offset's quadratic form cancels badly in float32.
jax.config.update("jax_enable_x64", val=True)
# One CPU device per chain so chains run in parallel; it takes effect only before JAX's first computation.
numpyro.set_host_device_count(DEFAULT_CHAINS)

PLATFORM = "metaculus"
MEMBER_ROLE = "member"
BINARY = "binary"
# OpenRouter's older Claude slugs put the version first (claude-4.6-opus, later claude-opus-4.6): one model, two spellings.
VERSION_FIRST_CLAUDE_SLUG = re.compile(r"^claude-(?P<version>\d[\d.]*)-(?P<family>[a-z]+)$")
# Comment values are post-clamp, and the binary clamp was 0.01/0.99 before the widening flip; one floor for every era.
COMMON_BINARY_CLAMP: tuple[float, float] = (0.02, 0.98)
MIN_ROWS_PER_MODEL = 20
MIN_MEMBERS_PER_QUESTION = 2
EXCLUDED_QIDS: frozenset[str] = KNOWN_BUG_QIDS | DEGRADED_RUN_QIDS

ABILITY_PRIOR_SD = 20.0
TYPE_SCALE_PRIOR_SD = 100.0
LOG_KAPPA_PRIOR_SD = 0.5
# Spreads of the hierarchical deviations (vendor, model, model by type, model by period), in points.
SPREAD_PRIOR_SD = 5.0
TREND_COEF_PRIOR_SD = 10.0
TIER_PRIOR_SD = 10.0
ENDPOINT_PRIOR_SD = 10.0
# Harrell's knot quantiles for a four-knot restricted cubic spline (Regression Modeling Strategies, section 2.4.6).
TREND_KNOT_QUANTILES = (0.05, 0.35, 0.65, 0.95)
DAYS_PER_YEAR = 365.25
TREND_ORIGIN = date(2025, 1, 1)
TARGET_ACCEPT = 0.95
INTERVAL_LEVELS = (80, 90, 95)
LOG_LIKELIHOOD_CHUNK = 2000

# Family tokens, not model ids (tests/test_model_name_locations.py pins where ids may live).
VENDOR_PATTERNS: dict[str, re.Pattern[str]] = {
    "Anthropic": re.compile(r"^claude"),
    "OpenAI": re.compile(r"^(?:gpt|o\d)"),
    "Google": re.compile(r"^gemini"),
    "xAI": re.compile(r"^grok"),
    "Open-weight": re.compile(r"^(?:kimi|qwen)"),
}
# OpenRouter's free route of a model: the same weights on another endpoint, fitted as one model plus an endpoint term.
FREE_ROUTE_SUFFIX = ":free"
FREE_ROUTE = "free"
STANDARD_ROUTE = "standard"
PERIOD_COLUMN = "config_era"
PERIOD_NAMES: dict[str, str] = {
    eras.PRE_FLIP: "Sep 2025 to 18 May 2026",
    eras.POST_FLIP: "18 May to 21 Jul 2026",
    eras.TRIPLE_ERA: "21 Jul 2026 on",
}
# Metaculus questions since May 2026 (backlog task-52, commit f12248d7); the headline weights, by operator decision.
PRODUCTION_TYPE_MIX: dict[str, float] = {"binary": 0.497, "numeric": 0.214, "multiple_choice": 0.169, "discrete": 0.12}

MEMBER_COLUMNS = [
    "forecast_key",
    "platform",
    "question_type",
    "model",
    "role",
    "rankable",
    "own_score",
    "prob_on_outcome",
]
FORECAST_COLUMNS = [
    "forecast_key",
    "question_id",
    "title",
    "submitted_at",
    "actual_resolve_time",
    "config_era",
    "options",
]


class Spec(StrEnum):
    """`pooled`: one ability per model, type only in the noise scale. `hierarchical`: the vendor, trend and tier fit."""

    POOLED = "pooled"
    HIERARCHICAL = "hierarchical"


@dataclass(frozen=True)
class AbilityData:
    """Fitted rows, indexed: one score per (question, model), plus what was left out and why."""

    scores: np.ndarray
    question_index: np.ndarray
    model_index: np.ndarray
    question_keys: tuple[str, ...]
    question_type_index: np.ndarray
    models: tuple[str, ...]
    types: tuple[str, ...]
    rows: pd.DataFrame
    excluded: dict[str, int] = field(default_factory=dict)
    sparse_models: dict[str, int] = field(default_factory=dict)

    @property
    def row_type_index(self) -> np.ndarray:
        return self.question_type_index[self.question_index]


def load_member_rows(index_dir: Path) -> pd.DataFrame:
    """Rankable Metaculus members joined to each forecast's question id, time and era."""
    members = pd.read_parquet(index_dir / "members.parquet", columns=MEMBER_COLUMNS)
    forecasts = pd.read_parquet(index_dir / "forecasts.parquet", columns=FORECAST_COLUMNS)
    if not forecasts["forecast_key"].is_unique:
        raise ValueError("forecasts.parquet has duplicate forecast_key values")
    rows = members[
        (members["platform"] == PLATFORM) & (members["role"] == MEMBER_ROLE) & members["rankable"].astype(bool)
    ]
    joined = rows.merge(forecasts, on="forecast_key", how="left", validate="many_to_one")
    if joined["question_id"].isna().any():
        raise ValueError("member rows without a matching forecast")
    return joined.drop(columns=["role", "rankable"]).reset_index(drop=True)


def binary_score_on_outcome(prob_on_outcome: np.ndarray) -> np.ndarray:
    """`scoring_common.binary_log_score` vectorized, on the probability given to what happened, under the common clamp."""
    clipped = np.clip(np.asarray(prob_on_outcome, dtype=float), *COMMON_BINARY_CLAMP)
    return 100.0 * (np.log2(clipped) + 1.0)


def prepare_ability_data(
    rows: pd.DataFrame,
    *,
    merge_slug_spellings: bool = True,
    merge_free_routes: bool = True,
    min_rows_per_model: int = MIN_ROWS_PER_MODEL,
    excluded_qids: frozenset[str] = EXCLUDED_QIDS,
) -> AbilityData:
    """Rescore binary rows under one clamp, convert to spot-peer point units, and index score contrasts.

    `merge_free_routes` fits a model's OpenRouter free route as that model, with the route kept in `rows["route"]`.
    """
    platforms = set(rows["platform"].unique())
    if platforms != {PLATFORM}:
        raise ValueError(f"model ability is fitted on Metaculus rows only; got platforms {sorted(platforms)}")
    frame = rows.copy()
    if merge_slug_spellings:
        frame["model"] = frame["model"].map(canonical_model_name)
    free = frame["model"].str.endswith(FREE_ROUTE_SUFFIX)
    frame["route"] = np.where(free, FREE_ROUTE, STANDARD_ROUTE)
    if merge_free_routes:
        frame["model"] = frame["model"].str.removesuffix(FREE_ROUTE_SUFFIX)
    if frame.duplicated(["forecast_key", "model"]).any():
        raise ValueError("a model appears twice on one question after merging slug spellings or routes")
    binary = (frame["question_type"] == BINARY).to_numpy()
    if frame.loc[binary, "prob_on_outcome"].isna().any():
        raise ValueError("binary member rows without prob_on_outcome")
    frame["score"] = frame["own_score"].astype(float)
    frame.loc[binary, "score"] = binary_score_on_outcome(frame.loc[binary, "prob_on_outcome"].to_numpy())
    frame["score"] *= [
        baseline_to_peer_factor(question_type, n_options=len(options) if question_type == "multiple_choice" else None)
        for question_type, options in zip(frame["question_type"], frame["options"], strict=True)
    ]
    excluded: dict[str, int] = {}
    cohort = frame["question_id"].astype(str).isin(excluded_qids)
    excluded["exclusion_cohort_rows"] = int(cohort.sum())
    missing = frame["score"].isna()
    excluded["missing_score_rows"] = int((missing & ~cohort).sum())
    frame = frame[~cohort & ~missing]
    frame, sparse_models, dropped_rows = _drop_thin(frame, min_rows_per_model)
    excluded.update(dropped_rows)
    data = _index(frame, excluded, sparse_models)
    components = linking_components(data)
    if len(components) > 1:
        raise ValueError(f"the model graph is disconnected, so no common scale exists: {components}")
    return data


def canonical_model_name(model: str) -> str:
    """`claude-<version>-<family>` as `claude-<family>-<version>`; every other name unchanged."""
    match = VERSION_FIRST_CLAUDE_SLUG.match(model)
    return f"claude-{match['family']}-{match['version']}" if match else model


def _drop_thin(frame: pd.DataFrame, min_rows_per_model: int) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """Drop sparse models and single-member questions until neither remains (each drop can create the other)."""
    sparse: dict[str, int] = {}
    dropped = {"sparse_model_rows": 0, "single_member_question_rows": 0}
    while True:
        per_model = frame.groupby("model")["score"].transform("size")
        thin_model = per_model < min_rows_per_model
        for model, count in frame.loc[thin_model, "model"].value_counts().items():
            sparse[str(model)] = sparse.get(str(model), 0) + int(count)
        dropped["sparse_model_rows"] += int(thin_model.sum())
        frame = frame[~thin_model]
        per_question = frame.groupby("forecast_key")["score"].transform("size")
        lonely = per_question < MIN_MEMBERS_PER_QUESTION
        dropped["single_member_question_rows"] += int(lonely.sum())
        frame = frame[~lonely]
        if not thin_model.any() and not lonely.any():
            return frame.reset_index(drop=True), sparse, dropped


def _index(frame: pd.DataFrame, excluded: dict[str, int], sparse_models: dict[str, int]) -> AbilityData:
    question_keys, question_index = np.unique(frame["forecast_key"].to_numpy(dtype=str), return_inverse=True)
    models, model_index = np.unique(frame["model"].to_numpy(dtype=str), return_inverse=True)
    per_question_type = frame.groupby("forecast_key")["question_type"].agg(["first", "nunique"]).loc[question_keys]
    if (per_question_type["nunique"] > 1).any():
        raise ValueError("a question carries rows of more than one question type")
    types, question_type_index = np.unique(per_question_type["first"].to_numpy(dtype=str), return_inverse=True)
    return AbilityData(
        scores=frame["score"].to_numpy(dtype=float),
        question_index=question_index,
        model_index=model_index,
        question_keys=tuple(question_keys),
        question_type_index=question_type_index,
        models=tuple(models),
        types=tuple(types),
        rows=frame,
        excluded=excluded,
        sparse_models=sparse_models,
    )


def relabel_with_scores(data: AbilityData, scores: np.ndarray) -> AbilityData:
    """The same incidence with other scores, which is how the simulation checks refit on the real design."""
    if scores.shape != data.scores.shape:
        raise ValueError(f"scores shape {scores.shape} does not match the incidence {data.scores.shape}")
    rows = data.rows.assign(score=scores)
    return AbilityData(
        scores=np.asarray(scores, dtype=float),
        question_index=data.question_index,
        model_index=data.model_index,
        question_keys=data.question_keys,
        question_type_index=data.question_type_index,
        models=data.models,
        types=data.types,
        rows=rows,
        excluded=data.excluded,
        sparse_models=data.sparse_models,
    )


def subset_questions(data: AbilityData, keep: np.ndarray) -> tuple[AbilityData, np.ndarray]:
    """The data restricted to the questions where `keep` (one flag per question) is true, and the kept-row mask.

    Models and types keep their indices, so a model with no kept rows stays in the fit and is placed by its priors.
    """
    if keep.shape != (len(data.question_keys),):
        raise ValueError(f"keep has shape {keep.shape}, expected one flag per question")
    rows_kept = keep[data.question_index]
    new_index = np.cumsum(keep) - 1
    subset = AbilityData(
        scores=data.scores[rows_kept],
        question_index=new_index[data.question_index[rows_kept]],
        model_index=data.model_index[rows_kept],
        question_keys=tuple(np.asarray(data.question_keys)[keep]),
        question_type_index=data.question_type_index[keep],
        models=data.models,
        types=data.types,
        rows=data.rows[rows_kept].reset_index(drop=True),
        excluded=data.excluded,
        sparse_models=data.sparse_models,
    )
    return subset, rows_kept


def split_model_by_era(rows: pd.DataFrame, model: str) -> pd.DataFrame:
    """Relabel one model's rows as one entrant per config era (`model@era`), to test that one ability fits it."""
    if not (rows["model"] == model).any():
        raise ValueError(f"no rows for {model=}")
    split = rows.copy()
    chosen = split["model"] == model
    split.loc[chosen, "model"] = model + "@" + split.loc[chosen, "config_era"].astype(str)
    return split


def shared_question_counts(data: AbilityData) -> np.ndarray:
    """Models x models matrix of questions both forecast (diagonal: questions each forecast)."""
    incidence = coo_matrix(
        (np.ones(len(data.scores)), (data.model_index, data.question_index)),
        shape=(len(data.models), len(data.question_keys)),
    ).tocsr()
    return np.asarray((incidence @ incidence.T).todense(), dtype=int)


def linking_components(data: AbilityData) -> list[list[str]]:
    shared = shared_question_counts(data)
    count, labels = connected_components(shared > 0, directed=False)
    return [[data.models[i] for i in np.flatnonzero(labels == component)] for component in range(count)]


def linking_table(data: AbilityData) -> pd.DataFrame:
    """Every model pair: questions shared directly, hops on the shortest chain, and the chain's weakest link.

    The weakest link is the widest path's narrowest edge (the most shared questions any chain can guarantee).
    """
    shared = shared_question_counts(data)
    adjacency = shared.astype(float)
    np.fill_diagonal(adjacency, 0.0)
    hops = shortest_path(adjacency > 0, unweighted=True, directed=False)
    widest = adjacency.copy()
    for via in range(len(data.models)):
        widest = np.maximum(widest, np.minimum(widest[:, [via]], widest[[via], :]))
    records = [
        {
            "model_a": data.models[a],
            "model_b": data.models[b],
            "shared_questions": int(shared[a, b]),
            "hops": int(hops[a, b]),
            "weakest_link_questions": int(widest[a, b]),
        }
        for a in range(len(data.models))
        for b in range(a + 1, len(data.models))
    ]
    return pd.DataFrame.from_records(records)


@dataclass(frozen=True)
class HierarchyDesign:
    """What the hierarchical fit knows about each model and row beyond the scores.

    The release-date trend basis has each column centered and scaled over the fitted models;
    `endpoint_code` is +1/2 on a free-route row and -1/2 on a standard-route row of a model seen on both, else 0.
    """

    vendors: tuple[str, ...]
    vendor_index: np.ndarray
    small_tier: np.ndarray
    release_years: np.ndarray
    knots: np.ndarray
    basis_center: np.ndarray
    basis_scale: np.ndarray
    trend_basis: np.ndarray
    periods: tuple[str, ...]
    cells: tuple[tuple[str, str], ...]
    cell_index: np.ndarray
    endpoint_code: np.ndarray
    endpoint_models: tuple[str, ...]
    trend: str = "spline"


def years_since_origin(day: date) -> float:
    return (day - TREND_ORIGIN).days / DAYS_PER_YEAR


def natural_spline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline basis without the intercept: x, then one column per interior knot (ESL eq. 5.4-5.5)."""
    x = np.asarray(x, dtype=float)

    def truncated_cube_difference(k: int) -> np.ndarray:
        last = knots[-1]
        return (np.maximum(x - knots[k], 0.0) ** 3 - np.maximum(x - last, 0.0) ** 3) / (last - knots[k])

    penultimate = truncated_cube_difference(len(knots) - 2)
    columns = [x] + [truncated_cube_difference(k) - penultimate for k in range(len(knots) - 2)]
    return np.column_stack(columns)


def hierarchy_design(
    data: AbilityData,
    releases: Mapping[str, ModelRelease] = MODEL_RELEASES,
    *,
    trend: str = "spline",
    knot_quantiles: tuple[float, ...] = TREND_KNOT_QUANTILES,
) -> HierarchyDesign:
    """Vendor, tier, release-date trend, model-by-period cells and endpoint coding for a prepared dataset."""
    missing = [model for model in data.models if model not in releases]
    if missing:
        raise ValueError(f"no release date or tier for {missing}; add them to constants.MODEL_RELEASES")
    vendor_names = [vendor_of(model) for model in data.models]
    vendors = tuple(vendor for vendor in VENDOR_PATTERNS if vendor in vendor_names)
    release_years = np.array([years_since_origin(releases[model].released) for model in data.models])
    if trend not in {"spline", "linear", "quadratic"}:
        raise ValueError(f"unknown release-date trend: {trend}")
    quantiles = np.asarray(knot_quantiles)
    if trend == "spline" and (
        len(quantiles) < 3
        or not np.isfinite(quantiles).all()
        or ((quantiles < 0) | (quantiles > 1)).any()
        or (np.diff(quantiles) <= 0).any()
    ):
        raise ValueError("spline knot quantiles must be increasing, in [0, 1], with at least three knots")
    knots = np.quantile(release_years, quantiles) if trend == "spline" else np.array([])
    if trend == "spline" and len(np.unique(knots)) != len(knots):
        raise ValueError(f"trend knots collapse on these release dates: {knots}")
    raw_basis = _trend_basis(release_years, knots, trend)
    center, scale = raw_basis.mean(axis=0), raw_basis.std(axis=0)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("release-date trend basis has a constant or non-finite column")
    row_cells = list(zip(data.rows["model"].astype(str), data.rows[PERIOD_COLUMN].astype(str), strict=True))
    cells = tuple(sorted(set(row_cells)))
    endpoint_models, endpoint_code = _endpoint_coding(data.rows)
    return HierarchyDesign(
        vendors=vendors,
        vendor_index=np.array([vendors.index(vendor) for vendor in vendor_names]),
        small_tier=np.array([float(releases[model].tier == SMALL_TIER) for model in data.models]),
        release_years=release_years,
        knots=knots,
        basis_center=center,
        basis_scale=scale,
        trend_basis=(raw_basis - center) / scale,
        periods=tuple(sorted(data.rows[PERIOD_COLUMN].astype(str).unique())),
        cells=cells,
        cell_index=np.array([cells.index(cell) for cell in row_cells]),
        endpoint_code=endpoint_code,
        endpoint_models=endpoint_models,
        trend=trend,
    )


def _endpoint_coding(rows: pd.DataFrame) -> tuple[tuple[str, ...], np.ndarray]:
    """Models seen on both routes, and each row's code: +1/2 free route, -1/2 standard route, 0 for other models."""
    routes = rows.groupby("model")["route"].nunique()
    endpoint_models = tuple(sorted(routes.index[routes > 1]))
    on_both = rows["model"].isin(endpoint_models).to_numpy()
    return endpoint_models, np.where(on_both, np.where(rows["route"] == FREE_ROUTE, 0.5, -0.5), 0.0)


def trend_basis_at(design: HierarchyDesign, release_years: np.ndarray) -> np.ndarray:
    """The fitted trend's basis at other release dates (for drawing the curve)."""
    return (_trend_basis(release_years, design.knots, design.trend) - design.basis_center) / design.basis_scale


def _trend_basis(x: np.ndarray, knots: np.ndarray, trend: str) -> np.ndarray:
    if trend == "spline":
        return natural_spline_basis(x, knots)
    degree = 1 if trend == "linear" else 2
    return np.column_stack([x**power for power in range(1, degree + 1)])


def restrict_design(design: HierarchyDesign, rows_kept: np.ndarray) -> HierarchyDesign:
    """The same design (cells, endpoint models, trend) for a subset of rows, as `subset_questions` returns it."""
    return dataclasses.replace(
        design, cell_index=design.cell_index[rows_kept], endpoint_code=design.endpoint_code[rows_kept]
    )


def _segment_sum(values: Any, segments: Any, count: int) -> Any:
    return jax.ops.segment_sum(values, segments, num_segments=count)


def ability_model(
    *, scores: Any, question_index: Any, model_index: Any, row_type_index: Any, slots: tuple[Any, Any, Any]
) -> None:
    """y[q, m] = b[q] + theta[m] + Normal(0, sigma[type] * kappa[m]), with the flat b[q] integrated out.

    `slots` are zero arrays whose lengths are the question, model and type counts: shapes stay static under jit, so
    one compiled sampler serves every fit of the same size (the simulation checks refit many times).
    """
    question_slots, model_slots, type_slots = slots
    n_questions, n_models, n_types = question_slots.shape[0], model_slots.shape[0], type_slots.shape[0]
    theta = jnp.asarray(numpyro.sample("theta", dist.ZeroSumNormal(ABILITY_PRIOR_SD, event_shape=(n_models,))))
    scale = _sample_noise_scale(n_models, n_types, model_index, row_type_index)
    residuals = scores - theta[model_index]
    numpyro.factor("scores", jnp.sum(_question_log_likelihood(residuals, scale, question_index, n_questions)))


def hierarchical_ability_model(
    *,
    scores: Any,
    question_index: Any,
    model_index: Any,
    row_type_index: Any,
    cell_index: Any,
    endpoint_code: Any,
    vendor_index: Any,
    small_tier: Any,
    trend_basis: Any,
    slots: tuple[Any, Any, Any, Any],
    spread_prior_sd: Any = SPREAD_PRIOR_SD,
    type_spread_prior_sd: Any = SPREAD_PRIOR_SD,
) -> None:
    """theta[m, t] = mu[vendor] + trend(release) + tier + delta[m] + gamma[m, t]; rows add a per-period deviation.

    Gaussian deviations use non-centered coordinates near zero spread and approach centering at large spreads.
    The flat question offset is integrated out as in `ability_model`, so abilities are centered across models within
    each type, per draw.
    """
    question_slots, vendor_slots, type_slots, cell_slots = slots
    n_models, n_types = small_tier.shape[0], type_slots.shape[0]
    ability_type = _sample_type_abilities(
        vendor_index,
        small_tier,
        trend_basis,
        n_vendors=vendor_slots.shape[0],
        n_types=n_types,
        spread_prior_sd=spread_prior_sd,
        type_spread_prior_sd=type_spread_prior_sd,
    )
    period_effect = jnp.asarray(
        numpyro.deterministic("period_effect", _deviation("period", [cell_slots.shape[0]], spread_prior_sd))
    )
    endpoint_effect = jnp.asarray(numpyro.sample("endpoint_effect", dist.Normal(0.0, ENDPOINT_PRIOR_SD)))
    mean = ability_type[model_index, row_type_index] + period_effect[cell_index] + endpoint_effect * endpoint_code
    scale = _sample_noise_scale(n_models, n_types, model_index, row_type_index)
    log_likelihood = _question_log_likelihood(scores - mean, scale, question_index, question_slots.shape[0])
    numpyro.factor("scores", jnp.sum(log_likelihood))


def _deviation(name: str, shape: list[int], prior_sd: Any = SPREAD_PRIOR_SD) -> Any:
    """Gaussian deviations with half-normal spreads and bounded sensitivity to sampled normal coordinates."""
    transform = dist.transforms.ComposeTransform(
        [dist.transforms.AffineTransform(0.0, prior_sd).inv, dist.transforms.SoftplusTransform().inv]
    )
    # Softplus avoids the exponential upper-tail curvature of the default positive transform.
    with handlers.reparam(config={f"tau_{name}": ExplicitReparam(transform)}):
        spread = jnp.asarray(numpyro.sample(f"tau_{name}", dist.HalfNormal(prior_sd)))
    normal_transform = dist.transforms.AffineTransform(0.0, jnp.hypot(1.0, spread / SPREAD_PRIOR_SD))
    # The effect's sensitivity to its normal coordinate stays bounded as the spread grows.
    with handlers.reparam(config={f"{name}_z": ExplicitReparam(normal_transform)}):
        normal = jnp.asarray(numpyro.sample(f"{name}_z", dist.Normal(0.0, 1.0).expand(shape)))
    return spread * normal


def _sample_type_abilities(
    vendor_index: Any,
    small_tier: Any,
    trend_basis: Any,
    *,
    n_vendors: int,
    n_types: int,
    spread_prior_sd: Any = SPREAD_PRIOR_SD,
    type_spread_prior_sd: Any = SPREAD_PRIOR_SD,
) -> Any:
    """theta[m, t] centered across models within each type (the flat offsets leave only contrasts identified)."""
    n_models = small_tier.shape[0]
    trend_coef = numpyro.sample("trend_coef", dist.Normal(0.0, TREND_COEF_PRIOR_SD).expand([trend_basis.shape[1]]))
    tier_effect = jnp.asarray(numpyro.sample("tier_effect", dist.Normal(0.0, TIER_PRIOR_SD)))
    theta = (
        _deviation("vendor", [n_vendors], spread_prior_sd)[vendor_index]
        + trend_basis @ trend_coef
        + tier_effect * small_tier
        + _deviation("model", [n_models], spread_prior_sd)
    )
    theta_type = theta[:, None] + _deviation("type", [n_models, n_types], type_spread_prior_sd)
    return jnp.asarray(numpyro.deterministic("ability_type", theta_type - theta_type.mean(axis=0)))


def _sample_noise_scale(n_models: int, n_types: int, model_index: Any, row_type_index: Any) -> Any:
    sigma_type = jnp.asarray(numpyro.sample("sigma_type", dist.HalfNormal(TYPE_SCALE_PRIOR_SD).expand([n_types])))
    log_kappa = jnp.asarray(
        numpyro.sample("log_kappa", dist.ZeroSumNormal(LOG_KAPPA_PRIOR_SD, event_shape=(n_models,)))
    )
    numpyro.deterministic("kappa", jnp.exp(log_kappa))
    return sigma_type[row_type_index] * jnp.exp(log_kappa[model_index])


def _question_log_likelihood(residuals: Any, scale: Any, question_index: Any, n_questions: int) -> Any:
    """Per question: Gaussian rows sharing a flat offset, the offset integrated out in closed form."""
    weight = 1.0 / scale**2
    total_weight = _segment_sum(weight, question_index, n_questions)
    weighted_sum = _segment_sum(weight * residuals, question_index, n_questions)
    weighted_square = _segment_sum(weight * residuals**2, question_index, n_questions)
    log_scale = _segment_sum(jnp.log(2 * jnp.pi * scale**2), question_index, n_questions)
    return _marginal_from_sums(total_weight, weighted_sum, weighted_square, log_scale)


def _marginal_from_sums(total_weight: Any, weighted_sum: Any, weighted_square: Any, log_scale: Any) -> Any:
    quadratic = weighted_square - weighted_sum**2 / total_weight
    return -0.5 * log_scale + 0.5 * jnp.log(2 * jnp.pi / total_weight) - 0.5 * quadratic


def fit_ability(
    data: AbilityData,
    *,
    spec: Spec = Spec.HIERARCHICAL,
    releases: Mapping[str, ModelRelease] = MODEL_RELEASES,
    design: HierarchyDesign | None = None,
    draws: int = DEFAULT_DRAWS,
    tune: int = DEFAULT_TUNE,
    chains: int = DEFAULT_CHAINS,
    seed: int = 0,
    spread_prior_scale: float = 1.0,
    type_spread_prior_scale: float = 1.0,
) -> az.InferenceData:
    """NUTS on the marginal model, one chain per CPU device (sequential, with numpyro's warning, if JAX started first).

    The hierarchical fit stores each row's model-by-period cell and endpoint code as constant data, so a saved fit
    carries what `question_log_likelihood` needs. `spread_prior_scale` multiplies all four hierarchical spread
    priors; `type_spread_prior_scale` additionally multiplies the model-by-type spread prior.
    """
    scales = np.array([spread_prior_scale, type_spread_prior_scale])
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("hierarchical prior scales must be finite and positive")
    shape = (spec, len(data.scores), len(data.question_keys), len(data.models), len(data.types))
    common = {
        "scores": data.scores,
        "question_index": data.question_index,
        "model_index": data.model_index,
        "row_type_index": data.row_type_index,
    }
    if spec is Spec.POOLED:
        mcmc = _sampler(ability_model, draws=draws, tune=tune, chains=chains, shape=shape)
        slots = (np.zeros(len(data.question_keys)), np.zeros(len(data.models)), np.zeros(len(data.types)))
        mcmc.run(jax.random.PRNGKey(seed), **common, slots=slots)
        return az.from_numpyro(mcmc)
    design = hierarchy_design(data, releases) if design is None else design
    if len(design.cell_index) != len(data.scores):
        raise ValueError("the design's rows do not match the data's rows")
    mcmc = _sampler(
        hierarchical_ability_model,
        draws=draws,
        tune=tune,
        chains=chains,
        shape=(*shape, len(design.vendors), len(design.cells), design.trend_basis.shape[1]),
    )
    slots = (
        np.zeros(len(data.question_keys)),
        np.zeros(len(design.vendors)),
        np.zeros(len(data.types)),
        np.zeros(len(design.cells)),
    )
    mcmc.run(
        jax.random.PRNGKey(seed),
        **common,
        cell_index=design.cell_index,
        endpoint_code=design.endpoint_code,
        vendor_index=design.vendor_index,
        small_tier=design.small_tier,
        trend_basis=design.trend_basis,
        slots=slots,
        spread_prior_sd=SPREAD_PRIOR_SD * spread_prior_scale,
        type_spread_prior_sd=SPREAD_PRIOR_SD * spread_prior_scale * type_spread_prior_scale,
    )
    constant_data = {"cell_index": design.cell_index, "endpoint_code": design.endpoint_code}
    inference = az.from_numpyro(mcmc, constant_data=constant_data, dims={name: ["row"] for name in constant_data})
    inference.posterior.attrs.update(
        spread_prior_sd=SPREAD_PRIOR_SD * spread_prior_scale,
        type_spread_prior_sd=SPREAD_PRIOR_SD * spread_prior_scale * type_spread_prior_scale,
    )
    return inference


@functools.cache
def _sampler(model: Callable[..., None], *, draws: int, tune: int, chains: int, shape: tuple[Any, ...]) -> MCMC:
    """One compiled sampler per model, size and settings; `shape` is only a cache key (reuse across sizes fails)."""
    del shape
    return MCMC(
        NUTS(model, target_accept_prob=TARGET_ACCEPT),
        num_warmup=tune,
        num_samples=draws,
        num_chains=chains,
        chain_method="parallel",
        progress_bar=False,
        jit_model_args=True,
    )


def is_hierarchical(inference: az.InferenceData) -> bool:
    return "ability_type" in inference.posterior


def fit_or_load(data: AbilityData, path: Path, **fit_settings: Any) -> az.InferenceData:
    """Fit and save to `path` (netCDF), or load the fit saved there; callers name the path after the index build."""
    if path.exists():
        return az.from_netcdf(path)
    inference = fit_ability(data, **fit_settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    inference.to_netcdf(path)
    return inference


def table_or_load(path: Path, compute: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Compute a table and save it to `path` (parquet), or load the one saved there."""
    if path.exists():
        return pd.read_parquet(path)
    table = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path)
    return table


def posterior_draws(inference: az.InferenceData, name: str) -> np.ndarray:
    """A posterior variable as (draws, ...) with chains stacked."""
    values = np.asarray(inference.posterior[name].values)
    return values.reshape(-1, *values.shape[2:])


def fit_diagnostics(inference: az.InferenceData, *, allow_diagnostics_warnings: bool = False) -> dict[str, Any]:
    """The repo's strict sampler gate over every posterior variable."""
    return sampling_diagnostics(inference, allow_diagnostics_warnings=allow_diagnostics_warnings)


def mix_weights(data: AbilityData, type_mix: Mapping[str, float]) -> np.ndarray:
    """`type_mix` in the data's type order, validated: every fitted type weighted, weights summing to one."""
    if set(type_mix) != set(data.types):
        raise ValueError(f"type mix covers {sorted(type_mix)}, the data {sorted(data.types)}")
    weights = np.array([type_mix[question_type] for question_type in data.types])
    if not np.isclose(weights.sum(), 1.0) or (weights < 0).any():
        raise ValueError(f"type mix weights must be non-negative and sum to one: {dict(type_mix)}")
    return weights


def type_ability_draws(inference: az.InferenceData) -> np.ndarray:
    """(draws, models, types): ability within each question type, centered across models per type."""
    if not is_hierarchical(inference):
        raise ValueError("per-type abilities exist only in the hierarchical fit")
    return posterior_draws(inference, "ability_type")


def ability_draws(
    data: AbilityData, inference: az.InferenceData, type_mix: Mapping[str, float] = PRODUCTION_TYPE_MIX
) -> np.ndarray:
    """(draws, models): the headline ability, points per question against the fitted models' mean.

    Pooled fit: the one ability per model. Hierarchical fit: per-type abilities averaged with `type_mix`.
    """
    if not is_hierarchical(inference):
        return posterior_draws(inference, "theta")
    return type_ability_draws(inference) @ mix_weights(data, type_mix)


def _interval_columns(values: np.ndarray, prefix: str) -> dict[str, float]:
    columns = {prefix: float(np.mean(values))}
    for level in INTERVAL_LEVELS:
        tail = (100 - level) / 200
        low, high = np.quantile(values, [tail, 1 - tail])
        columns[f"{prefix}_low_{level}"] = float(low)
        columns[f"{prefix}_high_{level}"] = float(high)
    return columns


def ability_table(
    data: AbilityData, inference: az.InferenceData, type_mix: Mapping[str, float] = PRODUCTION_TYPE_MIX
) -> pd.DataFrame:
    """One row per model: headline ability (points per question against the fitted models' mean) with intervals."""
    ability = ability_draws(data, inference, type_mix)
    kappa = posterior_draws(inference, "kappa")
    by_model = data.rows.groupby("model").agg(
        rows=("score", "size"),
        first_submitted=("submitted_at", "min"),
        last_submitted=("submitted_at", "max"),
        eras=("config_era", lambda eras: ", ".join(sorted(set(eras.astype(str))))),
    )
    records = [
        {
            "model": model,
            "vendor": vendor_of(model),
            **_interval_columns(ability[:, index], "ability"),
            "prob_above_mean": float((ability[:, index] > 0).mean()),
            "scale_multiplier": float(kappa[:, index].mean()),
        }
        for index, model in enumerate(data.models)
    ]
    table = pd.DataFrame.from_records(records).set_index("model").join(by_model)
    return table.sort_values("ability", ascending=False).reset_index()


def type_ability_table(data: AbilityData, inference: az.InferenceData) -> pd.DataFrame:
    """One row per model and question type: the per-type ability with intervals and the rows behind it."""
    draws = type_ability_draws(inference)
    rows = data.rows.groupby(["model", "question_type"]).size()
    return pd.DataFrame.from_records(
        {
            "model": model,
            "question_type": question_type,
            "rows": int(rows.get((model, question_type), 0)),
            **_interval_columns(draws[:, m, t], "ability"),
        }
        for m, model in enumerate(data.models)
        for t, question_type in enumerate(data.types)
    )


def period_deviation_table(data: AbilityData, inference: az.InferenceData) -> pd.DataFrame:
    """One row per model and period: the fitted deviation from the model's ability in that period."""
    effects = posterior_draws(inference, "period_effect")
    cell_index = np.asarray(inference.constant_data["cell_index"].values)
    keys = list(zip(data.rows["model"].astype(str), data.rows[PERIOD_COLUMN].astype(str), strict=True))
    cells = dict(zip(cell_index.tolist(), keys, strict=True))
    return pd.DataFrame.from_records(
        {
            "model": cells[cell][0],
            "period": cells[cell][1],
            "rows": int((cell_index == cell).sum()),
            **_interval_columns(effects[:, cell], "deviation"),
        }
        for cell in sorted(cells)
    )


def spread_table(inference: az.InferenceData) -> pd.DataFrame:
    """Each learned spread against its half-normal prior: posterior median and 90% interval beside the prior's."""
    records = []
    for name in ("vendor", "model", "type", "period"):
        key = "type_spread_prior_sd" if name == "type" else "spread_prior_sd"
        prior_sd = inference.posterior.attrs.get(key, SPREAD_PRIOR_SD)
        prior_quantiles = np.asarray(halfnorm.ppf([0.05, 0.5, 0.95], scale=prior_sd), dtype=float)
        draws = posterior_draws(inference, f"tau_{name}")
        low, median, high = np.quantile(draws, [0.05, 0.5, 0.95])
        records.append(
            {
                "spread": name,
                "posterior_median": float(median),
                "posterior_low_90": float(low),
                "posterior_high_90": float(high),
                "prior_median": float(prior_quantiles[1]),
                "prior_low_90": float(prior_quantiles[0]),
                "prior_high_90": float(prior_quantiles[2]),
            }
        )
    return pd.DataFrame.from_records(records)


def type_weights(data: AbilityData, inference: az.InferenceData) -> pd.DataFrame:
    """Each question type's share of the weight behind an ability: rows of that type over the type's noise variance."""
    sigma_type = posterior_draws(inference, "sigma_type").mean(axis=0)
    rows = np.bincount(data.row_type_index, minlength=len(data.types))
    precision = rows / sigma_type**2
    return pd.DataFrame(
        {
            "question_type": data.types,
            "rows": rows,
            "share_of_rows": rows / rows.sum(),
            "noise_sd": sigma_type,
            "share_of_weight": precision / precision.sum(),
        }
    )


def trend_curve(
    data: AbilityData,
    inference: az.InferenceData,
    days: Sequence[date],
    releases: Mapping[str, ModelRelease] = MODEL_RELEASES,
    *,
    design: HierarchyDesign | None = None,
) -> pd.DataFrame:
    """The shared release-date trend at `days`: posterior mean and 90% interval, centered on the fitted models."""
    design = hierarchy_design(data, releases) if design is None else design
    basis = trend_basis_at(design, np.array([years_since_origin(day) for day in days]))
    curve = posterior_draws(inference, "trend_coef") @ basis.T
    low, high = np.quantile(curve, [0.05, 0.95], axis=0)
    return pd.DataFrame({"released": pd.to_datetime(list(days)), "mean": curve.mean(axis=0), "low": low, "high": high})


def question_log_likelihood(
    data: AbilityData, inference: az.InferenceData, design: HierarchyDesign | None = None
) -> np.ndarray:
    """(chains, draws, questions): each question's marginal log likelihood under each posterior draw, either spec.

    `data` may hold other questions than the fit (held-out scoring); a hierarchical fit then needs their `design`.
    """
    chains, draws = inference.posterior.sizes["chain"], inference.posterior.sizes["draw"]
    row_mean = _row_mean_draws(data, inference, design)
    sigma_type, kappa = posterior_draws(inference, "sigma_type"), posterior_draws(inference, "kappa")
    incidence = csr_matrix(
        (np.ones(len(data.scores)), (data.question_index, np.arange(len(data.scores)))),
        shape=(len(data.question_keys), len(data.scores)),
    )

    def per_question(values: np.ndarray) -> np.ndarray:
        return np.asarray(incidence @ values.T).T

    blocks = []
    for start in range(0, chains * draws, LOG_LIKELIHOOD_CHUNK):
        chunk = slice(start, min(start + LOG_LIKELIHOOD_CHUNK, chains * draws))
        scale = sigma_type[chunk][:, data.row_type_index] * kappa[chunk][:, data.model_index]
        residuals = data.scores - row_mean(chunk)
        weight = 1.0 / scale**2
        total_weight = per_question(weight)
        weighted_sum = per_question(weight * residuals)
        weighted_square = per_question(weight * residuals**2)
        log_scale = per_question(np.log(2 * np.pi * scale**2))
        blocks.append(np.asarray(_marginal_from_sums(total_weight, weighted_sum, weighted_square, log_scale)))
    return np.concatenate(blocks).reshape(chains, draws, len(data.question_keys))


def _row_mean_draws(
    data: AbilityData, inference: az.InferenceData, design: HierarchyDesign | None
) -> Callable[[slice], np.ndarray]:
    """A function from a slice of stacked draws to each row's fitted mean (question offset excluded)."""
    if not is_hierarchical(inference):
        theta = posterior_draws(inference, "theta")
        return lambda chunk: theta[chunk][:, data.model_index]
    if design is None:
        cell_index = np.asarray(inference.constant_data["cell_index"].values)
        endpoint_code = np.asarray(inference.constant_data["endpoint_code"].values)
    else:
        cell_index, endpoint_code = design.cell_index, design.endpoint_code
    if len(cell_index) != len(data.scores):
        raise ValueError("the design's rows do not match the data's rows")
    ability = posterior_draws(inference, "ability_type")
    period = posterior_draws(inference, "period_effect")
    endpoint = posterior_draws(inference, "endpoint_effect")
    return lambda chunk: (
        ability[chunk][:, data.model_index, data.row_type_index]
        + period[chunk][:, cell_index]
        + endpoint[chunk][:, None] * endpoint_code
    )


def loo_by_question(data: AbilityData, inference: az.InferenceData) -> Any:
    """PSIS-LOO with the question as the unit: each question's members' scores are left out together."""
    log_likelihood = question_log_likelihood(data, inference)
    tree = az.from_dict(
        {
            "posterior": {"sigma_type": inference.posterior["sigma_type"].values},
            "log_likelihood": {"scores": log_likelihood},
        }
    )
    return az.loo(tree, pointwise=True, var_name="scores")


def pairwise_table(
    data: AbilityData,
    inference: az.InferenceData,
    pairs: Sequence[tuple[str, str]],
    type_mix: Mapping[str, float] = PRODUCTION_TYPE_MIX,
) -> pd.DataFrame:
    """Posterior of ability(a) - ability(b) in points per question, and P(a scores higher on the same question)."""
    ability = ability_draws(data, inference, type_mix)
    position = {model: index for index, model in enumerate(data.models)}
    links = linking_table(data)
    link_lookup = {frozenset((row.model_a, row.model_b)): row for row in links.itertuples(index=False)}
    records = []
    for model_a, model_b in pairs:
        if model_a not in position or model_b not in position:
            raise ValueError(f"pair ({model_a}, {model_b}) names a model outside the fit")
        difference = ability[:, position[model_a]] - ability[:, position[model_b]]
        summary = interval_summary(difference)
        link = link_lookup[frozenset((model_a, model_b))]
        records.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "difference": summary["mean"],
                "difference_low_90": summary["interval_90"][0],
                "difference_high_90": summary["interval_90"][1],
                "difference_low_95": summary["interval_95"][0],
                "difference_high_95": summary["interval_95"][1],
                "prob_a_better": float((difference > 0).mean()),
                "shared_questions": link.shared_questions,
                "hops": link.hops,
                "weakest_link_questions": link.weakest_link_questions,
                "difference_sd": float(difference.std()),
            }
        )
    return pd.DataFrame.from_records(records)


def orient_better_first(pairs: pd.DataFrame) -> pd.DataFrame:
    """A pairwise table with each row flipped, where needed, so model_a has the higher posterior mean ability."""
    flip = pairs["difference"] < 0
    oriented = pairs.copy()
    oriented.loc[flip, ["model_a", "model_b"]] = pairs.loc[flip, ["model_b", "model_a"]].to_numpy()
    oriented.loc[flip, "difference"] = -pairs.loc[flip, "difference"]
    for level in ("90", "95"):
        oriented.loc[flip, f"difference_low_{level}"] = -pairs.loc[flip, f"difference_high_{level}"]
        oriented.loc[flip, f"difference_high_{level}"] = -pairs.loc[flip, f"difference_low_{level}"]
    oriented.loc[flip, "prob_a_better"] = 1.0 - pairs.loc[flip, "prob_a_better"]
    return oriented


def probability_matrix(
    data: AbilityData,
    inference: az.InferenceData,
    models: Sequence[str],
    type_mix: Mapping[str, float] = PRODUCTION_TYPE_MIX,
) -> pd.DataFrame:
    """P(row model's ability exceeds column model's), for a chosen set of models."""
    ability = ability_draws(data, inference, type_mix)
    position = {model: index for index, model in enumerate(data.models)}
    chosen = ability[:, [position[model] for model in models]]
    matrix = (chosen[:, :, None] > chosen[:, None, :]).mean(axis=0)
    return pd.DataFrame(matrix, index=list(models), columns=list(models))


def all_pairs(models: Sequence[str]) -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(models) for b in models[i + 1 :]]


def vendor_of(model: str) -> str:
    for vendor, pattern in VENDOR_PATTERNS.items():
        if pattern.match(model):
            return vendor
    raise ValueError(f"no vendor pattern matches {model=}; add it to VENDOR_PATTERNS")


def lineage_pairs(table: pd.DataFrame) -> list[tuple[str, str]]:
    """Each vendor's models in order of first use, as (successor, predecessor) pairs."""
    ordered = table.sort_values("first_submitted")
    pairs: list[tuple[str, str]] = []
    for _, group in ordered.groupby("vendor", sort=True):
        models = group["model"].tolist()
        pairs.extend(zip(models[1:], models[:-1], strict=True))
    return pairs


def write_outputs(data: AbilityData, inference: az.InferenceData, output_dir: Path) -> dict[str, Any]:
    """Ability, every pairwise contrast, the linking table and the diagnostics, as files under `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics = fit_diagnostics(inference)
    table = ability_table(data, inference)
    table.to_csv(output_dir / "ability.csv", index=False)
    if is_hierarchical(inference):
        type_ability_table(data, inference).to_csv(output_dir / "ability_by_type.csv", index=False)
        period_deviation_table(data, inference).to_csv(output_dir / "period_deviations.csv", index=False)
        spread_table(inference).to_csv(output_dir / "spreads.csv", index=False)
    pairwise_table(data, inference, all_pairs(data.models)).to_csv(output_dir / "pairwise.csv", index=False)
    linking_table(data).to_csv(output_dir / "linking.csv", index=False)
    summary = {
        "rows": len(data.scores),
        "questions": len(data.question_keys),
        "models": len(data.models),
        "excluded": data.excluded,
        "not_estimable_models": data.sparse_models,
        "diagnostics": {key: value for key, value in diagnostics.items() if key != "parameters"},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit every ensemble member's ability on one scale (free, offline).")
    parser.add_argument("--index-dir", type=Path, default=Path("backtests/trace_index"))
    parser.add_argument("--output-dir", type=Path, default=Path("scratch/model_ability"))
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--tune", type=int, default=DEFAULT_TUNE)
    parser.add_argument("--chains", type=int, default=DEFAULT_CHAINS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spec", type=Spec, choices=list(Spec), default=Spec.HIERARCHICAL)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    data = prepare_ability_data(load_member_rows(args.index_dir), merge_free_routes=args.spec is Spec.HIERARCHICAL)
    logger.info(f"fitting {args.spec=} {len(data.models)=} {len(data.question_keys)=} {len(data.scores)=}")
    inference = fit_ability(data, spec=args.spec, draws=args.draws, tune=args.tune, chains=args.chains, seed=args.seed)
    summary = write_outputs(data, inference, args.output_dir)
    logger.info(f"wrote {args.output_dir}: {summary['diagnostics']=}")


if __name__ == "__main__":
    main()
