"""Every ensemble member on one ability scale: an IRT-style fit of member scores across eras.

Each resolved question scores every member that forecast it with the same rule, so a per-question offset
absorbs how hard the question was and how lucky its outcome, and a model's ability is what is left: its
expected own-score advantage on the same question. Models that never met are linked through chains of
shared questions. Design, evidence for the choices and reading rules: `docs/performance_analysis.md`
"Model ability on one scale"; the reference design is Epoch's ECI (github.com/epoch-research/eci-public).
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from metaculus_bot.performance_analysis.cohorts import DEGRADED_RUN_QIDS, KNOWN_BUG_QIDS
from metaculus_bot.performance_analysis.posterior_summary import (
    DEFAULT_CHAINS,
    DEFAULT_DRAWS,
    DEFAULT_TUNE,
    interval_summary,
    sampling_diagnostics,
)

logger = logging.getLogger(__name__)

# Offsets reach -500 points, and the integrated-out offset's quadratic form cancels badly in float32.
jax.config.update("jax_enable_x64", val=True)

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
# About 60 smooth parameters with the question offsets integrated out; no divergences at 0.95 in the prototypes.
TARGET_ACCEPT = 0.95

# Family tokens, not model ids (tests/test_model_name_locations.py pins where ids may live).
VENDOR_PATTERNS: dict[str, re.Pattern[str]] = {
    "Anthropic": re.compile(r"^claude"),
    "OpenAI": re.compile(r"^(?:gpt|o\d)"),
    "Google": re.compile(r"^gemini"),
    "xAI": re.compile(r"^grok"),
    "Moonshot": re.compile(r"^kimi"),
    "Alibaba": re.compile(r"^qwen"),
}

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
FORECAST_COLUMNS = ["forecast_key", "question_id", "title", "submitted_at", "config_era"]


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
    """Rankable member rows of the trace index, joined to each forecast's question id, time and era."""
    members = pd.read_parquet(index_dir / "members.parquet", columns=MEMBER_COLUMNS)
    forecasts = pd.read_parquet(index_dir / "forecasts.parquet", columns=FORECAST_COLUMNS)
    if not forecasts["forecast_key"].is_unique:
        raise ValueError("forecasts.parquet has duplicate forecast_key values")
    rows = members[(members["role"] == MEMBER_ROLE) & members["rankable"].astype(bool)]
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
    min_rows_per_model: int = MIN_ROWS_PER_MODEL,
    excluded_qids: frozenset[str] = EXCLUDED_QIDS,
) -> AbilityData:
    """Validate, rescore binary rows under one clamp, drop what carries no contrast, and index the rest."""
    platforms = set(rows["platform"].unique())
    if platforms != {PLATFORM}:
        raise ValueError(f"model ability is fitted on Metaculus rows only; got platforms {sorted(platforms)}")
    frame = rows.copy()
    if merge_slug_spellings:
        frame["model"] = frame["model"].map(canonical_model_name)
    if frame.duplicated(["forecast_key", "model"]).any():
        raise ValueError("a model appears twice on one question after merging slug spellings")
    binary = (frame["question_type"] == BINARY).to_numpy()
    if frame.loc[binary, "prob_on_outcome"].isna().any():
        raise ValueError("binary member rows without prob_on_outcome")
    frame["score"] = frame["own_score"].astype(float)
    frame.loc[binary, "score"] = binary_score_on_outcome(frame.loc[binary, "prob_on_outcome"].to_numpy())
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
    sigma_type = jnp.asarray(numpyro.sample("sigma_type", dist.HalfNormal(TYPE_SCALE_PRIOR_SD).expand([n_types])))
    log_kappa = jnp.asarray(
        numpyro.sample("log_kappa", dist.ZeroSumNormal(LOG_KAPPA_PRIOR_SD, event_shape=(n_models,)))
    )
    numpyro.deterministic("kappa", jnp.exp(log_kappa))
    scale = sigma_type[row_type_index] * jnp.exp(log_kappa[model_index])
    numpyro.factor("scores", _marginal_log_likelihood(scores - theta[model_index], scale, question_index, n_questions))


def _marginal_log_likelihood(residuals: Any, scale: Any, question_index: Any, n_questions: int) -> Any:
    """Gaussian rows sharing a flat per-question offset, the offset integrated out in closed form."""
    weight = 1.0 / scale**2
    total_weight = _segment_sum(weight, question_index, n_questions)
    weighted_sum = _segment_sum(weight * residuals, question_index, n_questions)
    weighted_square = _segment_sum(weight * residuals**2, question_index, n_questions)
    quadratic = weighted_square - weighted_sum**2 / total_weight
    normalizer = -0.5 * jnp.sum(jnp.log(2 * jnp.pi * scale**2)) + 0.5 * jnp.sum(jnp.log(2 * jnp.pi / total_weight))
    return normalizer - 0.5 * jnp.sum(quadratic)


def fit_ability(
    data: AbilityData,
    *,
    draws: int = DEFAULT_DRAWS,
    tune: int = DEFAULT_TUNE,
    chains: int = DEFAULT_CHAINS,
    seed: int = 0,
) -> az.InferenceData:
    """NUTS on the marginal model; chains are vectorized, which suits a model this small."""
    mcmc = _sampler(draws, tune, chains, (len(data.scores), len(data.question_keys), len(data.models), len(data.types)))
    slots = (np.zeros(len(data.question_keys)), np.zeros(len(data.models)), np.zeros(len(data.types)))
    mcmc.run(
        jax.random.PRNGKey(seed),
        scores=data.scores,
        question_index=data.question_index,
        model_index=data.model_index,
        row_type_index=data.row_type_index,
        slots=slots,
    )
    return az.from_numpyro(mcmc)


@functools.cache
def _sampler(draws: int, tune: int, chains: int, shape: tuple[int, int, int, int]) -> MCMC:
    """One compiled sampler per size and settings; `shape` is only a cache key (a sampler reused across sizes fails)."""
    del shape
    return MCMC(
        NUTS(ability_model, target_accept_prob=TARGET_ACCEPT),
        num_warmup=tune,
        num_samples=draws,
        num_chains=chains,
        chain_method="vectorized",
        progress_bar=False,
        jit_model_args=True,
    )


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


def ability_table(data: AbilityData, inference: az.InferenceData) -> pd.DataFrame:
    """One row per model: ability (points per question against the fitted models' mean) with intervals."""
    theta = posterior_draws(inference, "theta")
    kappa = posterior_draws(inference, "kappa")
    rows = data.rows
    by_model = rows.groupby("model").agg(
        rows=("score", "size"),
        first_submitted=("submitted_at", "min"),
        last_submitted=("submitted_at", "max"),
        eras=("config_era", lambda eras: ", ".join(sorted(set(eras.astype(str))))),
    )
    records = []
    for index, model in enumerate(data.models):
        summary = interval_summary(theta[:, index])
        records.append(
            {
                "model": model,
                "vendor": vendor_of(model),
                "ability": summary["mean"],
                "ability_low_90": summary["interval_90"][0],
                "ability_high_90": summary["interval_90"][1],
                "ability_low_95": summary["interval_95"][0],
                "ability_high_95": summary["interval_95"][1],
                "prob_above_mean": float((theta[:, index] > 0).mean()),
                "scale_multiplier": float(kappa[:, index].mean()),
            }
        )
    table = pd.DataFrame.from_records(records).set_index("model").join(by_model)
    return table.sort_values("ability", ascending=False).reset_index()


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


def pairwise_table(data: AbilityData, inference: az.InferenceData, pairs: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """Posterior of ability(a) - ability(b) in points per question, and P(a scores higher on the same question)."""
    theta = posterior_draws(inference, "theta")
    position = {model: index for index, model in enumerate(data.models)}
    links = linking_table(data)
    link_lookup = {frozenset((row.model_a, row.model_b)): row for row in links.itertuples(index=False)}
    records = []
    for model_a, model_b in pairs:
        if model_a not in position or model_b not in position:
            raise ValueError(f"pair ({model_a}, {model_b}) names a model outside the fit")
        difference = theta[:, position[model_a]] - theta[:, position[model_b]]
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


def probability_matrix(data: AbilityData, inference: az.InferenceData, models: Sequence[str]) -> pd.DataFrame:
    """P(row model's ability exceeds column model's), for a chosen set of models."""
    theta = posterior_draws(inference, "theta")
    position = {model: index for index, model in enumerate(data.models)}
    chosen = theta[:, [position[model] for model in models]]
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
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    data = prepare_ability_data(load_member_rows(args.index_dir))
    logger.info(f"fitting {len(data.models)=} {len(data.question_keys)=} {len(data.scores)=} {data.excluded=}")
    inference = fit_ability(data, draws=args.draws, tune=args.tune, chains=args.chains, seed=args.seed)
    summary = write_outputs(data, inference, args.output_dir)
    logger.info(f"wrote {args.output_dir}: {summary['diagnostics']=}")


if __name__ == "__main__":
    main()
