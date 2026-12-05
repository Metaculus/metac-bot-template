"""Generic hierarchical analysis of paired score differences."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Literal, cast

import numpy as np
import pymc as pm

from metaculus_bot.performance_analysis.posterior_summary import (
    DEFAULT_CHAINS,
    DEFAULT_DRAWS,
    DEFAULT_TUNE,
    TARGET_ACCEPT,
    interval_summary,
    sampling_diagnostics,
)

Likelihood = Literal["student_t", "normal"]
EFFECT_PRIOR_SD = 5.0
OFFSET_SCALE_PRIOR_SD = 5.0
NOISE_SCALE_PRIOR_SD = 15.0
# Below nu = 1, exact zero differences can collapse the Student-t scale to zero.
STUDENT_T_NU_FLOOR = 1.0
FIT_DISAGREEMENT_POINTS = 1.0


@dataclass(frozen=True)
class PairedScoreRow:
    unit_id: str
    cluster_id: str
    group: str
    replicate: int
    difference: float
    member: str | None = None


@dataclass(frozen=True)
class PairedData:
    units: tuple[str, ...]
    clusters: tuple[str, ...]
    groups: tuple[str, ...]
    members: tuple[str, ...]
    unit_index: np.ndarray
    cluster_index: np.ndarray
    group_index: np.ndarray
    member_index: np.ndarray | None
    differences: np.ndarray
    replicated_within_member: bool

    @property
    def has_multiple_groups(self) -> bool:
        return len(self.groups) > 1

    @property
    def has_multiple_members(self) -> bool:
        return len(self.members) > 1

    @property
    def has_shared_clusters(self) -> bool:
        return len(self.units) > len(self.clusters)

    @property
    def has_repeated_units(self) -> bool:
        return len(self.differences) > len(self.units)


def prepare_paired_data(rows: Sequence[PairedScoreRow]) -> PairedData:
    if not rows:
        raise ValueError("paired data requires at least one row")
    has_members = [row.member is not None for row in rows]
    if any(has_members) and not all(has_members):
        raise ValueError("rows cannot mix member and non-member values")
    unit_cluster: dict[str, str] = {}
    unit_group: dict[str, str] = {}
    seen: set[tuple[str, int, str | None]] = set()
    for row in rows:
        if not math.isfinite(row.difference):
            raise ValueError(f"non-finite difference for unit {row.unit_id}")
        if row.unit_id in unit_cluster and unit_cluster[row.unit_id] != row.cluster_id:
            raise ValueError(f"unit {row.unit_id} belongs to multiple clusters")
        if row.unit_id in unit_group and unit_group[row.unit_id] != row.group:
            raise ValueError(f"unit {row.unit_id} belongs to multiple groups")
        unit_cluster[row.unit_id] = row.cluster_id
        unit_group[row.unit_id] = row.group
        key = (row.unit_id, row.replicate, row.member)
        if key in seen:
            raise ValueError(f"repeated unit, replicate, member row: {key}")
        seen.add(key)
    units = tuple(sorted(unit_cluster))
    clusters = tuple(sorted({row.cluster_id for row in rows}))
    groups = tuple(sorted({row.group for row in rows}))
    members = tuple(sorted({row.member for row in rows if row.member is not None}))
    return PairedData(
        units=units,
        clusters=clusters,
        groups=groups,
        members=members,
        unit_index=np.asarray([units.index(row.unit_id) for row in rows], dtype=int),
        cluster_index=np.asarray([clusters.index(row.cluster_id) for row in rows], dtype=int),
        group_index=np.asarray([groups.index(row.group) for row in rows], dtype=int),
        member_index=np.asarray([members.index(row.member) for row in rows], dtype=int) if all(has_members) else None,
        differences=np.asarray([row.difference for row in rows], dtype=float),
        replicated_within_member=len(seen) > len({(unit, member) for unit, _, member in seen}),
    )


def resolve_group_weights(data: PairedData, group_weights: Mapping[str, float] | None = None) -> dict[str, float]:
    """Resolve a type mix over groups present in the data, defaulting to distinct-unit shares."""
    if group_weights is None:
        unit_groups: dict[str, str] = {}
        # PairedData indexes rows, so recover one group per distinct unit.
        for unit_index, group_index in zip(data.unit_index, data.group_index, strict=True):
            unit_groups[data.units[int(unit_index)]] = data.groups[int(group_index)]
        counts = {group: sum(value == group for value in unit_groups.values()) for group in data.groups}
        total = len(unit_groups)
        return {group: count / total for group, count in counts.items()}
    missing = sorted(set(data.groups) - group_weights.keys())
    if missing:
        raise ValueError(f"group_weights missing groups present in data: {', '.join(missing)}")
    used = {group: float(group_weights[group]) for group in data.groups}
    if any(not math.isfinite(weight) or weight <= 0 for weight in used.values()):
        raise ValueError("all group_weights for groups present in data must be positive finite values")
    scale = max(used.values())
    scaled = {group: weight / scale for group, weight in used.items()}
    total = sum(scaled.values())
    return {group: weight / total for group, weight in scaled.items()}


def build_model(data: PairedData, *, likelihood: Likelihood, effect_prior_sd: float = EFFECT_PRIOR_SD) -> pm.Model:
    if likelihood not in ("student_t", "normal"):
        raise ValueError(f"unknown likelihood: {likelihood}")
    coords: dict[str, tuple[str, ...]] = {
        "group_level": data.groups,
        "cluster_level": data.clusters,
        "unit_level": data.units,
        "observation": tuple(str(index) for index in range(len(data.differences))),
    }
    if data.member_index is not None:
        coords["member_level"] = data.members
    # Unreplicated offsets are indistinguishable from residual variation.
    offset_indices = {
        "group": data.group_index if data.has_multiple_groups else None,
        "cluster": data.cluster_index if data.has_shared_clusters else None,
        "unit": data.unit_index if data.has_repeated_units else None,
        "member": data.member_index if data.has_multiple_members else None,
    }
    with pm.Model(coords=coords) as model:
        effect = pm.Normal("effect", 0, effect_prior_sd)
        scales = _offset_scales(
            include_cluster=offset_indices["cluster"] is not None, include_unit=offset_indices["unit"] is not None
        )
        mu: Any = effect
        for name, index in offset_indices.items():
            if index is None:
                continue
            tau = scales[name] if name in scales else pm.HalfNormal(f"tau_{name}", OFFSET_SCALE_PRIOR_SD)
            dimension = f"{name}_level"
            # Center member offsets so the effect is the equal-weight mean across models.
            standardized = (
                pm.ZeroSumNormal(f"z_{name}", sigma=1, dims=dimension)
                if name == "member"
                else pm.Normal(f"z_{name}", 0, 1, dims=dimension)
            )
            offset = pm.Deterministic(name, tau * standardized, dims=dimension)
            mu = mu + cast(Any, offset)[index]
        sigma = pm.HalfNormal("sigma", NOISE_SCALE_PRIOR_SD)
        if likelihood == "student_t":
            nu = pm.Deterministic("nu", STUDENT_T_NU_FLOOR + pm.Gamma("nu_above_floor", 2, 0.1))
            pm.StudentT("difference", nu=nu, mu=mu, sigma=sigma, observed=data.differences, dims="observation")
        else:
            pm.Normal("difference", mu=mu, sigma=sigma, observed=data.differences, dims="observation")
    return model


def _offset_scales(*, include_cluster: bool, include_unit: bool) -> dict[str, Any]:
    """Sample event and question scales jointly when both effects are present.

    The combined scale and share describe standardized scales before applying their separate prior widths.
    """
    if not (include_cluster and include_unit):
        names = [name for name, included in (("cluster", include_cluster), ("unit", include_unit)) if included]
        return {name: pm.HalfNormal(f"tau_{name}", OFFSET_SCALE_PRIOR_SD) for name in names}
    combined = pm.Deterministic(
        "tau_combined", OFFSET_SCALE_PRIOR_SD * pm.ChiSquared("combined_scale_chi_squared", 2) ** 0.5
    )
    event_share = pm.Beta("standardized_event_variance_share", 1, 1)
    return {
        "cluster": pm.Deterministic("tau_cluster", cast(Any, combined) * event_share**0.5),
        "unit": pm.Deterministic("tau_unit", combined * (1 - event_share) ** 0.5),
    }


def sample_prior(data: PairedData, *, likelihood: Likelihood, draws: int, seed: int) -> Any:
    model = build_model(data, likelihood=likelihood)
    with model:
        return pm.sample_prior_predictive(draws=draws, random_seed=seed, return_inferencedata=True)


def fit_model(
    data: PairedData,
    *,
    likelihood: Likelihood,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    effect_prior_sd: float = EFFECT_PRIOR_SD,
) -> Any:
    model = build_model(data, likelihood=likelihood, effect_prior_sd=effect_prior_sd)
    with model:
        return pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=chains,
            random_seed=seed,
            target_accept=TARGET_ACCEPT,
            return_inferencedata=True,
        )


def _effect_summary(values: np.ndarray, thresholds: Sequence[float]) -> dict[str, Any]:
    result = interval_summary(values)
    result["p_above_zero"] = float((values > 0).mean())
    result["p_gain_above"] = {str(threshold): float((values > threshold).mean()) for threshold in thresholds}
    result["p_loss_above"] = {str(threshold): float((values < -threshold).mean()) for threshold in thresholds}
    result["draws"] = values.ravel().tolist()
    return result


def summarize_fit(
    data: PairedData,
    inference: Any,
    *,
    likelihood: Likelihood,
    group_weights: Mapping[str, float] | None = None,
    thresholds: Sequence[float] = (2.0,),
    allow_diagnostics_warnings: bool = False,
) -> dict[str, Any]:
    diagnostics = sampling_diagnostics(inference, allow_diagnostics_warnings=allow_diagnostics_warnings)
    posterior = inference.posterior
    intercept_values = posterior["effect"].values
    resolved_weights = resolve_group_weights(data, group_weights)
    effect_values = intercept_values
    if "group" in posterior:
        effect_values = intercept_values + sum(
            weight * posterior["group"].sel(group_level=name).values for name, weight in resolved_weights.items()
        )
    result: dict[str, Any] = {
        "likelihood": likelihood,
        "effect": _effect_summary(effect_values, thresholds),
        "intercept": interval_summary(intercept_values),
    }
    result["groups"] = {
        name: interval_summary(
            intercept_values + posterior["group"].sel(group_level=name).values
            if "group" in posterior
            else intercept_values
        )
        for name in data.groups
    }
    result["members"] = (
        {
            name: interval_summary(
                effect_values + posterior["member"].sel(member_level=name).values
                if "member" in posterior
                else effect_values
            )
            for name in data.members
        }
        if data.member_index is not None
        else {}
    )
    scales = [
        name for name in ("tau_group", "tau_cluster", "tau_unit", "tau_member", "sigma", "nu") if name in posterior
    ]
    result["scales"] = {name: interval_summary(posterior[name].values) for name in scales}
    result["tau_cluster_squared"] = _mean_square(posterior, "tau_cluster")
    result["tau_unit_squared"] = _mean_square(posterior, "tau_unit")
    result["variance_between"] = result["tau_cluster_squared"] + result["tau_unit_squared"]
    result["variance_within"] = _mean_square(posterior, "sigma")
    result["diagnostics"] = diagnostics
    return result


def _mean_square(posterior: Any, name: str) -> float:
    """Posterior mean of a scale squared; an offset left out of the model contributes no variance of its own."""
    return float((posterior[name].values ** 2).mean()) if name in posterior else 0.0


def bayesian_bootstrap(
    rows: Sequence[PairedScoreRow],
    *,
    draws: int = 20_000,
    seed: int,
    thresholds: Sequence[float] = (2.0,),
    group_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Resample events, average member means equally within each type, and combine types with the resolved mix."""
    data = prepare_paired_data(rows)
    resolved_weights = resolve_group_weights(data, group_weights)
    if data.member_index is None:
        grouped: dict[tuple[str, str, str], list[float]] = {}
        for row in rows:
            grouped.setdefault((row.unit_id, row.cluster_id, row.group), []).append(row.difference)
        units = [(cluster, group, "", float(np.mean(values))) for (_, cluster, group), values in grouped.items()]
    else:
        grouped_member: dict[tuple[str, str, str, str], list[float]] = {}
        for row in rows:
            grouped_member.setdefault((row.unit_id, row.cluster_id, row.group, row.member or ""), []).append(
                row.difference
            )
        units = [
            (cluster, group, member, float(np.mean(values)))
            for (_, cluster, group, member), values in grouped_member.items()
        ]
    cluster_names = tuple(sorted({cluster for cluster, _, _, _ in units}))
    cluster_indices = np.asarray([cluster_names.index(cluster) for cluster, _, _, _ in units], dtype=np.intp)
    unit_groups = np.asarray([group for _, group, _, _ in units])
    unit_members = np.asarray([member for _, _, member, _ in units])
    unit_means = np.asarray([value for _, _, _, value in units])
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(len(cluster_names)), size=draws)
    unit_weights = np.take(weights, cluster_indices, axis=1)
    draw_values, counts = _bootstrap_member_means(
        unit_groups, unit_members, unit_means, unit_weights, resolved_weights=resolved_weights
    )
    return {
        "effect": _effect_summary(draw_values, thresholds),
        "member_unit_counts": counts if data.member_index is not None else {},
    }


def _bootstrap_member_means(
    unit_groups: np.ndarray,
    unit_members: np.ndarray,
    unit_means: np.ndarray,
    unit_weights: np.ndarray,
    *,
    resolved_weights: Mapping[str, float],
) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
    draw_values = np.zeros(unit_weights.shape[0])
    counts: dict[str, dict[str, int]] = {}
    for group, weight in resolved_weights.items():
        member_means = []
        counts[group] = {}
        for member in np.unique(unit_members[unit_groups == group]):
            selected = (unit_groups == group) & (unit_members == member)
            counts[group][member] = int(selected.sum())
            selected_weights = unit_weights[:, selected]
            member_means.append((selected_weights @ unit_means[selected]) / selected_weights.sum(axis=1))
        draw_values += weight * np.mean(member_means, axis=0)
    return draw_values, counts


def leave_one_cluster_out(
    rows: Sequence[PairedScoreRow], *, group_weights: Mapping[str, float] | None = None
) -> list[dict[str, Any]]:
    """Compare equal-member, type-weighted means; renormalize the mix if removing an event removes a type."""
    data = prepare_paired_data(rows)
    weights = resolve_group_weights(data, group_weights)
    by_unit: dict[str, list[float]] = {}
    unit_clusters: dict[str, str] = {}
    for row in rows:
        by_unit.setdefault(row.unit_id, []).append(row.difference)
        unit_clusters[row.unit_id] = row.cluster_id
    unit_means = {unit_id: float(np.mean(values)) for unit_id, values in by_unit.items()}
    by_cluster: dict[str, list[float]] = {}
    for unit_id, mean in unit_means.items():
        by_cluster.setdefault(unit_clusters[unit_id], []).append(mean)
    if len(by_cluster) < 2:
        raise ValueError("leave-one-cluster-out requires at least two clusters")

    def equal_member_mean(selected_rows: Sequence[PairedScoreRow]) -> float:
        by_group: dict[str, dict[str, dict[str, list[float]]]] = {}
        for row in selected_rows:
            by_group.setdefault(row.group, {}).setdefault(row.member or "", {}).setdefault(row.unit_id, []).append(
                row.difference
            )
        present_weight = sum(weights[group] for group in by_group)
        return float(
            sum(
                weights[group]
                * np.mean([np.mean([np.mean(values) for values in units.values()]) for units in members.values()])
                for group, members in by_group.items()
            )
            / present_weight
        )

    overall = equal_member_mean(rows)
    output = []
    for cluster in by_cluster:
        without = equal_member_mean([row for row in rows if row.cluster_id != cluster])
        output.append(
            {
                "cluster": cluster,
                "units": len(by_cluster[cluster]),
                "mean_without": without,
                "shift": without - overall,
            }
        )
    return sorted(output, key=lambda row: abs(row["shift"]), reverse=True)


def influential_units(rows: Sequence[PairedScoreRow], *, top: int = 10) -> list[dict[str, Any]]:
    prepare_paired_data(rows)
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(row.unit_id, []).append(row.difference)
    result = [{"unit_id": unit_id, "mean": float(np.mean(values))} for unit_id, values in grouped.items()]
    return sorted(result, key=lambda row: abs(row["mean"]), reverse=True)[:top]


def sample_size_statement(
    tau_cluster_squared: float,
    tau_unit_squared: float,
    variance_within: float,
    mean_units_per_cluster: float,
    *,
    replicates_per_unit: int = 2,
    members_per_unit: float = 1.0,
    within_separable: bool = True,
    half_width: float = 2.0,
    interval: float = 0.90,
) -> dict[str, Any]:
    """Questions needed for a given interval half-width. With one row per question and model the residual holds
    question-level variation and draw noise together, so projections to other draw counts would be invented. The
    residual is averaged over every model and replicate on a question; the zero-sum model offsets add no variance."""
    z = NormalDist().inv_cdf((1 + interval) / 2)

    def required(replicates: int) -> int:
        variance_of_unit_mean = (
            mean_units_per_cluster * tau_cluster_squared
            + tau_unit_squared
            + variance_within / (replicates * members_per_unit)
        )
        return math.ceil(z**2 * variance_of_unit_mean / half_width**2)

    return {
        "required_units": required(replicates_per_unit),
        "replicates_per_unit": replicates_per_unit,
        "members_per_unit": members_per_unit,
        "required_units_at_1_replicate": required(1) if within_separable else None,
        "required_units_at_4_replicates": required(4) if within_separable else None,
        "tau_cluster_squared": tau_cluster_squared,
        "tau_unit_squared": tau_unit_squared,
        "mean_units_per_cluster": mean_units_per_cluster,
        "half_width": half_width,
        "interval": interval,
    }


def _replicates_per_unit(rows: Sequence[PairedScoreRow]) -> int:
    counts: dict[tuple[str, str | None], int] = {}
    for row in rows:
        counts[(row.unit_id, row.member)] = counts.get((row.unit_id, row.member), 0) + 1
    return max(counts.values())


def compare_paired(
    rows: Sequence[PairedScoreRow],
    *,
    draws: int = DEFAULT_DRAWS,
    tune: int = DEFAULT_TUNE,
    chains: int = DEFAULT_CHAINS,
    seed: int = 20261125,
    thresholds: Sequence[float] = (2.0,),
    group_weights: Mapping[str, float] | None = None,
    allow_diagnostics_warnings: bool = False,
) -> dict[str, Any]:
    data = prepare_paired_data(rows)
    resolved_weights = resolve_group_weights(data, group_weights)
    student_t = summarize_fit(
        data,
        fit_model(data, likelihood="student_t", draws=draws, tune=tune, chains=chains, seed=seed),
        likelihood="student_t",
        group_weights=resolved_weights,
        thresholds=thresholds,
        allow_diagnostics_warnings=allow_diagnostics_warnings,
    )
    normal = summarize_fit(
        data,
        fit_model(data, likelihood="normal", draws=draws, tune=tune, chains=chains, seed=seed + 1),
        likelihood="normal",
        group_weights=resolved_weights,
        thresholds=thresholds,
        allow_diagnostics_warnings=allow_diagnostics_warnings,
    )
    mean_difference = abs(student_t["effect"]["mean"] - normal["effect"]["mean"])
    opposite_probability = (student_t["effect"]["p_above_zero"] - 0.5) * (normal["effect"]["p_above_zero"] - 0.5) < 0
    return {
        "n_rows": len(rows),
        "n_units": len(data.units),
        "n_clusters": len(data.clusters),
        "student_t": student_t,
        "normal": normal,
        "bootstrap": bayesian_bootstrap(
            rows, draws=20_000, seed=seed, thresholds=thresholds, group_weights=resolved_weights
        ),
        "group_weights": resolved_weights,
        "leave_one_cluster_out": leave_one_cluster_out(rows, group_weights=resolved_weights),
        "fits_disagree": mean_difference > FIT_DISAGREEMENT_POINTS or opposite_probability,
        "influential_units": influential_units(rows),
        "sample_size": sample_size_statement(
            normal["tau_cluster_squared"],
            normal["tau_unit_squared"],
            normal["variance_within"],
            len(data.units) / len(data.clusters),
            replicates_per_unit=_replicates_per_unit(rows),
            members_per_unit=len({(row.unit_id, row.member) for row in rows}) / len(data.units),
            within_separable=data.replicated_within_member,
        ),
    }
