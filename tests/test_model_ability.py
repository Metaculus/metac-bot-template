"""The model-ability fit: data preparation, the linking graph, summaries, and simulation recovery."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from numpyro import distributions as dist
from numpyro import handlers
from scipy.stats import ttest_1samp

from metaculus_bot.constants import FLAGSHIP_TIER, SMALL_TIER, ModelRelease
from metaculus_bot.performance_analysis import model_ability_plots as plots
from metaculus_bot.performance_analysis.cohorts import KNOWN_BUG_QIDS
from metaculus_bot.performance_analysis.model_ability import (
    COMMON_BINARY_CLAMP,
    FREE_ROUTE,
    AbilityData,
    Spec,
    _deviation,
    _question_log_likelihood,
    ability_draws,
    ability_table,
    all_pairs,
    binary_score_on_outcome,
    canonical_model_name,
    fit_ability,
    fit_diagnostics,
    fit_or_load,
    hierarchy_design,
    lineage_pairs,
    linking_table,
    natural_spline_basis,
    orient_better_first,
    pairwise_table,
    prepare_ability_data,
    probability_matrix,
    question_log_likelihood,
    relabel_with_scores,
    split_model_by_era,
    spread_table,
    subset_questions,
    table_or_load,
    trend_basis_at,
    trend_curve,
    type_ability_table,
    type_weights,
    vendor_of,
    write_outputs,
)
from metaculus_bot.performance_analysis.model_ability_checks import (
    HierarchyTruth,
    calibration_recovery_replications,
    calibration_truth,
    held_out_scores,
    model_recovery_replications,
    paired_elpd_difference,
    paired_mean_differences,
    posterior_predictive_table,
    prior_predictive_table,
    questions_resolved_before,
    recovery_table,
    simulate_hierarchical_scores,
    simulate_model_scores,
    worst_rows,
)
from metaculus_bot.scoring_common import baseline_to_peer_factor, binary_log_score

CHAIN_MODELS = ("gpt-a", "claude-b", "gemini-c", "grok-d", "gpt-e", "claude-f", "gemini-g", "grok-h")
QUESTIONS_PER_WINDOW = 100
MEMBERS_PER_WINDOW = 3
START = datetime(2026, 1, 1, tzinfo=UTC)
FIT_SETTINGS: dict[str, Any] = {"draws": 2000, "tune": 1000, "chains": 4}
POOLED_SETTINGS = {**FIT_SETTINGS, "spec": Spec.POOLED}
CHAIN_TYPE_MIX = {"numeric": 0.4, "multiple_choice": 0.3, "discrete": 0.3}
SMALL_CHAIN_MODELS = ("grok-d", "claude-f")
CHAIN_RELEASES = {
    model: ModelRelease(
        date(2025, 1, 1) + timedelta(days=60 * index),
        SMALL_TIER if model in SMALL_CHAIN_MODELS else FLAGSHIP_TIER,
        "test",
    )
    for index, model in enumerate(CHAIN_MODELS)
}


def member_row(key: int, model: str, *, score: float = 10.0, question_type: str = "numeric", **overrides) -> dict:
    row = {
        "forecast_key": f"metaculus:{key}",
        "platform": "metaculus",
        "question_type": question_type,
        "model": model,
        "own_score": score,
        "prob_on_outcome": None,
        "question_id": key,
        "title": f"question {key}",
        "submitted_at": START + timedelta(days=key),
        "config_era": "early" if key < 200 else "late",
        "options": ["a", "b", "c"],
    }
    return row | overrides


def chain_rows(models: tuple[str, ...] = CHAIN_MODELS) -> pd.DataFrame:
    """Overlapping windows of three models each: models at the two ends never meet and link only through chains."""
    rows = []
    key = 1
    for window in range(len(models) - MEMBERS_PER_WINDOW + 1):
        for _ in range(QUESTIONS_PER_WINDOW):
            question_type = ("numeric", "multiple_choice", "discrete")[key % 3]
            rows.extend(member_row(key, model, question_type=question_type) for model in models[window : window + 3])
            key += 1
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def chain_data() -> AbilityData:
    return prepare_ability_data(chain_rows())


@pytest.fixture(scope="module")
def true_theta(chain_data: AbilityData) -> np.ndarray:
    """Abilities in the fit's model order, spread so the chain's end-to-end gap is two dozen points."""
    by_model: dict[str, float] = dict(zip(CHAIN_MODELS, np.linspace(-12.0, 12.0, len(CHAIN_MODELS)), strict=True))
    values = np.array([by_model[model] for model in chain_data.models])
    return values - values.mean()


@pytest.fixture(scope="module")
def recovered(chain_data: AbilityData, true_theta: np.ndarray):
    rng = np.random.default_rng(7)
    scores = simulate_model_scores(
        chain_data,
        theta=true_theta,
        sigma_type=np.array([20.0, 25.0, 25.0]),
        kappa=np.exp(np.linspace(-0.3, 0.3, len(CHAIN_MODELS))),
        rng=rng,
    )
    data = relabel_with_scores(chain_data, scores)
    return data, fit_ability(data, seed=3, **POOLED_SETTINGS)


class TestPrepareAbilityData:
    def test_multiple_choice_score_contrasts_use_option_count(self) -> None:
        rows = pd.DataFrame(
            [
                member_row(1, "gpt-a", question_type="multiple_choice", score=20, options=["a", "b", "c"]),
                member_row(1, "gpt-b", question_type="multiple_choice", score=10, options=["a", "b", "c"]),
                member_row(2, "gpt-a", question_type="multiple_choice", score=20, options=["a", "b", "c", "d"]),
                member_row(2, "gpt-b", question_type="multiple_choice", score=10, options=["a", "b", "c", "d"]),
            ]
        )
        data = prepare_ability_data(rows, min_rows_per_model=1)
        wide = data.rows.pivot(index="forecast_key", columns="model", values="score")
        np.testing.assert_allclose(wide["gpt-a"] - wide["gpt-b"], [10 * np.log(3), 10 * np.log(4)])

    def test_binary_scores_use_the_common_clamp(self) -> None:
        rows = chain_rows()
        binary = pd.DataFrame(
            [
                member_row(900, "gpt-a", question_type="binary", prob_on_outcome=0.01, score=-564.4),
                member_row(900, "claude-b", question_type="binary", prob_on_outcome=0.6, score=26.3),
            ]
        )
        data = prepare_ability_data(pd.concat([rows, binary], ignore_index=True))
        scores = data.rows.set_index(["forecast_key", "model"])["score"]
        assert scores[("metaculus:900", "gpt-a")] == pytest.approx(
            binary_log_score(COMMON_BINARY_CLAMP[0], True) * baseline_to_peer_factor("binary")
        )
        assert scores[("metaculus:900", "claude-b")] == pytest.approx(
            binary_log_score(0.6, True) * baseline_to_peer_factor("binary")
        )

    @pytest.mark.parametrize("probability", [0.02, 0.1, 0.5, 0.93, 0.98])
    def test_vectorized_binary_score_matches_the_scoring_rule(self, probability: float) -> None:
        assert binary_score_on_outcome(np.array([probability]))[0] == pytest.approx(binary_log_score(probability, True))

    def test_aliases_merge_one_model_spelled_two_ways(self) -> None:
        rows = chain_rows(("claude-4.6-opus", "gpt-a", "gemini-c", "grok-d", "claude-opus-4.6", "gpt-e"))
        data = prepare_ability_data(rows)
        assert "claude-4.6-opus" not in data.models
        assert (data.rows["model"] == "claude-opus-4.6").sum() == 3 * QUESTIONS_PER_WINDOW

    def test_alias_collision_on_one_question_raises(self) -> None:
        rows = chain_rows(("gpt-a", "claude-4.6-opus", "claude-opus-4.6", "gemini-c"))
        with pytest.raises(ValueError, match=r".+"):
            prepare_ability_data(rows)

    def test_spellings_stay_apart_when_merging_is_off(self) -> None:
        rows = chain_rows(("claude-4.6-opus", "gpt-a", "gemini-c", "grok-d", "claude-opus-4.6", "gpt-e"))
        data = prepare_ability_data(rows, merge_slug_spellings=False)
        assert {"claude-4.6-opus", "claude-opus-4.6"} <= set(data.models)

    @pytest.mark.parametrize(
        ("raw", "canonical"),
        [("claude-4.6-opus", "claude-opus-4.6"), ("claude-3.5-sonnet", "claude-sonnet-3.5"), ("gpt-5.1", "gpt-5.1")],
    )
    def test_canonical_names_put_the_family_first(self, raw: str, canonical: str) -> None:
        assert canonical_model_name(raw) == canonical

    def test_exclusion_cohort_questions_are_dropped_by_question_id(self) -> None:
        bug_qid = int(sorted(KNOWN_BUG_QIDS)[0])
        extra = pd.DataFrame([member_row(bug_qid, model) for model in ("gpt-a", "claude-b", "gemini-c")])
        data = prepare_ability_data(pd.concat([chain_rows(), extra], ignore_index=True))
        assert f"metaculus:{bug_qid}" not in data.question_keys
        assert data.excluded["exclusion_cohort_rows"] == 3

    def test_sparse_models_and_lone_members_are_dropped_until_stable(self) -> None:
        sparse = pd.DataFrame([member_row(800 + i, "kimi-sparse") for i in range(3)] + [member_row(800, "gpt-a")])
        data = prepare_ability_data(pd.concat([chain_rows(), sparse], ignore_index=True))
        assert "kimi-sparse" not in data.models
        assert data.sparse_models == {"kimi-sparse": 3}
        assert data.excluded["single_member_question_rows"] == 1
        assert data.rows.groupby("forecast_key").size().min() >= 2

    def test_other_platforms_raise(self) -> None:
        rows = chain_rows().assign(platform="mantic")
        with pytest.raises(ValueError, match=r".+"):
            prepare_ability_data(rows)

    def test_disconnected_models_raise(self) -> None:
        island = pd.DataFrame([member_row(5000 + i, model) for i in range(30) for model in ("qwen-x", "kimi-y")])
        with pytest.raises(ValueError, match=r".+"):
            prepare_ability_data(pd.concat([chain_rows(), island], ignore_index=True))


class TestLinkingAndLabels:
    def test_chain_ends_link_through_intermediaries(self, chain_data: AbilityData) -> None:
        links = {frozenset((row.model_a, row.model_b)): row for row in linking_table(chain_data).itertuples()}
        neighbours = links[frozenset(("claude-b", "gpt-a"))]
        far = links[frozenset(("gpt-a", "grok-h"))]
        assert neighbours.hops == 1
        assert far.shared_questions == 0
        assert far.hops == 4
        assert far.weakest_link_questions == QUESTIONS_PER_WINDOW

    def test_split_by_era_relabels_one_model(self) -> None:
        split = split_model_by_era(chain_rows(), "gemini-c")
        assert set(split.loc[split["model"].str.startswith("gemini-c"), "model"]) == {"gemini-c@early", "gemini-c@late"}
        assert (split["model"] == "gpt-a").sum() == QUESTIONS_PER_WINDOW

    def test_vendor_and_lineage(self) -> None:
        assert vendor_of("o3") == "OpenAI"
        assert vendor_of("gemini-3.1-pro-preview@pre_flip") == "Google"
        with pytest.raises(ValueError, match=r".+"):
            vendor_of("mistral-large")
        table = pd.DataFrame(
            {
                "model": ["gpt-5", "gpt-6", "claude-1", "gpt-5.5"],
                "vendor": ["OpenAI", "OpenAI", "Anthropic", "OpenAI"],
                "first_submitted": pd.to_datetime(["2025-01-01", "2026-06-01", "2025-03-01", "2026-01-01"]),
            }
        )
        assert lineage_pairs(table) == [("gpt-5.5", "gpt-5"), ("gpt-6", "gpt-5.5")]


@pytest.mark.slow
class TestSimulationRecovery:
    def test_sampler_passes_the_strict_gate(self, recovered) -> None:
        _, inference = recovered
        assert fit_diagnostics(inference)["passed"]

    def test_abilities_are_recovered_on_a_chained_design(self, recovered, true_theta: np.ndarray) -> None:
        data, inference = recovered
        table = recovery_table(data, true_theta, inference)
        assert table["covered"].sum() >= len(CHAIN_MODELS) - 1
        assert np.corrcoef(table["true_ability"], table["estimate"])[0, 1] > 0.9

    def test_comparisons_along_longer_chains_are_wider(self, recovered) -> None:
        data, inference = recovered
        table = pairwise_table(data, inference, [("gpt-a", "claude-b"), ("gpt-a", "grok-h")]).set_index("model_b")
        hops, spread = table["hops"].to_dict(), table["difference_sd"].to_dict()
        assert hops["grok-h"] > hops["claude-b"]
        assert spread["grok-h"] > 1.5 * spread["claude-b"]

    def test_posterior_predictive_is_calibrated_on_model_data(self, recovered) -> None:
        data, inference = recovered
        table = posterior_predictive_table(data, inference, np.random.default_rng(1), draws=200)
        assert set(table["group"]) >= set(data.models) | set(data.types)
        extreme = ((table["predictive_p"] < 0.01) | (table["predictive_p"] > 0.99)).sum()
        assert extreme <= 2

    def test_prior_predictive_covers_the_data_scale(self, recovered) -> None:
        data, _ = recovered
        table = prior_predictive_table(data, np.random.default_rng(2), draws=200)
        spread = table[table["statistic"] == "sd of deviation"]
        assert ((spread["predictive_p"] > 0.0) & (spread["predictive_p"] < 1.0)).all()

    def test_outputs_are_written(self, recovered, tmp_path) -> None:
        data, inference = recovered
        summary = write_outputs(data, inference, tmp_path)
        assert summary["rows"] == len(data.scores)
        assert json.loads((tmp_path / "summary.json").read_text())["models"] == len(CHAIN_MODELS)
        pairwise = pd.read_csv(tmp_path / "pairwise.csv")
        assert len(pairwise) == len(all_pairs(data.models))


class TestHierarchyDesign:
    def test_free_route_rows_merge_into_the_model_and_keep_their_route(self) -> None:
        rows = chain_rows()
        free = rows["model"].eq("grok-d") & (rows["question_id"] % 2 == 0)
        rows.loc[free, "model"] = "grok-d:free"
        data = prepare_ability_data(rows)
        assert "grok-d:free" not in data.models
        grok = data.rows[data.rows["model"] == "grok-d"]
        assert (grok["route"] == FREE_ROUTE).sum() == free.sum()
        design = hierarchy_design(data, CHAIN_RELEASES)
        codes = design.endpoint_code[(data.rows["model"] == "grok-d").to_numpy()]
        assert design.endpoint_models == ("grok-d",)
        assert set(codes) == {-0.5, 0.5}
        assert (design.endpoint_code[(data.rows["model"] != "grok-d").to_numpy()] == 0).all()
        unmerged = prepare_ability_data(rows, merge_free_routes=False)
        assert "grok-d:free" in unmerged.models

    def test_vendors_tiers_and_cells(self, chain_data: AbilityData) -> None:
        design = hierarchy_design(chain_data, CHAIN_RELEASES)
        assert design.vendors == ("Anthropic", "OpenAI", "Google", "xAI")
        small = {model for model, flag in zip(chain_data.models, design.small_tier, strict=True) if flag}
        assert small == set(SMALL_CHAIN_MODELS)
        expected_cells = set(zip(chain_data.rows["model"], chain_data.rows["config_era"], strict=True))
        assert set(design.cells) == expected_cells
        assert np.allclose(design.trend_basis.mean(axis=0), 0.0)
        assert np.allclose(design.trend_basis.std(axis=0), 1.0)

    def test_a_model_without_a_release_date_raises(self, chain_data: AbilityData) -> None:
        releases = {model: release for model, release in CHAIN_RELEASES.items() if model != "gpt-a"}
        with pytest.raises(ValueError, match=r".+"):
            hierarchy_design(chain_data, releases)

    def test_spline_is_linear_beyond_the_boundary_knots(self) -> None:
        knots = np.array([0.0, 1.0, 2.0, 3.0])
        outside = np.array([3.5, 4.0, 4.5, -1.0, -0.5, 0.0])
        basis = natural_spline_basis(outside, knots)
        assert np.allclose(np.diff(basis[:3], n=2, axis=0), 0.0)
        assert np.allclose(np.diff(basis[3:], n=2, axis=0), 0.0)
        assert basis.shape == (len(outside), len(knots) - 1)


class TestQuestionLikelihood:
    def test_forward_training_uses_only_outcomes_available_at_cutoff(self) -> None:
        rows = pd.DataFrame(
            [member_row(1, model, actual_resolve_time="2026-09-30T23:00:00Z") for model in ("gpt-a", "gpt-b")]
            + [member_row(2, model, actual_resolve_time="2026-10-02T00:00:00Z") for model in ("gpt-a", "gpt-b")]
        )
        data = prepare_ability_data(rows, min_rows_per_model=1)
        assert questions_resolved_before(data, pd.Timestamp("2026-10-01T00:00:00Z")).tolist() == [True, False]

    def test_held_out_evaluator_matches_difference_density(self) -> None:
        data = prepare_ability_data(
            pd.DataFrame(
                [
                    member_row(1, "gpt-a", score=12),
                    member_row(1, "gpt-b", score=-5),
                    member_row(2, "gpt-a", score=3),
                    member_row(2, "gpt-b", score=4),
                ]
            ),
            min_rows_per_model=1,
        )
        inference = az.from_dict(
            {
                "posterior": {
                    "theta": np.array([[[0.0, 0.0]]]),
                    "sigma_type": np.array([[[10.0]]]),
                    "kappa": np.array([[[1.0, 2.0]]]),
                }
            }
        )
        actual = question_log_likelihood(data, inference)[0, 0]
        variance = 10.0**2 + 20.0**2
        expected = [-0.5 * np.log(2 * np.pi * variance) - 0.5 * difference**2 / variance for difference in (17.0, -1.0)]
        np.testing.assert_allclose(actual, expected)

    def test_two_rows_integrate_to_the_density_of_their_difference(self) -> None:
        residuals = np.array([12.0, -5.0, 3.0, 4.0])
        scale = np.array([10.0, 20.0, 15.0, 5.0])
        question_index = np.array([0, 0, 1, 1])
        log_likelihood = np.asarray(_question_log_likelihood(residuals, scale, question_index, 2))
        for question, (a, b) in enumerate([(0, 1), (2, 3)]):
            variance = scale[a] ** 2 + scale[b] ** 2
            expected = -0.5 * np.log(2 * np.pi * variance) - 0.5 * (residuals[a] - residuals[b]) ** 2 / variance
            assert log_likelihood[question] == pytest.approx(expected)

    def test_question_subsets_keep_models_and_reindex_questions(self, chain_data: AbilityData) -> None:
        keep = np.arange(len(chain_data.question_keys)) % 3 == 0
        subset, rows_kept = subset_questions(chain_data, keep)
        assert subset.models == chain_data.models
        assert len(subset.question_keys) == keep.sum()
        assert subset.question_index.max() == keep.sum() - 1
        assert np.array_equal(subset.scores, chain_data.scores[rows_kept])
        keys = np.asarray(subset.question_keys)[subset.question_index]
        assert (keys == subset.rows["forecast_key"].to_numpy()).all()

    def test_paired_elpd_difference(self) -> None:
        scores = pd.DataFrame(
            {
                "question_key": ["a", "b", "c"] * 2,
                "spec": ["hierarchical"] * 3 + ["pooled"] * 3,
                "elpd": [-10.0, -12.0, -9.0, -11.0, -12.5, -10.0],
            }
        )
        result = paired_elpd_difference(scores, Spec.HIERARCHICAL, Spec.POOLED)
        assert result["elpd_difference"] == pytest.approx(2.5)
        assert result["standard_error"] == pytest.approx(np.sqrt(3) * np.std([1.0, 0.5, 1.0], ddof=1))


@pytest.fixture(scope="module")
def hierarchy_truth(chain_data: AbilityData) -> HierarchyTruth:
    """Abilities built the way the hierarchical spec assumes: vendor, trend, tier and small model and type terms."""
    rng = np.random.default_rng(21)
    design = hierarchy_design(chain_data, CHAIN_RELEASES)
    vendor = rng.normal(0.0, 4.0, len(design.vendors))[design.vendor_index]
    theta = vendor + 6.0 * design.release_years - 4.0 * design.small_tier + rng.normal(0.0, 1.5, len(chain_data.models))
    return HierarchyTruth(
        type_ability=theta[:, None] + rng.normal(0.0, 2.0, (len(chain_data.models), len(chain_data.types))),
        period_effect=rng.normal(0.0, 2.0, len(design.cells)),
        endpoint_effect=0.0,
        sigma_type=np.array([20.0, 25.0, 25.0]),
        kappa=np.exp(np.linspace(-0.2, 0.2, len(chain_data.models))),
    )


@pytest.fixture(scope="module")
def hierarchical_fit(chain_data: AbilityData, hierarchy_truth: HierarchyTruth):
    design = hierarchy_design(chain_data, CHAIN_RELEASES)
    scores = simulate_hierarchical_scores(chain_data, design, hierarchy_truth, np.random.default_rng(8))
    data = relabel_with_scores(chain_data, scores)
    return data, fit_ability(data, releases=CHAIN_RELEASES, seed=4, **FIT_SETTINGS)


@pytest.mark.slow
class TestHierarchicalRecovery:
    @pytest.mark.parametrize("seed", [0, 1])
    def test_small_hierarchy_passes_without_divergences_across_seeds(
        self, chain_data: AbilityData, hierarchy_truth: HierarchyTruth, seed: int
    ) -> None:
        design = hierarchy_design(chain_data, CHAIN_RELEASES)
        scores = simulate_hierarchical_scores(chain_data, design, hierarchy_truth, np.random.default_rng(8))
        data = relabel_with_scores(chain_data, scores)
        inference = fit_ability(data, releases=CHAIN_RELEASES, seed=seed, **FIT_SETTINGS)
        assert fit_diagnostics(inference)["passed"]

    def test_sampler_passes_the_strict_gate(self, hierarchical_fit) -> None:
        _, inference = hierarchical_fit
        assert fit_diagnostics(inference)["passed"]

    def test_headline_abilities_are_recovered(self, hierarchical_fit, hierarchy_truth: HierarchyTruth) -> None:
        data, inference = hierarchical_fit
        truth = hierarchy_truth.headline(data, CHAIN_TYPE_MIX)
        table = recovery_table(data, truth, inference, CHAIN_TYPE_MIX)
        half_width = (table["high_90"] - table["low_90"]) / 2
        assert table["covered"].mean() >= 0.75
        assert ((table["estimate"] - table["true_ability"]).abs() < 1.5 * half_width).all()

    def test_headline_is_the_type_mix_average_of_centered_type_abilities(self, hierarchical_fit) -> None:
        data, inference = hierarchical_fit
        by_type = type_ability_table(data, inference).pivot(index="model", columns="question_type", values="ability")
        weights = pd.Series(CHAIN_TYPE_MIX)
        headline = ability_table(data, inference, CHAIN_TYPE_MIX).set_index("model")["ability"]
        assert np.allclose(by_type.mean(axis=0), 0.0, atol=1e-9)
        assert np.allclose((by_type[weights.index] @ weights).loc[headline.index], headline)
        stacked = ability_draws(data, inference, CHAIN_TYPE_MIX)
        assert stacked.shape[1] == len(data.models)

    def test_spreads_are_reported_against_their_prior(self, hierarchical_fit) -> None:
        _, inference = hierarchical_fit
        spreads = spread_table(inference).set_index("spread")
        assert list(spreads.index) == ["vendor", "model", "type", "period"]
        assert (spreads["posterior_low_90"] < spreads["posterior_median"]).all()
        assert spreads["prior_median"].nunique() == 1

    def test_held_out_scoring_prefers_the_generating_spec(self, hierarchical_fit) -> None:
        data, _ = hierarchical_fit
        test = np.arange(len(data.question_keys)) % 4 == 0
        scores = pd.concat(
            [
                held_out_scores(data, test, spec=spec, seed=6, releases=CHAIN_RELEASES, **FIT_SETTINGS)
                for spec in (Spec.HIERARCHICAL, Spec.POOLED)
            ]
        )
        assert set(scores.groupby("spec").size()) == {int(test.sum())}
        assert np.isfinite(scores["elpd"]).all()

    def test_in_sample_question_likelihood_sums_to_the_fit_scale(self, hierarchical_fit) -> None:
        data, inference = hierarchical_fit
        log_likelihood = question_log_likelihood(data, inference)
        assert log_likelihood.shape[-1] == len(data.question_keys)
        assert np.isfinite(log_likelihood).all()


@pytest.mark.slow
class TestCalibrationGeneratorRecovery:
    def test_expected_scores_are_recovered_from_scored_forecasts(self, chain_data: AbilityData) -> None:
        rng = np.random.default_rng(11)
        truth = calibration_truth(
            sharpness=np.linspace(0.6, 1.8, len(CHAIN_MODELS)),
            noise_sd=np.linspace(0.9, 0.2, len(CHAIN_MODELS)),
            rng=rng,
        )
        table = calibration_recovery_replications(chain_data, truth, replications=8, seed=5, **POOLED_SETTINGS)
        coverage_by_replication = table.groupby("replicate")["covered"].mean()
        assert ttest_1samp(coverage_by_replication, 0.9, alternative="less").pvalue > 0.01


@pytest.mark.slow
class TestRawComparisons:
    def test_paired_means_use_shared_questions_only(self, recovered) -> None:
        data, _ = recovered
        table = paired_mean_differences(data, [("gpt-a", "claude-b")], np.random.default_rng(0)).iloc[0]
        wide = data.rows.pivot(index="forecast_key", columns="model", values="score")
        shared = (wide["gpt-a"] - wide["claude-b"]).dropna()
        assert table["shared_questions"] == len(shared) == QUESTIONS_PER_WINDOW
        assert table["raw_difference"] == pytest.approx(shared.mean())
        assert table["raw_low_90"] < table["raw_difference"] < table["raw_high_90"]

    def test_models_that_never_met_raise(self, recovered) -> None:
        data, _ = recovered
        with pytest.raises(ValueError, match=r".+"):
            paired_mean_differences(data, [("gpt-a", "grok-h")], np.random.default_rng(0))

    def test_orienting_puts_the_better_model_first_and_mirrors_the_intervals(self, recovered) -> None:
        data, inference = recovered
        pairs = pairwise_table(data, inference, all_pairs(data.models))
        oriented = orient_better_first(pairs)
        assert (oriented["difference"] >= 0).all()
        flipped = pairs["difference"] < 0
        assert flipped.any()
        swapped = oriented[flipped]
        assert (swapped["model_a"] == pairs.loc[flipped, "model_b"]).all()
        assert np.allclose(swapped["difference_low_90"], -pairs.loc[flipped, "difference_high_90"])
        assert np.allclose(swapped["prob_a_better"], 1 - pairs.loc[flipped, "prob_a_better"])
        assert (oriented["difference_low_90"] <= oriented["difference"]).all()
        assert (oriented["difference"] <= oriented["difference_high_90"]).all()

    def test_worst_rows_are_the_most_negative_deviations(self, recovered) -> None:
        data, _ = recovered
        rows = worst_rows(data, "gpt-a", 3)
        assert len(rows) == 3
        assert rows["deviation"].is_monotonic_increasing
        assert {"title", "prob_on_outcome", "score"} <= set(rows.columns)

    def test_probability_matrix_is_complementary(self, recovered) -> None:
        data, inference = recovered
        matrix = probability_matrix(data, inference, ["gpt-a", "grok-h", "gemini-c"])
        off_diagonal = matrix.to_numpy() + matrix.to_numpy().T
        np.fill_diagonal(off_diagonal, 1.0)
        assert np.allclose(off_diagonal, 1.0)
        assert matrix.to_numpy()[1, 0] > 0.95

    def test_type_weights_follow_rows_over_noise_variance(self, recovered) -> None:
        data, inference = recovered
        weights = type_weights(data, inference)
        assert weights["share_of_weight"].sum() == pytest.approx(1.0)
        assert weights["share_of_rows"].sum() == pytest.approx(1.0)
        noisiest = int(np.argmax(weights["noise_sd"].to_numpy()))
        assert weights["share_of_weight"].to_numpy()[noisiest] < weights["share_of_rows"].to_numpy()[noisiest]

    def test_recovery_replicates_refit_the_real_design(self, recovered) -> None:
        data, inference = recovered
        table = model_recovery_replications(data, inference, replications=1, seed=0, **FIT_SETTINGS)
        assert len(table) == len(data.models)
        assert table["covered"].mean() >= 0.75
        assert {"replicate", "max_r_hat", "min_ess_bulk"} <= set(table.columns)


class TestCachedResults:
    @pytest.mark.slow
    def test_a_saved_fit_is_loaded_not_refitted(self, recovered, tmp_path) -> None:
        data, inference = recovered
        path = tmp_path / "fit.nc"
        inference.to_netcdf(path)
        loaded = fit_or_load(data, path)
        assert np.allclose(loaded.posterior["theta"].values, inference.posterior["theta"].values)

    def test_a_table_is_computed_once(self, tmp_path) -> None:
        calls = []

        def compute() -> pd.DataFrame:
            calls.append(1)
            return pd.DataFrame({"value": [1.0, 2.0]})

        first = table_or_load(tmp_path / "table.parquet", compute)
        second = table_or_load(tmp_path / "table.parquet", compute)
        assert len(calls) == 1
        pd.testing.assert_frame_equal(first, second)


@pytest.mark.slow
class TestPlots:
    def test_every_figure_renders_from_fit_outputs(self, recovered) -> None:
        data, inference = recovered
        table = ability_table(data, inference)
        pairs = pairwise_table(data, inference, all_pairs(data.models)).assign(label=lambda f: f["model_a"])
        rng = np.random.default_rng(0)
        close = pairs[pairs["shared_questions"] > 0]
        raw = paired_mean_differences(data, list(zip(close["model_a"], close["model_b"], strict=True)), rng)
        recovery = recovery_table(data, np.zeros(len(data.models)), inference).assign(replicate=0)
        figures = [
            plots.ability_forest(table, title="ability"),
            plots.ability_forest(
                table,
                title="ability",
                highlight=table["model"][:2].tolist(),
                era_names={"early": "first half", "late": "second half"},
            ),
            plots.difference_forest(pairs, title="differences"),
            plots.probability_heatmap(probability_matrix(data, inference, list(data.models[:3])), title="heatmap"),
            plots.linking_graph(table, linking_table(data), title="graph"),
            plots.width_versus_link(pairs, title="width"),
            plots.model_versus_raw(close.merge(raw, on=["model_a", "model_b", "shared_questions"]), title="raw"),
            plots.recovery_scatter(recovery, title="recovery"),
            plots.predictive_intervals(
                posterior_predictive_table(data, inference, rng, draws=20), statistic="mean deviation", title="ppc"
            ),
        ]
        assert all(len(figure.axes) >= 1 for figure in figures)
        for figure in figures:
            plt.close(figure)

    def test_hierarchical_figures_render_and_export(self, hierarchical_fit, tmp_path) -> None:
        data, inference = hierarchical_fit
        released = {model: pd.Timestamp(release.released) for model, release in CHAIN_RELEASES.items()}
        table = ability_table(data, inference, CHAIN_TYPE_MIX).assign(released=lambda f: f["model"].map(released))
        trend = trend_curve(data, inference, [release.released for release in CHAIN_RELEASES.values()], CHAIN_RELEASES)
        by_type = type_ability_table(data, inference).assign(vendor=lambda f: f["model"].map(vendor_of))
        intervals = pd.DataFrame(
            {"label": ["a", "a", "b"], "group": ["x", "y", "x"], "estimate": [1.0, 2.0, 0.0], "low": [0.0, 1.0, -1.0]}
        ).assign(high=lambda f: f["estimate"] + 1)
        figures = [
            plots.ability_forest(table, title="ability", highlight=["gpt-a"]),
            plots.ability_by_release(table, trend, title="trend"),
            plots.type_ability_grid(by_type, title="types", type_names={t: t for t in data.types}),
            plots.grouped_intervals(intervals, title="groups", xlabel="points", groups=["x", "y"], caption="note"),
        ]
        plots.save_figure(figures[0], tmp_path, "forest")
        assert {path.name for path in tmp_path.iterdir()} == {"forest.svg", "forest.png"}
        for figure in figures:
            plt.close(figure)


class TestHierarchySensitivityOptions:
    @pytest.mark.parametrize(("trend", "columns"), [("linear", 1), ("quadratic", 2)])
    def test_polynomial_trend_extrapolates_in_the_fitted_basis(self, chain_data, trend, columns) -> None:
        design = hierarchy_design(chain_data, CHAIN_RELEASES, trend=trend)
        assert design.trend_basis.shape == (len(chain_data.models), columns)
        fitted = trend_basis_at(design, design.release_years)
        assert np.allclose(fitted, design.trend_basis)
        grid = np.linspace(design.release_years.min(), design.release_years.max(), 20)
        values = trend_basis_at(design, grid)
        assert np.allclose(np.diff(values, n=columns + 1, axis=0), 0.0)

    def test_reduced_knots_remain_a_natural_spline(self, chain_data) -> None:
        design = hierarchy_design(chain_data, CHAIN_RELEASES, knot_quantiles=(0.1, 0.5, 0.9))
        assert design.trend_basis.shape == (len(chain_data.models), 2)
        assert np.allclose(trend_basis_at(design, design.release_years), design.trend_basis)

    @pytest.mark.parametrize("options", [{"spread_prior_scale": 0.0}, {"type_spread_prior_scale": float("nan")}])
    def test_invalid_prior_scales_fail_before_sampling(self, chain_data, options) -> None:
        with pytest.raises(ValueError, match=r".+"):
            fit_ability(chain_data, releases=CHAIN_RELEASES, **options)

    def test_spread_prior_scaling_changes_generated_deviations(self) -> None:
        def sample(prior_sd):
            return handlers.trace(handlers.seed(_deviation, rng_seed=12)).get_trace("type", [4, 3], prior_sd)

        baseline = sample(5.0)
        wider = sample(10.0)
        assert np.allclose(wider["tau_type"]["value"], 2 * baseline["tau_type"]["value"])
        assert np.allclose(wider["type_z"]["value"], baseline["type_z"]["value"])

    def test_spread_reparameterization_preserves_the_half_normal_density(self) -> None:
        prior_sd = 7.0
        trace = handlers.trace(handlers.seed(_deviation, rng_seed=12)).get_trace("type", [4, 3], prior_sd)
        base = trace["tau_type_base"]
        scale = trace["tau_type"]["value"]
        log_jacobian = np.log(prior_sd) - np.logaddexp(0.0, -np.asarray(base["value"]))
        expected = dist.HalfNormal(prior_sd).log_prob(scale) + log_jacobian
        assert np.allclose(base["fn"].log_prob(base["value"]), expected)

    def test_spread_summary_uses_the_fitted_prior_scales(self) -> None:
        rng = np.random.default_rng(32)
        posterior = {f"tau_{name}": rng.uniform(0.1, 4.0, (2, 20)) for name in ("vendor", "model", "type", "period")}
        inference = az.from_dict({"posterior": posterior})
        inference.posterior.attrs.update(spread_prior_sd=2.5, type_spread_prior_sd=7.5)
        summary = spread_table(inference).set_index("spread")
        prior_columns = ["prior_low_90", "prior_median", "prior_high_90"]
        assert np.allclose(summary.loc["type", prior_columns], 3 * summary.loc["model", prior_columns])
        assert np.allclose(summary.loc["vendor", prior_columns], summary.loc["model", prior_columns])

    def test_normal_reparameterization_preserves_the_unit_normal_density(self) -> None:
        trace = handlers.trace(handlers.seed(_deviation, rng_seed=12)).get_trace("type", [4, 3], 10.0)
        base = trace["type_z_base"]
        normal = trace["type_z"]["value"]
        transform = base["fn"].transforms[0]
        log_jacobian = transform.log_abs_det_jacobian(normal, base["value"])
        expected = dist.Normal(0.0, 1.0).log_prob(normal)
        assert np.allclose(base["fn"].log_prob(base["value"]) + log_jacobian, expected)
