from __future__ import annotations

import math
from statistics import NormalDist

import arviz as az
import numpy as np
import pytest

from metaculus_bot.performance_analysis.paired_comparison import (
    Likelihood,
    PairedScoreRow,
    bayesian_bootstrap,
    build_model,
    compare_paired,
    fit_model,
    leave_one_cluster_out,
    prepare_paired_data,
    resolve_group_weights,
    sample_prior,
    sample_size_statement,
    summarize_fit,
)
from metaculus_bot.performance_analysis.posterior_summary import sampling_diagnostics


def rows_for(
    values: list[float], *, clusters: list[str] | None = None, members: list[str] | None = None
) -> list[PairedScoreRow]:
    clusters = clusters or [f"event-{index // 4}" for index in range(len(values))]
    return [
        PairedScoreRow(
            f"unit-{index}",
            clusters[index],
            ("binary", "discrete", "multiple_choice", "numeric")[index % 4],
            0,
            value,
            None if members is None else members[index],
        )
        for index, value in enumerate(values)
    ]


def test_prepare_indexes_units_clusters_groups_and_members() -> None:
    data = prepare_paired_data(
        [
            PairedScoreRow("u1", "event-b", "binary", 0, 1.0, "model-a"),
            PairedScoreRow("u1", "event-b", "binary", 1, 2.0, "model-a"),
            PairedScoreRow("u2", "event-a", "numeric", 0, 3.0, "model-b"),
        ]
    )
    assert data.units == ("u1", "u2")
    assert data.clusters == ("event-a", "event-b")
    assert data.groups == ("binary", "numeric")
    assert data.members == ("model-a", "model-b")
    assert data.unit_index.tolist() == [0, 0, 1]
    assert data.cluster_index.tolist() == [1, 1, 0]
    assert data.group_index.tolist() == [0, 0, 1]
    assert data.member_index is not None
    assert data.member_index.tolist() == [0, 0, 1]
    assert data.differences.tolist() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [PairedScoreRow("u", "e", "g", 0, float("nan"))],
        [PairedScoreRow("u", "e1", "g", 0, 1), PairedScoreRow("u", "e2", "g", 1, 1)],
        [PairedScoreRow("u", "e", "g1", 0, 1), PairedScoreRow("u", "e", "g2", 1, 1)],
        [PairedScoreRow("u", "e", "g", 0, 1), PairedScoreRow("u", "e", "g", 0, 2)],
        [PairedScoreRow("u1", "e", "g", 0, 1, "m"), PairedScoreRow("u2", "e", "g", 0, 1)],
    ],
)
def test_prepare_rejects_bad_rows(rows: list[PairedScoreRow]) -> None:
    with pytest.raises(ValueError, match=r".+"):
        prepare_paired_data(rows)


def test_prior_predictive_differences_are_believable() -> None:
    paired_rows = [
        PairedScoreRow(
            f"unit-{index // 2}",
            f"event-{index // 8}",
            ("binary", "discrete", "multiple_choice", "numeric")[index // 2 % 4],
            index % 2,
            0.0,
        )
        for index in range(58 * 2)
    ]
    data = prepare_paired_data(paired_rows)
    inference = sample_prior(data, likelihood="student_t", draws=2_000, seed=17)
    effect = inference.prior["effect"].values.ravel()
    differences = inference.prior_predictive["difference"].values.ravel()
    assert 0.03 < np.mean(np.abs(effect) > 10) < 0.07
    assert 5 < np.median(np.abs(differences)) < 20
    assert np.mean(np.abs(differences) > 100) < 0.02


class TestEventOffsetPrior:
    def test_event_scale_is_consistent_with_and_without_repeated_questions(self) -> None:
        repeated = [
            PairedScoreRow(f"unit-{index // 2}", f"event-{index // 4}", "binary", index % 2, 0.0) for index in range(40)
        ]
        single = [PairedScoreRow(f"unit-{index}", f"event-{index // 2}", "binary", 0, 0.0) for index in range(20)]
        with_questions = sample_prior(prepare_paired_data(repeated), likelihood="normal", draws=2_000, seed=24).prior
        events_only = sample_prior(prepare_paired_data(single), likelihood="normal", draws=2_000, seed=25).prior
        assert np.mean(events_only["cluster"].values ** 2) == pytest.approx(
            np.mean(with_questions["cluster"].values ** 2), rel=0.2
        )


@pytest.mark.slow
@pytest.mark.parametrize("likelihood", ["student_t", "normal"])
def test_recovers_a_planted_effect(likelihood: Likelihood) -> None:
    rng = np.random.default_rng(14)
    paired_rows = [
        PairedScoreRow(
            f"unit-{index // 2}",
            f"event-{index // 8}",
            ("binary", "discrete", "multiple_choice", "numeric")[index // 2 % 4],
            index % 2,
            float(value),
        )
        for index, value in enumerate(6 + rng.normal(0, 3, 40 * 2))
    ]
    data = prepare_paired_data(paired_rows)
    inference = fit_model(data, likelihood=likelihood, draws=300, tune=300, chains=2, seed=123)
    report = summarize_fit(data, inference, likelihood=likelihood, allow_diagnostics_warnings=True)
    assert report["effect"]["interval_90"][0] < 6 < report["effect"]["interval_90"][1]
    assert report["effect"]["p_above_zero"] > 0.95


@pytest.mark.slow
def test_a_null_effect_interval_contains_zero() -> None:
    rng = np.random.default_rng(15)
    paired_rows = [
        PairedScoreRow(
            f"unit-{index // 2}",
            f"event-{index // 8}",
            ("binary", "discrete", "multiple_choice", "numeric")[index // 2 % 4],
            index % 2,
            float(value),
        )
        for index, value in enumerate(rng.normal(0, 3, 40 * 2))
    ]
    data = prepare_paired_data(paired_rows)
    inference = fit_model(data, likelihood="student_t", draws=300, tune=300, chains=2, seed=124)
    report = summarize_fit(data, inference, likelihood="student_t", allow_diagnostics_warnings=True)
    assert report["effect"]["interval_90"][0] <= 0 <= report["effect"]["interval_90"][1]


@pytest.mark.slow
def test_the_normal_fit_follows_rare_large_reversals_more_than_student_t() -> None:
    rng = np.random.default_rng(16)
    values = [*rng.normal(0, 3, 40).tolist(), 80.0, 80.0, 80.0]
    result = compare_paired(rows_for(values), draws=300, tune=300, chains=2, seed=125, allow_diagnostics_warnings=True)
    assert result["normal"]["effect"]["mean"] > result["student_t"]["effect"]["mean"]
    assert result["fits_disagree"] is True
    assert [row["unit_id"] for row in result["influential_units"][:3]] == ["unit-40", "unit-41", "unit-42"]


@pytest.mark.slow
def test_member_offsets_are_estimated_when_rows_carry_members() -> None:
    paired_rows = [
        PairedScoreRow(
            f"unit-{index}",
            f"event-{index // 4}",
            ("binary", "discrete", "multiple_choice", "numeric")[index % 4],
            0,
            (2 if member == "model-a" else -2),
            member,
        )
        for index in range(30)
        for member in ("model-a", "model-b")
    ]
    data = prepare_paired_data(paired_rows)
    inference = fit_model(data, likelihood="normal", draws=300, tune=300, chains=2, seed=126)
    result = summarize_fit(data, inference, likelihood="normal", allow_diagnostics_warnings=True)
    assert set(result["members"]) == {"model-a", "model-b"}
    member_offset_sums = inference.posterior["member"].sum("member_level").values
    assert np.allclose(member_offset_sums, 0.0, atol=1e-8)
    assert abs(result["effect"]["mean"]) < 0.5
    assert result["members"]["model-a"]["mean"] > 1 > -1 > result["members"]["model-b"]["mean"]


@pytest.mark.slow
def test_a_single_member_reports_the_effect_as_its_member_summary() -> None:
    data = prepare_paired_data(rows_for([float(index % 5) for index in range(24)], members=["only"] * 24))
    inference = fit_model(data, likelihood="normal", draws=300, tune=300, chains=2, seed=126)
    result = summarize_fit(data, inference, likelihood="normal", allow_diagnostics_warnings=True)
    assert set(result["members"]) == {"only"}
    assert result["members"]["only"]["mean"] == pytest.approx(result["effect"]["mean"])
    assert "tau_member" not in result["scales"]


def test_bootstrap_resamples_events_not_questions() -> None:
    values = [0.0, 0.0, 10.0, 10.0, 0.0, 0.0]
    shared_events = [
        PairedScoreRow(f"unit-{index}", cluster, "binary", 0, value)
        for index, (cluster, value) in enumerate(zip(("a", "a", "b", "b", "c", "c"), values, strict=True))
    ]
    separate_events = [
        PairedScoreRow(f"unit-{index}", f"event-{index}", "binary", 0, value) for index, value in enumerate(values)
    ]
    shared = bayesian_bootstrap(shared_events, draws=5_000, seed=42)
    shared_again = bayesian_bootstrap(shared_events, draws=5_000, seed=42)
    separate = bayesian_bootstrap(separate_events, draws=5_000, seed=42)
    assert shared == shared_again
    assert np.std(shared["effect"]["draws"]) > np.std(separate["effect"]["draws"])


def test_bootstrap_probabilities_on_constant_data() -> None:
    result = bayesian_bootstrap(rows_for([3.0] * 20), draws=100, seed=42)
    assert result["effect"]["mean"] == 3.0
    assert result["effect"]["p_above_zero"] == 1.0
    assert result["effect"]["p_gain_above"]["2.0"] == 1.0
    assert result["effect"]["p_loss_above"]["2.0"] == 0.0


def test_leave_one_cluster_out_names_the_outlier_event() -> None:
    result = leave_one_cluster_out(rows_for([1.0, 2.0, 3.0, 20.0], clusters=["a", "b", "c", "outlier-event"]))
    assert result[0]["cluster"] == "outlier-event"


class TestMemberWeighting:
    def test_bootstrap_and_leave_one_out_weight_members_equally(self) -> None:
        rows = [
            PairedScoreRow("q1", "e1", "binary", 0, 10, "a"),
            PairedScoreRow("q2", "e2", "binary", 0, 10, "a"),
            PairedScoreRow("q1", "e1", "binary", 0, -15, "b"),
        ]
        bootstrap = bayesian_bootstrap(rows, draws=100, seed=42)
        assert bootstrap["effect"]["mean"] == pytest.approx(-2.5)
        assert bootstrap["effect"]["interval_90"] == pytest.approx([-2.5, -2.5])
        assert bootstrap["member_unit_counts"] == {"binary": {"a": 2, "b": 1}}
        by_cluster = {row["cluster"]: row for row in leave_one_cluster_out(rows)}
        assert by_cluster["e2"]["mean_without"] == pytest.approx(-2.5)
        assert by_cluster["e2"]["shift"] == pytest.approx(0)
        assert by_cluster["e1"]["mean_without"] == pytest.approx(10)
        assert by_cluster["e1"]["shift"] == pytest.approx(12.5)

    def test_type_mix_is_applied_after_member_averaging(self) -> None:
        rows = [
            PairedScoreRow("q1", "e1", "binary", 0, 10, "a"),
            PairedScoreRow("q2", "e2", "binary", 0, 10, "a"),
            PairedScoreRow("q1", "e1", "binary", 0, -10, "b"),
            PairedScoreRow("q3", "e1", "numeric", 0, 8, "a"),
            PairedScoreRow("q4", "e2", "numeric", 0, 8, "a"),
        ]
        weights = {"binary": 0.25, "numeric": 0.75}
        bootstrap = bayesian_bootstrap(rows, draws=100, seed=42, group_weights=weights)
        assert bootstrap["effect"]["mean"] == pytest.approx(6)
        by_cluster = {row["cluster"]: row for row in leave_one_cluster_out(rows, group_weights=weights)}
        assert by_cluster["e2"]["mean_without"] == pytest.approx(6)


def test_sample_size_arithmetic() -> None:
    result = sample_size_statement(
        tau_cluster_squared=16.0,
        tau_unit_squared=4.0,
        variance_within=36.0,
        mean_units_per_cluster=2.0,
    )
    assert result["required_units"] == 37
    assert result["mean_units_per_cluster"] == 2.0


def test_sample_size_averages_the_residual_over_the_models_on_each_question() -> None:
    one_model = sample_size_statement(
        tau_cluster_squared=4.0, tau_unit_squared=2.0, variance_within=300.0, mean_units_per_cluster=1.0
    )
    three_models = sample_size_statement(
        tau_cluster_squared=4.0,
        tau_unit_squared=2.0,
        variance_within=300.0,
        mean_units_per_cluster=1.0,
        members_per_unit=3.0,
    )
    z_squared = NormalDist().inv_cdf(0.95) ** 2
    assert one_model["required_units"] == math.ceil(z_squared * (6.0 + 300.0 / 2) / 4.0)
    assert three_models["required_units"] == math.ceil(z_squared * (6.0 + 300.0 / 6) / 4.0)
    assert three_models["members_per_unit"] == 3.0


@pytest.mark.filterwarnings("ignore:.*divide:RuntimeWarning")  # constant chains have zero within-chain variance
def test_failed_diagnostics_raise_unless_allowed() -> None:
    inference = az.from_dict(
        {
            "posterior": {"effect": np.array([[0.0] * 20, [10.0] * 20])},
            "sample_stats": {"diverging": np.zeros((2, 20), dtype=bool)},
        }
    )
    with pytest.raises(ValueError, match="diagnostics failed"):
        sampling_diagnostics(inference, allow_diagnostics_warnings=False)
    assert sampling_diagnostics(inference, allow_diagnostics_warnings=True)["passed"] is False


def test_student_t_degrees_of_freedom_never_fall_below_one() -> None:
    prior = sample_prior(
        prepare_paired_data(rows_for([0.0, 1.0, -1.0, 2.0])), likelihood="student_t", draws=2000, seed=3
    )
    assert float(prior.prior["nu"].min()) >= 1.0


@pytest.mark.slow
def test_student_t_fit_converges_when_many_differences_are_exactly_zero() -> None:
    # Many identical forecasts previously collapsed the Student-t scale toward zero.
    generator = np.random.default_rng(11)
    values = [0.0 if generator.random() < 0.35 else float(generator.standard_t(1.5) * 6.0) for _ in range(116)]
    rows = [
        PairedScoreRow(
            f"unit-{index // 2}", f"event-{index // 4}", ("binary", "numeric")[index // 2 % 2], index % 2, value
        )
        for index, value in enumerate(values)
    ]
    inference = fit_model(
        prepare_paired_data(rows), likelihood="student_t", draws=2000, tune=1000, chains=8, seed=20261125
    )
    diagnostics = sampling_diagnostics(inference, allow_diagnostics_warnings=False)
    assert diagnostics["min_ess_bulk"] > 2000
    assert diagnostics["max_r_hat"] < 1.004


class TestModelStructureFollowsReplication:
    """A random effect enters only where the data replicate it; otherwise it is the residual under another name."""

    @staticmethod
    def free_names(rows: list[PairedScoreRow]) -> set[str]:
        model = build_model(prepare_paired_data(rows), likelihood="normal")
        return set(model.named_vars)

    def test_one_row_per_question_has_no_question_offset(self) -> None:
        names = self.free_names(rows_for([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
        assert "tau_unit" not in names
        assert {"tau_cluster", "tau_group", "sigma", "effect"} <= names

    def test_repeated_draws_or_members_bring_the_question_offset_back(self) -> None:
        draws = [
            PairedScoreRow(f"u{index // 2}", f"e{index // 4}", "binary", index % 2, float(index)) for index in range(8)
        ]
        members = [
            PairedScoreRow(f"u{index // 2}", f"e{index // 4}", "binary", 1, float(index), ("a", "b")[index % 2])
            for index in range(8)
        ]
        assert "tau_unit" in self.free_names(draws)
        assert {"tau_unit", "tau_member"} <= self.free_names(members)

    def test_a_single_member_has_no_member_offset(self) -> None:
        rows = rows_for([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], members=["only"] * 8)
        names = self.free_names(rows)
        assert not {"tau_member", "member", "z_member"} & names

    def test_events_with_one_question_each_have_no_event_offset(self) -> None:
        names = self.free_names(rows_for([1.0, 2.0, 3.0, 4.0], clusters=["a", "b", "c", "d"]))
        assert "tau_cluster" not in names

    def test_a_single_type_has_no_type_offset(self) -> None:
        rows = [PairedScoreRow(f"u{index}", f"e{index // 2}", "binary", 1, float(index)) for index in range(6)]
        assert "tau_group" not in self.free_names(rows)

    def test_the_sample_size_statement_does_not_project_replicates_it_cannot_separate(self) -> None:
        single_row = sample_size_statement(
            tau_cluster_squared=4.0,
            tau_unit_squared=0.0,
            variance_within=36.0,
            mean_units_per_cluster=1.0,
            replicates_per_unit=1,
            within_separable=False,
        )
        assert single_row["replicates_per_unit"] == 1
        assert single_row["required_units"] == math.ceil(NormalDist().inv_cdf(0.95) ** 2 * 40.0 / 4.0)
        assert single_row["required_units_at_4_replicates"] is None


class TestStrictDiagnostics:
    @staticmethod
    def inference(*, diverging: int = 0, shift_one_chain: float = 0.0):
        rng = np.random.default_rng(5)
        effect = rng.normal(0, 1, (4, 1000))
        effect[0] += shift_one_chain
        flags = np.zeros((4, 1000), dtype=bool)
        flags.flat[:diverging] = True
        return az.from_dict({"posterior": {"effect": effect}, "sample_stats": {"diverging": flags}})

    def test_clean_chains_pass(self) -> None:
        assert sampling_diagnostics(self.inference(), allow_diagnostics_warnings=False)["passed"] is True

    def test_a_single_divergence_fails(self) -> None:
        with pytest.raises(ValueError, match="diagnostics failed"):
            sampling_diagnostics(self.inference(diverging=1), allow_diagnostics_warnings=False)

    def test_r_hat_just_under_the_old_limit_fails(self) -> None:
        inference = self.inference(shift_one_chain=0.3)
        r_hat = float(az.rhat(inference)["effect"])
        assert 1.005 < r_hat < 1.01
        with pytest.raises(ValueError, match="diagnostics failed"):
            sampling_diagnostics(inference, allow_diagnostics_warnings=False)

    def test_low_effective_sample_size_fails(self) -> None:
        sticky = np.repeat(np.random.default_rng(6).normal(0, 1, (4, 25)), 40, axis=1)
        inference = az.from_dict(
            {"posterior": {"effect": sticky}, "sample_stats": {"diverging": np.zeros((4, 1000), dtype=bool)}}
        )
        with pytest.raises(ValueError, match="diagnostics failed"):
            sampling_diagnostics(inference, allow_diagnostics_warnings=False)


@pytest.mark.slow
def test_one_row_per_question_with_heavy_tails_samples_cleanly() -> None:
    rng = np.random.default_rng(21)
    values = [*rng.standard_t(2, 52) * 8, 80.0, -70.0, 55.0, -60.0, 50.0, -45.0]
    clusters = [f"event-{index}" for index in range(52)] + ["event-0", "event-1", "event-2"] * 2
    result = compare_paired(rows_for(values, clusters=clusters), draws=2000, tune=1000, chains=8, seed=31)
    for likelihood in ("student_t", "normal"):
        assert result[likelihood]["diagnostics"]["min_ess_bulk"] > 2000
        assert result[likelihood]["diagnostics"]["max_r_hat"] < 1.004
    assert result["sample_size"]["replicates_per_unit"] == 1


def test_stratified_bootstrap_uses_sample_type_mix_and_custom_weights() -> None:
    rows = [
        *(PairedScoreRow(f"b{index}", f"eb{index}", "binary", 0, 10.0) for index in range(8)),
        PairedScoreRow("n0", "en0", "numeric", 0, 100.0),
        PairedScoreRow("n1", "en1", "numeric", 0, 100.0),
    ]
    sample = bayesian_bootstrap(rows, draws=20_000, seed=42)
    custom = bayesian_bootstrap(rows, draws=100, seed=42, group_weights={"binary": 0.25, "numeric": 0.75})
    assert sample["effect"]["mean"] == pytest.approx(28.0, abs=0.6)
    assert custom["effect"]["mean"] == pytest.approx(77.5, abs=0.1)


def test_weights_require_every_present_group_and_positive_values() -> None:
    rows = [PairedScoreRow("b", "eb", "binary", 0, 1.0), PairedScoreRow("n", "en", "numeric", 0, 2.0)]
    with pytest.raises(ValueError, match="numeric"):
        bayesian_bootstrap(rows, draws=10, seed=1, group_weights={"binary": 1.0})
    with pytest.raises(ValueError, match="positive"):
        bayesian_bootstrap(rows, draws=10, seed=1, group_weights={"binary": 1.0, "numeric": 0.0})
    assert resolve_group_weights(prepare_paired_data(rows), {"binary": 2.0, "numeric": 1.0, "unused": 20.0}) == {
        "binary": pytest.approx(2 / 3),
        "numeric": pytest.approx(1 / 3),
    }


def test_compare_records_resolved_default_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    generator = np.random.default_rng(34)
    inference = az.from_dict(
        {
            "posterior": {"effect": generator.normal(0, 1, (4, 1000)), "sigma": generator.lognormal(0, 0.1, (4, 1000))},
            "sample_stats": {"diverging": np.zeros((4, 1000), dtype=bool)},
        }
    )
    monkeypatch.setattr(
        "metaculus_bot.performance_analysis.paired_comparison.fit_model", lambda *args, **kwargs: inference
    )
    rows = [PairedScoreRow("a", "event-a", "binary", 0, 1.0), PairedScoreRow("b", "event-b", "binary", 0, 2.0)]
    result = compare_paired(rows, draws=10, tune=10, chains=1)
    assert result["group_weights"] == {"binary": 1.0}


def test_summarize_fit_reports_weighted_marginal_and_intercept() -> None:
    rows = [PairedScoreRow("b", "eb", "binary", 0, 1.0), PairedScoreRow("n", "en", "numeric", 0, 2.0)]
    data = prepare_paired_data(rows)
    inference = az.from_dict(
        {
            "posterior": {
                "effect": np.array([[1.0, 2.0, 3.0, 4.0]]),
                "group": np.array([[[2.0, 10.0], [4.0, 20.0], [6.0, 30.0], [8.0, 40.0]]]),
            },
            "sample_stats": {"diverging": np.zeros((1, 4), dtype=bool)},
        },
        coords={"group_level": list(data.groups)},
        dims={"group": ["group_level"]},
    )
    result = summarize_fit(
        data,
        inference,
        likelihood="normal",
        group_weights={"binary": 0.25, "numeric": 0.75},
        allow_diagnostics_warnings=True,
    )
    assert result["intercept"]["mean"] == pytest.approx(2.5)
    assert result["effect"]["mean"] == pytest.approx(22.5)
    assert result["groups"]["binary"]["mean"] == pytest.approx(7.5)
    assert result["members"] == {}
    assert "intercept" in result


@pytest.mark.slow
def test_type_marginal_normal_fit_matches_sample_mix_and_stratified_bootstrap() -> None:
    generator = np.random.default_rng(219)
    rows = [
        PairedScoreRow(f"binary-{index}", f"event-b-{index}", "binary", 0, float(value))
        for index, value in enumerate(10 + generator.normal(0, 2, 48))
    ] + [
        PairedScoreRow(f"numeric-{index}", f"event-n-{index}", "numeric", 0, float(value))
        for index, value in enumerate(40 + generator.normal(0, 2, 12))
    ]
    data = prepare_paired_data(rows)
    inference = fit_model(data, likelihood="normal", draws=300, tune=300, chains=2, seed=220)
    sample_mix = {"binary": 0.8, "numeric": 0.2}
    fit = summarize_fit(data, inference, likelihood="normal", group_weights=sample_mix, allow_diagnostics_warnings=True)
    bootstrap = bayesian_bootstrap(rows, draws=10_000, seed=220, group_weights=sample_mix)
    plain_sample_mean = float(np.mean([row.difference for row in rows]))
    assert fit["effect"]["mean"] == pytest.approx(plain_sample_mean, abs=2.0)
    assert np.std(fit["effect"]["draws"]) == pytest.approx(np.std(bootstrap["effect"]["draws"]), rel=0.6)
    custom = summarize_fit(
        data,
        inference,
        likelihood="normal",
        group_weights={"binary": 0.25, "numeric": 0.75},
        allow_diagnostics_warnings=True,
    )
    assert custom["effect"]["mean"] == pytest.approx(32.5, abs=3.0)
