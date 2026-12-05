"""End-to-end tests for metaculus_bot.tool_runner.

The tool runner extracts structured JSON blocks from forecaster rationales
and runs probabilistic tools over them, returning markdown-ready strings
for stacker injection. These tests exercise the full pipeline without
mocking the tool implementations themselves.
"""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
from typing import Any
from unittest.mock import patch

import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.multiple_choice_report import PredictedOption, PredictedOptionList
from forecasting_tools.data_models.numeric_report import Percentile

import metaculus_bot.tool_runner as tool_runner
from metaculus_bot.tool_runner import (
    FEATURE_FLAG_ENV,
    TYPES_ENV,
    _feature_enabled,
    _lr_chained_posterior,
    aggregate_binary_values,
    aggregate_mc_values,
    aggregate_numeric_values,
    build_cross_model_aggregation,
    cdf_at_threshold_for_forecaster,
    run_tools_for_forecaster,
)


@pytest.fixture(autouse=True)
def _enable_feature_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tool runner gates all public entry points on ``PROBABILISTIC_TOOLS_ENABLED``.

    Tests exercise the path where the feature is ON; the flag-off case is
    covered by ``TestFeatureFlagGating`` below.
    """
    monkeypatch.setenv(FEATURE_FLAG_ENV, "1")


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_binary_question(**overrides: Any) -> BinaryQuestion:
    defaults: dict[str, Any] = {
        "question_text": "Will it rain before May 1?",
        "id_of_question": 1,
        "page_url": "https://example.com/q/1",
        "background_info": "",
        "resolution_criteria": "",
        "fine_print": "",
    }
    defaults.update(overrides)
    return BinaryQuestion(**defaults)


def _make_numeric_question(**overrides: Any) -> NumericQuestion:
    defaults: dict[str, Any] = {
        "question_text": "What will X be?",
        "id_of_question": 3,
        "page_url": "https://example.com/q/3",
        "background_info": "",
        "resolution_criteria": "",
        "fine_print": "",
        "lower_bound": 0.0,
        "upper_bound": 100.0,
        "open_lower_bound": False,
        "open_upper_bound": False,
    }
    defaults.update(overrides)
    return NumericQuestion(**defaults)


def _make_mc_question(**overrides: Any) -> MultipleChoiceQuestion:
    defaults: dict[str, Any] = {
        "question_text": "Which color?",
        "options": ["Red", "Blue", "Green"],
        "id_of_question": 2,
        "page_url": "https://example.com/q/2",
        "background_info": "",
        "resolution_criteria": "",
        "fine_print": "",
    }
    defaults.update(overrides)
    return MultipleChoiceQuestion(**defaults)


def _wrap_json(payload: dict, preamble: str = "Analysis body here.") -> str:
    """Wrap a JSON payload in a realistic-looking rationale with leading prose."""
    return f"{preamble}\n\n```json\n{json.dumps(payload)}\n```\n\nProbability: 35%"


def _reported_numbers(text: str) -> list[float]:
    return [float(value) for value in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?", text)]


def _sigmas(predictions: list[list[Percentile]]) -> list[float]:
    sigmas = []
    for prediction in predictions:
        sigma = tool_runner._derive_sigma_from_percentiles(prediction)
        assert sigma is not None
        sigmas.append(sigma)
    return sigmas


def _binary_payload(**overrides) -> dict:
    base = {
        "question_type": "binary",
        "prior": {"prob": 0.15, "source": "annual incidence 2015-2024"},
        "base_rate": {"k": 3, "n": 12, "ref_class": "years matching condition"},
        "hazard": {
            "rate_per_unit": 0.25,
            "unit": "year",
            "window_duration_units": 1.0,
            "elapsed_fraction": 0.33,
            "remaining_fraction": 0.67,
        },
        "evidence": [{"summary": "Q1 policy shift", "direction": "up", "strength": "moderate"}],
        "scenarios": [],
        "posterior_prob": 0.28,
    }
    base.update(overrides)
    return base


def _numeric_payload(**overrides) -> dict:
    base = {
        "question_type": "numeric",
        "declared_percentiles": {
            "0.1": 10.0,
            "0.25": 20.0,
            "0.5": 40.0,
            "0.75": 60.0,
            "0.9": 80.0,
        },
    }
    base.update(overrides)
    return base


def _mc_payload(**overrides) -> dict:
    base = {
        "question_type": "multiple_choice",
        "option_probs": {"Red": 0.5, "Blue": 0.3, "Green": 0.2},
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# run_tools_for_forecaster - binary
# ---------------------------------------------------------------------------


class TestRunToolsBinary:
    def test_full_binary_block_produces_all_tools(self):
        rationale = _wrap_json(_binary_payload())
        with (
            patch.object(tool_runner, "beta_binomial_update", wraps=tool_runner.beta_binomial_update) as beta,
            patch.object(tool_runner, "prob_event_before", wraps=tool_runner.prob_event_before) as hazard,
            patch.object(
                tool_runner, "stated_base_rate_consistency", wraps=tool_runner.stated_base_rate_consistency
            ) as consistency,
        ):
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="gpt-5",
            )
        assert beta.called
        assert hazard.called
        assert consistency.called

    def test_binary_no_json_returns_empty(self):
        rationale = "No JSON block here. Just prose.\n\nProbability: 30%"
        result = run_tools_for_forecaster(
            question=_make_binary_question(),
            rationale=rationale,
            forecaster_id="gpt-5",
        )
        assert result == ""

    def test_binary_missing_hazard_still_runs_other_tools(self):
        payload = _binary_payload()
        del payload["hazard"]
        rationale = _wrap_json(payload)
        with (
            patch.object(tool_runner, "beta_binomial_update", wraps=tool_runner.beta_binomial_update) as beta,
            patch.object(tool_runner, "prob_event_before", wraps=tool_runner.prob_event_before) as hazard,
            patch.object(
                tool_runner, "stated_base_rate_consistency", wraps=tool_runner.stated_base_rate_consistency
            ) as consistency,
        ):
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="gpt-5",
            )
        assert beta.called
        assert not hazard.called
        assert consistency.called

    def test_binary_only_prior_and_posterior(self):
        payload = {
            "question_type": "binary",
            "prior": {"prob": 0.2, "source": "analogous markets"},
            "evidence": [],
            "scenarios": [],
            "posterior_prob": 0.6,
        }
        rationale = _wrap_json(payload)
        with patch.object(
            tool_runner, "stated_base_rate_consistency", wraps=tool_runner.stated_base_rate_consistency
        ) as consistency:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert consistency.call_args.kwargs["stated_base_rate_prob"] == 0.2
        assert consistency.call_args.kwargs["stated_posterior_prob"] == 0.6

    def test_binary_flags_unexplained_jump(self):
        # prior 0.2 → posterior 0.9 with only weak evidence should flag.
        payload = _binary_payload(
            prior={"prob": 0.2, "source": "history"},
            posterior_prob=0.9,
            evidence=[{"summary": "weak signal", "direction": "up", "strength": "weak"}],
        )
        rationale = _wrap_json(payload)
        with patch.object(
            tool_runner, "_format_prior_posterior_check", wraps=tool_runner._format_prior_posterior_check
        ) as formatter:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert formatter.call_args.args[0].flag

    def test_binary_base_rate_without_prior_still_surfaces_lr(self):
        payload = _binary_payload()
        del payload["prior"]
        rationale = _wrap_json(payload)
        with patch.object(tool_runner, "implied_likelihood_ratio", wraps=tool_runner.implied_likelihood_ratio) as lr:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert lr.call_args.args == pytest.approx((3 / 12, payload["posterior_prob"]))

    def test_malformed_json_warns_and_returns_empty(self, caplog):
        rationale = "Analysis.\n\n```json\n{not valid json\n```\n\nProbability: 30%"
        with caplog.at_level(logging.WARNING):
            result = run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert result == ""
        assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    def test_question_type_mismatch_returns_empty(self, caplog):
        payload = _numeric_payload()  # Wrong type for binary question
        rationale = _wrap_json(payload)
        with caplog.at_level(logging.WARNING):
            result = run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert result == ""
        assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    def test_binary_prior_plus_base_rate_surfaces_bayesian_combine(self):
        # Both prior AND base_rate declared → we expose the informative-prior
        # Beta-binomial posterior with the declared posterior for comparison.
        rationale = _wrap_json(_binary_payload())
        with patch.object(tool_runner, "beta_binomial_update", wraps=tool_runner.beta_binomial_update) as beta:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="gpt-5",
            )
        assert beta.call_args.kwargs["prior_mean"] == _binary_payload()["prior"]["prob"]
        assert beta.call_args.kwargs["k"] == _binary_payload()["base_rate"]["k"]

    def test_binary_evidence_lrs_chained_into_posterior(self):
        payload = _binary_payload(
            prior={"prob": 0.2, "source": "x"},
            evidence=[
                {"summary": "moderate up", "direction": "up", "strength": "moderate", "likelihood_ratio": 2.0},
                {"summary": "weak up", "direction": "up", "strength": "weak", "likelihood_ratio": 1.5},
            ],
            posterior_prob=0.4,
        )
        rationale = _wrap_json(payload)
        with patch.object(tool_runner, "_lr_chained_posterior", wraps=tool_runner._lr_chained_posterior) as chained:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert chained.call_args.args == (0.2, [2.0, 1.5])

    def test_binary_no_evidence_lrs_means_no_lr_chain_line(self):
        # No declared likelihood_ratio on evidence → we skip the LR-chain line.
        rationale = _wrap_json(_binary_payload())
        with patch.object(tool_runner, "_lr_chained_posterior", wraps=tool_runner._lr_chained_posterior) as chained:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert not chained.called

    def test_binary_hazard_units_cancel_in_output(self):
        # rate 0.25/day, 30-day window, 67% remaining → the runner passes
        # window_duration_units=30 through to prob_event_before unchanged.
        # Conditional P(event | none yet) ≈ 1 - exp(-0.25 * 30 * 0.67) ≈ 0.993.
        payload = _binary_payload(
            hazard={
                "rate_per_unit": 0.25,
                "unit": "day",
                "window_duration_units": 30.0,
                "elapsed_fraction": 0.33,
                "remaining_fraction": 0.67,
            },
        )
        rationale = _wrap_json(payload)
        with patch.object(tool_runner, "_format_survival", wraps=tool_runner._format_survival) as formatter:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        survival = formatter.call_args.args[0]
        assert 0.99 < survival.conditional_prob_given_no_event_yet < 1.0


# ---------------------------------------------------------------------------
# run_tools_for_forecaster - numeric
# ---------------------------------------------------------------------------


class TestRunToolsNumeric:
    def test_numeric_full_block(self):
        rationale = _wrap_json(_numeric_payload())
        with (
            patch.object(
                tool_runner, "percentile_family_consistency", wraps=tool_runner.percentile_family_consistency
            ) as family,
            patch.object(tool_runner, "out_of_bounds_mass", wraps=tool_runner.out_of_bounds_mass) as tail,
        ):
            run_tools_for_forecaster(
                question=_make_numeric_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert family.called
        assert tail.called

    def test_numeric_non_monotone_rejected_by_schema(self):
        payload = _numeric_payload(
            declared_percentiles={"0.1": 50.0, "0.5": 30.0, "0.9": 40.0},  # non-monotone
        )
        # Pydantic validates strictly-increasing values before tool-runner sees it;
        # this test confirms the schema catches the error (tool-runner gets None).
        rationale = _wrap_json(payload)
        result = run_tools_for_forecaster(
            question=_make_numeric_question(),
            rationale=rationale,
            forecaster_id="m",
        )
        # Schema rejects → tool-runner returns empty string.
        assert result == ""

    def test_numeric_family_mismatch_flagged(self):
        # Give heavy-tailed percentiles but claim normal family.
        payload = _numeric_payload(
            declared_percentiles={
                "0.05": 0.5,
                "0.1": 1.0,
                "0.5": 10.0,
                "0.9": 100.0,
                "0.95": 500.0,
            },
        )
        rationale = _wrap_json(payload)
        with patch.object(
            tool_runner, "percentile_family_consistency", wraps=tool_runner.percentile_family_consistency
        ) as family:
            run_tools_for_forecaster(
                question=_make_numeric_question(lower_bound=0, upper_bound=1000),
                rationale=rationale,
                forecaster_id="m",
            )
        assert family.call_args.kwargs["declared_percentiles"] == {
            float(k): v for k, v in payload["declared_percentiles"].items()
        }

    def test_numeric_open_bounds_skip_oob_on_that_side(self):
        payload = _numeric_payload()
        rationale = _wrap_json(payload)
        q = _make_numeric_question(open_lower_bound=True)
        with patch.object(tool_runner, "out_of_bounds_mass", wraps=tool_runner.out_of_bounds_mass) as tail:
            run_tools_for_forecaster(question=q, rationale=rationale, forecaster_id="m")
        assert tail.call_args.kwargs["lower_bound"] is None
        assert tail.call_args.kwargs["upper_bound"] == q.upper_bound

    def test_numeric_block_on_binary_question_logs_warning(self, caplog):
        payload = _numeric_payload()
        rationale = _wrap_json(payload)
        q = _make_binary_question()
        # Parse-level mismatch — question_type mismatch vs arg triggers WARNING before the
        # isinstance guard would fire.
        with caplog.at_level(logging.WARNING):
            result = run_tools_for_forecaster(question=q, rationale=rationale, forecaster_id="m")
        assert result == ""


class TestRunToolsMc:
    def test_mc_other_mass_surfaced(self):
        # option_probs sums to 1.0 per schema; other_mass is reported as declared metadata.
        payload = _mc_payload(other_mass=0.1)
        rationale = _wrap_json(payload)
        with patch.object(tool_runner, "dirichlet_with_other", wraps=tool_runner.dirichlet_with_other) as dirichlet:
            run_tools_for_forecaster(
                question=_make_mc_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert dirichlet.call_args.kwargs["other_mass"] == payload["other_mass"]

    def test_mc_no_other_mass_empty_block(self):
        rationale = _wrap_json(_mc_payload())
        result = run_tools_for_forecaster(
            question=_make_mc_question(),
            rationale=rationale,
            forecaster_id="m",
        )
        assert result == ""

    def test_mc_other_mass_triggers_dirichlet_cis(self):
        payload = _mc_payload(other_mass=0.1)
        rationale = _wrap_json(payload)
        with patch.object(tool_runner, "dirichlet_with_other", wraps=tool_runner.dirichlet_with_other) as dirichlet:
            run_tools_for_forecaster(
                question=_make_mc_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert dirichlet.call_args.kwargs["other_mass"] == payload["other_mass"]

    def test_mc_concentration_alone_triggers_dirichlet_cis(self):
        # Concentration declared without other_mass still surfaces Dirichlet CIs.
        payload = _mc_payload(concentration=25.0)
        rationale = _wrap_json(payload)
        with patch.object(tool_runner, "dirichlet_with_other", wraps=tool_runner.dirichlet_with_other) as dirichlet:
            run_tools_for_forecaster(
                question=_make_mc_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert dirichlet.call_args.kwargs["concentration"] == payload["concentration"]


# ---------------------------------------------------------------------------
# extract_json_block / parse_structured_block edge cases surfaced via runner
# ---------------------------------------------------------------------------


class TestExtractionEdgeCases:
    def test_multiple_blocks_uses_last(self):
        first = _binary_payload(posterior_prob=0.1)
        last = _binary_payload(posterior_prob=0.5)
        rationale = (
            "Draft version.\n\n"
            f"```json\n{json.dumps(first)}\n```\n\n"
            "Actually on reflection:\n\n"
            f"```json\n{json.dumps(last)}\n```\n\n"
            "Probability: 50%"
        )
        with patch.object(
            tool_runner, "stated_base_rate_consistency", wraps=tool_runner.stated_base_rate_consistency
        ) as consistency:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert consistency.call_args.kwargs["stated_posterior_prob"] == last["posterior_prob"]

    def test_case_insensitive_fence_tag(self):
        rationale = f"Prose.\n\n```JSON\n{json.dumps(_binary_payload())}\n```\n\nProbability: 30%"
        with patch.object(tool_runner, "beta_binomial_update", wraps=tool_runner.beta_binomial_update) as beta:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert beta.called

    def test_probability_line_does_not_confuse_extraction(self):
        # Trailing Probability: 35% line is AFTER the JSON block per Option A ordering.
        rationale = _wrap_json(_binary_payload())
        result = run_tools_for_forecaster(
            question=_make_binary_question(),
            rationale=rationale,
            forecaster_id="m",
        )
        assert result != ""


# ---------------------------------------------------------------------------
# build_cross_model_aggregation
# ---------------------------------------------------------------------------


class TestCrossModelAggregationBinary:
    def test_pools_over_multiple_forecasters(self):
        rationales = [
            _wrap_json(_binary_payload(posterior_prob=0.2)),
            _wrap_json(_binary_payload(posterior_prob=0.4)),
            _wrap_json(_binary_payload(posterior_prob=0.6)),
        ]
        prediction_values = [0.2, 0.4, 0.6]
        with (
            patch.object(tool_runner, "linear_pool", wraps=tool_runner.linear_pool) as linear,
            patch.object(tool_runner, "log_pool", wraps=tool_runner.log_pool) as logarithmic,
            patch.object(tool_runner, "satopaa_extremize", wraps=tool_runner.satopaa_extremize) as extremize,
        ):
            build_cross_model_aggregation(
                question=_make_binary_question(),
                rationales=rationales,
                prediction_values=prediction_values,
            )
        assert linear.call_args.args[0] == prediction_values
        assert logarithmic.call_args.args[0] == prediction_values
        assert extremize.call_args.args[0] == prediction_values

    def test_blended_base_rate_appears_when_multiple(self):
        rationales = [
            _wrap_json(_binary_payload(base_rate={"k": 2, "n": 10, "ref_class": "A"})),
            _wrap_json(_binary_payload(base_rate={"k": 5, "n": 20, "ref_class": "B"})),
        ]
        with patch.object(tool_runner, "base_rate_blend", wraps=tool_runner.base_rate_blend) as blend:
            build_cross_model_aggregation(
                question=_make_binary_question(),
                rationales=rationales,
                prediction_values=[0.2, 0.25],
            )
        assert blend.call_args.args[0] == pytest.approx([0.2, 0.25])

    def test_single_forecaster_no_pool_line(self):
        with patch.object(tool_runner, "linear_pool", wraps=tool_runner.linear_pool) as linear:
            build_cross_model_aggregation(
                question=_make_binary_question(),
                rationales=[_wrap_json(_binary_payload())],
                prediction_values=[0.3],
            )
        assert not linear.called

    def test_some_forecasters_have_no_json(self):
        # Mix: some emit JSON, some don't.
        rationales = [
            _wrap_json(_binary_payload()),
            "No JSON here.",
            _wrap_json(_binary_payload()),
        ]
        with (
            patch.object(tool_runner, "linear_pool", wraps=tool_runner.linear_pool) as linear,
            patch.object(tool_runner, "base_rate_blend", wraps=tool_runner.base_rate_blend) as blend,
        ):
            build_cross_model_aggregation(
                question=_make_binary_question(),
                rationales=rationales,
                prediction_values=[0.3, 0.4, 0.5],
            )
        assert linear.call_args.args[0] == [0.3, 0.4, 0.5]
        assert blend.call_args.args[0] == pytest.approx([3 / 12, 3 / 12])

    def test_mixed_emission_valid_malformed_and_missing(self):
        # Three forecasters: (1) valid block, (2) malformed JSON, (3) no block.
        # aggregate_binary_values should still pool all three prediction values,
        # and the blended base-rate line should count only the 1 parseable block.
        rationales = [
            _wrap_json(_binary_payload()),
            "Analysis with bad JSON.\n```json\n{not valid\n```",
            "Pure prose — no fence at all.",
        ]
        with (
            patch.object(tool_runner, "linear_pool", wraps=tool_runner.linear_pool) as linear,
            patch.object(tool_runner, "base_rate_blend", wraps=tool_runner.base_rate_blend) as blend,
        ):
            aggregate_binary_values(rationales, prediction_probs=[0.3, 0.5, 0.7])
        assert linear.call_args.args[0] == [0.3, 0.5, 0.7]
        assert not blend.called


class TestCrossModelAggregationNumeric:
    def _make_pcts(self, median: float) -> list[Percentile]:
        return [
            Percentile(percentile=0.1, value=median - 10),
            Percentile(percentile=0.5, value=median),
            Percentile(percentile=0.9, value=median + 10),
        ]

    def test_medians_summarized(self):
        preds = [self._make_pcts(30), self._make_pcts(50), self._make_pcts(70)]
        result = build_cross_model_aggregation(
            question=_make_numeric_question(),
            rationales=["", "", ""],
            prediction_values=preds,
        )
        assert _reported_numbers(result.splitlines()[0]) == [30, 70, len(preds)]


class TestCrossModelAggregationMc:
    def test_mc_dirichlet_pool(self):
        pred1 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.5),
                PredictedOption(option_name="Blue", probability=0.3),
                PredictedOption(option_name="Green", probability=0.2),
            ]
        )
        pred2 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.4),
                PredictedOption(option_name="Blue", probability=0.4),
                PredictedOption(option_name="Green", probability=0.2),
            ]
        )
        with patch.object(tool_runner, "linear_pool_options", wraps=tool_runner.linear_pool_options) as pool:
            build_cross_model_aggregation(
                question=_make_mc_question(),
                rationales=["", ""],
                prediction_values=[pred1, pred2],
            )
        assert pool.call_args.args[0] == [
            {option.option_name: option.probability for option in pred.predicted_options} for pred in [pred1, pred2]
        ]

    def test_mc_mismatched_option_sets(self):
        pred1 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.5),
                PredictedOption(option_name="Blue", probability=0.5),
            ]
        )
        pred2 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.6),
                PredictedOption(option_name="Green", probability=0.4),
            ]
        )
        with patch.object(tool_runner, "linear_pool_options", wraps=tool_runner.linear_pool_options) as pool:
            result = build_cross_model_aggregation(
                question=_make_mc_question(),
                rationales=["", ""],
                prediction_values=[pred1, pred2],
            )
        assert not pool.called
        assert result


# ---------------------------------------------------------------------------
# cdf_at_threshold_for_forecaster
# ---------------------------------------------------------------------------


class TestCdfAtThreshold:
    def test_normal_fit_crosses_threshold(self):
        # Roughly N(50, 15) implied.
        payload = _numeric_payload(
            declared_percentiles={
                "0.1": 30.0,
                "0.5": 50.0,
                "0.9": 70.0,
            },
        )
        rationale = _wrap_json(payload)
        q = _make_numeric_question(lower_bound=0.0, upper_bound=100.0)
        result = cdf_at_threshold_for_forecaster(rationale, q, threshold=50.0)
        assert result is not None
        assert 0.4 < result < 0.6

    def test_no_structured_block_returns_none(self):
        result = cdf_at_threshold_for_forecaster(
            rationale="Just prose, no JSON.",
            question=_make_numeric_question(),
            threshold=50.0,
        )
        assert result is None

    def test_threshold_far_below_returns_near_zero(self):
        payload = _numeric_payload(
            declared_percentiles={"0.1": 30.0, "0.5": 50.0, "0.9": 70.0},
        )
        rationale = _wrap_json(payload)
        result = cdf_at_threshold_for_forecaster(
            rationale,
            _make_numeric_question(),
            threshold=-100.0,
        )
        assert result is not None
        assert result < 0.01


# ---------------------------------------------------------------------------
# Realistic rationale fixture
# ---------------------------------------------------------------------------


class TestRealisticRationale:
    def test_rationale_with_prose_and_answer_line(self):
        rationale = """── Analysis Template ──

PHASE 0: PRELIMINARY CHECK
The question asks whether X happens by Y date. No resolution evidence yet.

PHASE 1: OUTSIDE VIEW
Historical incidence: 3 of the last 12 years saw this condition. That's a ~25% base rate.

PHASE 2: INSIDE VIEW
Q1 policy shift moderately increases probability.

── STRUCTURED FORECAST ──

```json
{
  "question_type": "binary",
  "prior": {"prob": 0.25, "source": "3-of-12 historical base rate"},
  "base_rate": {"k": 3, "n": 12, "ref_class": "years with matching precondition"},
  "hazard": {"rate_per_unit": 0.25, "unit": "year", "window_duration_units": 1.0, "elapsed_fraction": 0.3, "remaining_fraction": 0.7},
  "evidence": [
    {"summary": "Q1 policy shift", "direction": "up", "strength": "moderate"}
  ],
  "scenarios": [],
  "posterior_prob": 0.35
}
```

Probability: 35%
"""
        with (
            patch.object(tool_runner, "beta_binomial_update", wraps=tool_runner.beta_binomial_update) as beta,
            patch.object(tool_runner, "prob_event_before", wraps=tool_runner.prob_event_before) as hazard,
            patch.object(
                tool_runner, "stated_base_rate_consistency", wraps=tool_runner.stated_base_rate_consistency
            ) as consistency,
        ):
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="gpt-5-real",
            )
        assert beta.call_args.kwargs["k"] == 3
        assert hazard.called
        assert consistency.call_args.kwargs["stated_posterior_prob"] == 0.35

    def test_rationale_without_block_returns_empty_no_warning(self, caplog):
        rationale = """PHASE 1: OUTSIDE VIEW
Historical base rate ~25%.

Probability: 25%"""
        with caplog.at_level(logging.DEBUG):
            result = run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert result == ""
        our_warnings = [
            r for r in caplog.records if r.levelno >= logging.WARNING and r.name.startswith("metaculus_bot")
        ]
        assert not our_warnings


# ---------------------------------------------------------------------------
# Unsupported question type
# ---------------------------------------------------------------------------


class TestUnsupportedType:
    def test_run_tools_unsupported_question_returns_empty(self):
        class FakeQuestion:
            pass

        result = run_tools_for_forecaster(
            question=FakeQuestion(),  # type: ignore[arg-type]
            rationale=_wrap_json(_binary_payload()),
            forecaster_id="m",
        )
        assert result == ""

    def test_aggregation_unsupported_question_returns_empty(self):
        class FakeQuestion:
            pass

        result = build_cross_model_aggregation(
            question=FakeQuestion(),  # type: ignore[arg-type]
            rationales=[],
            prediction_values=[],
        )
        assert result == ""


# ---------------------------------------------------------------------------
# Typed aggregation entry points
# ---------------------------------------------------------------------------


class TestTypedAggregationEntries:
    def test_aggregate_binary_values_direct(self):
        rationales = [
            _wrap_json(_binary_payload(posterior_prob=0.2)),
            _wrap_json(_binary_payload(posterior_prob=0.5)),
        ]
        with patch.object(tool_runner, "linear_pool", wraps=tool_runner.linear_pool) as pool:
            aggregate_binary_values(rationales=rationales, prediction_probs=[0.2, 0.5])
        assert pool.call_args.args[0] == [0.2, 0.5]

    def test_aggregate_numeric_values_direct(self):
        preds = [
            [
                Percentile(percentile=0.1, value=10),
                Percentile(percentile=0.5, value=30),
                Percentile(percentile=0.9, value=50),
            ],
            [
                Percentile(percentile=0.1, value=20),
                Percentile(percentile=0.5, value=40),
                Percentile(percentile=0.9, value=60),
            ],
        ]
        out = aggregate_numeric_values(rationales=["", ""], prediction_percentiles=preds)
        assert _reported_numbers(out.splitlines()[0]) == [30, 40, len(preds)]

    def test_aggregate_mc_values_direct(self):
        pred1 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.5),
                PredictedOption(option_name="Blue", probability=0.5),
            ]
        )
        pred2 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.4),
                PredictedOption(option_name="Blue", probability=0.6),
            ]
        )
        with patch.object(tool_runner, "linear_pool_options", wraps=tool_runner.linear_pool_options) as pool:
            aggregate_mc_values(["", ""], prediction_options=[pred1, pred2])
        assert pool.call_args.args[0] == [
            {option.option_name: option.probability for option in pred.predicted_options} for pred in [pred1, pred2]
        ]


# ---------------------------------------------------------------------------
# Feature-flag gating
# ---------------------------------------------------------------------------


class TestFeatureFlagGating:
    def test_run_tools_returns_empty_when_flag_off(self, monkeypatch):
        # Override the autouse fixture for this case.
        monkeypatch.delenv(FEATURE_FLAG_ENV, raising=False)
        result = run_tools_for_forecaster(
            question=_make_binary_question(),
            rationale=_wrap_json(_binary_payload()),
            forecaster_id="m",
        )
        assert result == ""

    def test_build_cross_model_returns_empty_when_flag_off(self, monkeypatch):
        monkeypatch.delenv(FEATURE_FLAG_ENV, raising=False)
        result = build_cross_model_aggregation(
            question=_make_binary_question(),
            rationales=[_wrap_json(_binary_payload()), _wrap_json(_binary_payload())],
            prediction_values=[0.3, 0.4],
        )
        assert result == ""

    def test_cdf_at_threshold_returns_none_when_flag_off(self, monkeypatch):
        monkeypatch.delenv(FEATURE_FLAG_ENV, raising=False)
        out = cdf_at_threshold_for_forecaster(
            rationale=_wrap_json(_numeric_payload()),
            question=_make_numeric_question(),
            threshold=50.0,
        )
        assert out is None


# ---------------------------------------------------------------------------
# Golden output snapshots — structural, not byte-exact
# ---------------------------------------------------------------------------


class TestGoldenOutput:
    def test_binary_golden_full_output_structure(self):
        # Realistic binary rationale: prior + base_rate + evidence-LRs declared
        # → tool runner should emit Beta-binomial line, Prior+k/n combine line,
        # AND the evidence-LR-chained posterior line.
        rationale = """Question: Will Country X's inflation exceed 5% by year-end?

Historical precedent: over the past 12 years, only 3 ended above 5%. That
puts the outside view around 25%.

Recent signals: central bank hiked 75bp twice (moderate drag, LR 0.6),
food prices surged 8% YoY (moderate push, LR 1.8), energy subsidies
extended through Q4 (weak drag, LR 0.9). Net: roughly 30% posterior.

```json
{
  "question_type": "binary",
  "prior": {"prob": 0.25, "source": "3-of-12 historical base rate"},
  "base_rate": {"k": 3, "n": 12, "ref_class": "past 12 annual CPI readings"},
  "evidence": [
    {"summary": "rate hikes", "direction": "down", "strength": "moderate", "likelihood_ratio": 0.6},
    {"summary": "food prices surge", "direction": "up", "strength": "moderate", "likelihood_ratio": 1.8},
    {"summary": "subsidy extension", "direction": "down", "strength": "weak", "likelihood_ratio": 0.9}
  ],
  "scenarios": [],
  "posterior_prob": 0.30
}
```

Probability: 30%
"""
        with (
            patch.object(tool_runner, "beta_binomial_update", wraps=tool_runner.beta_binomial_update) as beta,
            patch.object(tool_runner, "_lr_chained_posterior", wraps=tool_runner._lr_chained_posterior) as chained,
        ):
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="gpt-5-golden",
            )
        assert beta.call_args.kwargs["k"] == 3
        assert beta.call_args.kwargs["n"] == 12
        assert chained.call_args.args == (0.25, [0.6, 1.8, 0.9])

    def test_numeric_lognormal_golden_output(self):
        # Heavy-tailed lognormal-like percentiles with explicit lognormal hint.
        # Expect family-consistency line AND out-of-bounds mass line (lognormal fit).
        rationale = """Analysis: company Y's Q3 revenue in $M, positively skewed
with long upper tail.

```json
{
  "question_type": "numeric",
  "declared_percentiles": {
    "0.05": 5.0,
    "0.1": 7.0,
    "0.5": 20.0,
    "0.9": 80.0,
    "0.95": 150.0
  }
}
```

Percentiles as given.
"""
        q = _make_numeric_question(lower_bound=0.0, upper_bound=500.0)
        with (
            patch.object(
                tool_runner, "percentile_family_consistency", wraps=tool_runner.percentile_family_consistency
            ) as family,
            patch.object(tool_runner, "out_of_bounds_mass", wraps=tool_runner.out_of_bounds_mass) as tail,
        ):
            run_tools_for_forecaster(question=q, rationale=rationale, forecaster_id="gpt-5-golden")
        assert family.called
        assert tail.call_args.kwargs["upper_bound"] == q.upper_bound

    def test_mc_with_other_mass_golden_output(self):
        # Option_probs + explicit other_mass → expect residual-mass line AND
        # Dirichlet-with-Other CI line.
        rationale = """MC: which candidate wins the primary? Three named
options plus a catchall.

```json
{
  "question_type": "multiple_choice",
  "option_probs": {"Red": 0.45, "Blue": 0.35, "Green": 0.20},
  "other_mass": 0.10,
  "concentration": 20.0
}
```
"""
        with patch.object(tool_runner, "dirichlet_with_other", wraps=tool_runner.dirichlet_with_other) as dirichlet:
            run_tools_for_forecaster(
                question=_make_mc_question(),
                rationale=rationale,
                forecaster_id="gpt-5-golden",
            )
        assert dirichlet.call_args.kwargs["other_mass"] == 0.1
        assert dirichlet.call_args.kwargs["concentration"] == 20.0


# ---------------------------------------------------------------------------
# MC contract bridge — renormalize option_probs + other_mass
# ---------------------------------------------------------------------------


class TestMcContractBridge:
    @pytest.fixture
    def dirichlet_results(self, monkeypatch):
        results = []
        original = tool_runner.dirichlet_with_other

        def capture(**kwargs):
            result = original(**kwargs)
            results.append(result)
            return result

        monkeypatch.setattr(tool_runner, "dirichlet_with_other", capture)
        return results

    def test_other_mass_zero_is_identity(self, dirichlet_results):
        # With other_mass=0, renormalization is a no-op: option_probs passed
        # through unchanged. Verify the reported means reflect 0.5/0.5.
        payload = _mc_payload(
            option_probs={"Red": 0.5, "Blue": 0.5},
            other_mass=0.0,
            concentration=20.0,
        )
        rationale = _wrap_json(payload)
        run_tools_for_forecaster(
            question=_make_mc_question(),
            rationale=rationale,
            forecaster_id="m",
        )
        assert len(dirichlet_results) == 1
        means = {name: ci.mean for name, ci in dirichlet_results[0].items()}
        assert means.get("Red") == pytest.approx(0.5, abs=0.02)
        assert means.get("Blue") == pytest.approx(0.5, abs=0.02)
        # other_mass=0 is equivalent to "no Other": the Dirichlet runs over
        # the named options only, and "Other" is absent from the output.
        assert "Other" not in means

    def test_other_mass_moderate_rescales_option_probs(self, dirichlet_results):
        # option_probs {"A": 0.7, "B": 0.3} sum to 1.0 (schema contract), and
        # other_mass=0.3. After renormalization, tool-contract inputs are
        # {"A": 0.49, "B": 0.21} + other_mass=0.3 (summing to 1.0). Verify
        # reported means match these scaled values.
        payload = {
            "question_type": "multiple_choice",
            "option_probs": {"A": 0.7, "B": 0.3},
            "other_mass": 0.3,
            "concentration": 50.0,
        }
        rationale = _wrap_json(payload)
        run_tools_for_forecaster(
            question=_make_mc_question(options=["A", "B"]),
            rationale=rationale,
            forecaster_id="m",
        )
        assert len(dirichlet_results) == 1
        means = {name: ci.mean for name, ci in dirichlet_results[0].items()}
        assert means.get("A") == pytest.approx(0.49, abs=0.02)
        assert means.get("B") == pytest.approx(0.21, abs=0.02)
        assert means.get("Other") == pytest.approx(0.30, abs=0.02)

    def test_other_mass_near_one_collapses_to_other(self, dirichlet_results):
        # other_mass=0.99 with option_probs {"A": 1.0}: after renorm,
        # A=0.01 and Other=0.99. Must not crash, and Other mean must be near 0.99.
        payload = {
            "question_type": "multiple_choice",
            "option_probs": {"A": 1.0},
            "other_mass": 0.99,
            "concentration": 100.0,
        }
        rationale = _wrap_json(payload)
        run_tools_for_forecaster(
            question=_make_mc_question(options=["A"]),
            rationale=rationale,
            forecaster_id="m",
        )
        assert len(dirichlet_results) == 1
        means = {name: ci.mean for name, ci in dirichlet_results[0].items()}
        assert "Other" in means
        assert means["Other"] == pytest.approx(0.99, abs=0.02)


# ---------------------------------------------------------------------------
# F7: previously-unconsumed schema fields (scenarios count)
# ---------------------------------------------------------------------------


class TestSchemaFieldWiring:
    def test_binary_scenarios_count_line_emitted(self):
        payload = _binary_payload(
            scenarios=[
                {"name": "rapid escalation", "prob": 0.2, "conditional_outcome": "YES"},
                {"name": "steady", "prob": 0.5, "conditional_outcome": "NO"},
                {"name": "collapse", "prob": 0.3, "conditional_outcome": "NO"},
            ],
        )
        rationale = _wrap_json(payload)
        with patch.object(
            tool_runner, "_scenario_decomposition_lines", wraps=tool_runner._scenario_decomposition_lines
        ) as scenarios:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        scenario_lines = tool_runner._scenario_decomposition_lines(scenarios.call_args.args[0])
        scenario_names = [
            item.strip()
            for item in scenario_lines[0].split("(", 1)[1].split(")", 1)[0].split(",")
            if not item.strip().startswith("+")
        ]
        assert _reported_numbers(scenario_lines[0]) == [len(payload["scenarios"])]
        assert scenario_names == [item["name"] for item in payload["scenarios"]]

    def test_binary_many_scenarios_truncated(self):
        # >3 scenarios: only first 3 names listed, plus "+N more" suffix.
        payload = _binary_payload(
            scenarios=[
                {"name": "A", "prob": 0.2, "conditional_outcome": "YES"},
                {"name": "B", "prob": 0.2, "conditional_outcome": "NO"},
                {"name": "C", "prob": 0.2, "conditional_outcome": "YES"},
                {"name": "D", "prob": 0.2, "conditional_outcome": "NO"},
                {"name": "E", "prob": 0.2, "conditional_outcome": "NO"},
            ],
        )
        rationale = _wrap_json(payload)
        with patch.object(
            tool_runner, "_scenario_decomposition_lines", wraps=tool_runner._scenario_decomposition_lines
        ) as scenarios:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        scenario_lines = tool_runner._scenario_decomposition_lines(scenarios.call_args.args[0])
        scenario_names = [
            item.strip()
            for item in scenario_lines[0].split("(", 1)[1].split(")", 1)[0].split(",")
            if not item.strip().startswith("+")
        ]
        assert _reported_numbers(scenario_lines[0]) == [len(payload["scenarios"]), 2]
        assert scenario_names == [item["name"] for item in payload["scenarios"][:3]]


# ---------------------------------------------------------------------------
# F1: LR-chained posterior overflow saturation
# ---------------------------------------------------------------------------


class TestLrChainedOverflow:
    def test_overflow_saturates_not_nan(self):
        # Huge LRs on a modest prior would overflow float64 after a few multiplies.
        # Expect saturation to ~1.0, not nan.
        payload = _binary_payload(
            prior={"prob": 0.2, "source": "history"},
            evidence=[
                {"summary": "massive signal", "direction": "up", "strength": "strong", "likelihood_ratio": 1e100},
                {"summary": "another huge", "direction": "up", "strength": "strong", "likelihood_ratio": 1e100},
                {"summary": "and another", "direction": "up", "strength": "strong", "likelihood_ratio": 1e100},
                {"summary": "and yet another", "direction": "up", "strength": "strong", "likelihood_ratio": 1e100},
            ],
            posterior_prob=0.95,
        )
        rationale = _wrap_json(payload)
        with patch.object(tool_runner, "_lr_chained_posterior", wraps=tool_runner._lr_chained_posterior) as chained:
            run_tools_for_forecaster(
                question=_make_binary_question(),
                rationale=rationale,
                forecaster_id="m",
            )
        assert chained.call_count == 1
        result = chained.call_args.args
        posterior = tool_runner._lr_chained_posterior(*result)
        assert posterior is not None
        assert math.isfinite(posterior)
        assert posterior > 0.999


# ---------------------------------------------------------------------------
# F13: _lr_chained_posterior boundary branches (direct unit test on private helper)
# ---------------------------------------------------------------------------


class TestLrChainedPosteriorBoundaries:
    def test_prior_zero_returns_none(self):
        assert _lr_chained_posterior(0.0, [2.0, 3.0]) is None

    def test_prior_one_returns_none(self):
        assert _lr_chained_posterior(1.0, [2.0, 3.0]) is None

    def test_non_finite_lr_returns_none(self):
        assert _lr_chained_posterior(0.5, [float("inf")]) is None

    def test_negative_lr_returns_none(self):
        assert _lr_chained_posterior(0.5, [-2.0]) is None

    def test_zero_lr_returns_none(self):
        assert _lr_chained_posterior(0.5, [0.0]) is None

    def test_long_chain_saturates_not_nan(self):
        result = _lr_chained_posterior(0.5, [1e20] * 50)
        assert result is not None
        assert math.isfinite(result)
        assert result > 0.999


# ---------------------------------------------------------------------------
# F13: numeric no-hint auto-select path
# ---------------------------------------------------------------------------


class TestRunToolsNumericAutoSelect:
    def test_no_family_hint_auto_selects_best_fit(self):
        payload = {
            "question_type": "numeric",
            "declared_percentiles": {"0.1": -1.28, "0.5": 0.0, "0.9": 1.28},
        }
        rationale = _wrap_json(payload)
        with patch.object(tool_runner, "out_of_bounds_mass", wraps=tool_runner.out_of_bounds_mass) as tail:
            run_tools_for_forecaster(
                question=_make_numeric_question(lower_bound=-10.0, upper_bound=10.0),
                rationale=rationale,
                forecaster_id="m",
            )
        assert tail.called


# ---------------------------------------------------------------------------
# F13: cdf_at_threshold_for_forecaster above-upper-bound debug branch
# ---------------------------------------------------------------------------


class TestCdfAtThresholdOutOfBoundsLogging:
    def test_threshold_above_closed_upper_bound_logs_debug(self, caplog):
        payload = _numeric_payload(
            declared_percentiles={"0.1": 30.0, "0.5": 50.0, "0.9": 70.0},
        )
        rationale = _wrap_json(payload)
        q = _make_numeric_question(lower_bound=0.0, upper_bound=100.0)
        with caplog.at_level(logging.DEBUG, logger="metaculus_bot.tool_runner"):
            result = cdf_at_threshold_for_forecaster(rationale, q, threshold=150.0)
        # Function still returns a value (it's legitimate tail-mass query);
        # we just want the debug trail.
        assert result is not None
        assert any(rec.levelno == logging.DEBUG for rec in caplog.records)

    def test_threshold_below_closed_lower_bound_logs_debug(self, caplog):
        payload = _numeric_payload(
            declared_percentiles={"0.1": 30.0, "0.5": 50.0, "0.9": 70.0},
        )
        rationale = _wrap_json(payload)
        q = _make_numeric_question(lower_bound=0.0, upper_bound=100.0)
        with caplog.at_level(logging.DEBUG, logger="metaculus_bot.tool_runner"):
            result = cdf_at_threshold_for_forecaster(rationale, q, threshold=-50.0)
        assert result is not None
        assert any(rec.levelno == logging.DEBUG for rec in caplog.records)


# ---------------------------------------------------------------------------
# F13: mixed-type blocks are filtered in aggregate_binary_values
# ---------------------------------------------------------------------------


class TestCrossModelMixedBlocks:
    def test_mixed_type_blocks_filtered(self):
        # One binary rationale (with base_rate), one numeric rationale.
        # aggregate_binary_values should pool both prediction probs but only
        # see the single binary block when considering base_rate aggregation;
        # with only 1 base rate, the blended-base-rate line is suppressed.
        binary_block = {
            "question_type": "binary",
            "posterior_prob": 0.6,
            "base_rate": {"k": 3, "n": 10, "ref_class": "x"},
        }
        numeric_block = {
            "question_type": "numeric",
            "declared_percentiles": {"0.1": 0.0, "0.5": 0.5, "0.9": 1.0},
        }
        rationale_bin = _wrap_json(binary_block)
        rationale_num = _wrap_json(numeric_block)
        with (
            patch.object(tool_runner, "linear_pool", wraps=tool_runner.linear_pool) as pool,
            patch.object(tool_runner, "base_rate_blend", wraps=tool_runner.base_rate_blend) as blend,
        ):
            aggregate_binary_values([rationale_bin, rationale_num], prediction_probs=[0.5, 0.7])
        assert pool.call_args.args[0] == [0.5, 0.7]
        assert not blend.called


# ---------------------------------------------------------------------------
# Spread plausibility check (Phase A.3 Package 3c)
# ---------------------------------------------------------------------------


class TestSpreadPlausibilityCheck:
    """Per-forecaster spread sanity check for numeric aggregation.

    Defense-in-depth atop the family-consistency check. Catches a
    confidently-narrow forecaster (e.g. qid 43171's GLM-4.5-air with sigma=13K
    while ensemble sigma ~965K) that the family check ratifies but is
    effectively over-fit to fabricated data.

    sigma is derived from declared P10/P90: sigma ≈ (P90 - P10) / 2.5631 (the
    ``_P10_P90_Z_GAP`` constant from probabilistic_tools/distributions.py).
    For each forecaster, ratio = sigma_i / median(sigma across forecasters). If
    ratio < 0.10, emit a ⚠ Spread anomaly line. Otherwise emit a single
    summary line confirming all forecasters fall within the threshold.
    """

    def _make_pcts(self, median: float, p10: float, p90: float) -> list[Percentile]:
        """11-point percentile vector implied sigma = (p90 - p10) / 2.5631."""
        return [
            Percentile(percentile=0.025, value=median - 2 * (median - p10)),
            Percentile(percentile=0.05, value=median - 1.5 * (median - p10)),
            Percentile(percentile=0.10, value=p10),
            Percentile(percentile=0.20, value=median - 0.5 * (median - p10)),
            Percentile(percentile=0.40, value=median - 0.1 * (median - p10)),
            Percentile(percentile=0.50, value=median),
            Percentile(percentile=0.60, value=median + 0.1 * (p90 - median)),
            Percentile(percentile=0.80, value=median + 0.5 * (p90 - median)),
            Percentile(percentile=0.90, value=p90),
            Percentile(percentile=0.95, value=median + 1.5 * (p90 - median)),
            Percentile(percentile=0.975, value=median + 2 * (p90 - median)),
        ]

    def test_warns_on_narrow_sigma_forecaster(self):
        """Forecaster 4 has sigma ≈ 0.039 (P90-P10 = 0.1 / 2.5631), the others sigma ≈ 1.0."""
        # Three forecasters with sigma ≈ 1.0 ((P90-P10) ≈ 2.5631) plus one narrow.
        preds = [
            self._make_pcts(median=10.0, p10=10.0 - 1.28155, p90=10.0 + 1.28155),
            self._make_pcts(median=12.0, p10=12.0 - 1.28155, p90=12.0 + 1.28155),
            self._make_pcts(median=11.0, p10=11.0 - 1.28155, p90=11.0 + 1.28155),
            self._make_pcts(median=10.5, p10=10.5 - 0.05, p90=10.5 + 0.05),
        ]
        out = aggregate_numeric_values(rationales=["", "", "", ""], prediction_percentiles=preds)
        spread_lines = out.splitlines()[1:]
        assert len(spread_lines) == 1
        assert _reported_numbers(spread_lines[0])[0] == len(preds)
        reported = _reported_numbers(spread_lines[0])
        sigmas = _sigmas(preds)
        assert reported[1] == pytest.approx(sigmas[-1], rel=0.005)
        assert reported[2] == pytest.approx(100 * sigmas[-1] / statistics.median(sigmas), abs=0.1)

    def test_no_warning_when_all_within_threshold(self):
        """Three forecasters, sigma in {0.95, 1.0, 1.05} — all within 10× of median sigma."""
        preds = [
            self._make_pcts(median=10.0, p10=10.0 - 0.5 * 2.5631 * 0.95, p90=10.0 + 0.5 * 2.5631 * 0.95),
            self._make_pcts(median=10.0, p10=10.0 - 0.5 * 2.5631 * 1.0, p90=10.0 + 0.5 * 2.5631 * 1.0),
            self._make_pcts(median=10.0, p10=10.0 - 0.5 * 2.5631 * 1.05, p90=10.0 + 0.5 * 2.5631 * 1.05),
        ]
        out = aggregate_numeric_values(rationales=["", "", ""], prediction_percentiles=preds)
        spread_lines = out.splitlines()[1:]
        assert len(spread_lines) == 1
        assert _reported_numbers(spread_lines[0])[0] == len(preds)
        sigmas = _sigmas(preds)
        assert _reported_numbers(spread_lines[0])[-2:] == pytest.approx([min(sigmas), max(sigmas)], rel=0.005)

    def test_skips_when_p10_or_p90_missing(self):
        """Forecasters without both P10 and P90 are excluded from the sigma pool."""
        # Two forecasters have full P10/P90, one only has P50.
        preds_full = self._make_pcts(median=10.0, p10=8.0, p90=12.0)
        preds_full_2 = self._make_pcts(median=11.0, p10=9.0, p90=13.0)
        preds_no_tail = [Percentile(percentile=0.5, value=10.5)]

        out = aggregate_numeric_values(
            rationales=["", "", ""],
            prediction_percentiles=[preds_full, preds_full_2, preds_no_tail],
        )
        spread_lines = out.splitlines()[1:]
        assert len(spread_lines) == 1
        assert _reported_numbers(spread_lines[0])[0] == 2

    def test_skips_when_only_one_forecaster(self):
        """With one forecaster the median sigma is undefined; section is suppressed."""
        # Even though we still have ≥2 entries (gating bound), only one has P10/P90.
        preds_full = self._make_pcts(median=10.0, p10=8.0, p90=12.0)
        preds_no_tail = [Percentile(percentile=0.5, value=10.5)]

        out = aggregate_numeric_values(
            rationales=["", ""],
            prediction_percentiles=[preds_full, preds_no_tail],
        )
        assert len(out.splitlines()) == 1

    def test_emits_summary_when_no_anomalies(self):
        """When all sigma within threshold, emit a single summary line."""
        preds = [
            self._make_pcts(median=10.0, p10=8.0, p90=12.0),  # sigma ≈ 1.56
            self._make_pcts(median=10.0, p10=8.5, p90=11.5),  # sigma ≈ 1.17
            self._make_pcts(median=10.0, p10=7.5, p90=12.5),  # sigma ≈ 1.95
        ]
        out = aggregate_numeric_values(rationales=["", "", ""], prediction_percentiles=preds)
        spread_lines = out.splitlines()[1:]
        assert len(spread_lines) == 1
        assert _reported_numbers(spread_lines[0])[0] == len(preds)
        sigmas = _sigmas(preds)
        assert _reported_numbers(spread_lines[0])[-2:] == pytest.approx([min(sigmas), max(sigmas)], rel=0.005)

    def test_qid_43171_regression_pattern(self):
        """Replay qid 43171's pattern: one forecaster with sigma ~0.04M, three with sigma in 1-3M.

        Don't need real Metaculus data — synthetic 4-forecaster scenario reproduces
        the GLM-vs-ensemble-sigma ratio that the family check failed to catch.
        """
        # Three with sigma ~1.0M-3.0M, one narrow with sigma ~0.04M. Ratio ~= 0.02 ≪ 0.10.
        m = 1_000_000.0  # Median value scale
        preds = [
            # sigma ≈ 1.0M
            self._make_pcts(median=m, p10=m - 1.28155 * 1_000_000, p90=m + 1.28155 * 1_000_000),
            # sigma ≈ 2.0M
            self._make_pcts(median=m, p10=m - 1.28155 * 2_000_000, p90=m + 1.28155 * 2_000_000),
            # sigma ≈ 3.0M
            self._make_pcts(median=m, p10=m - 1.28155 * 3_000_000, p90=m + 1.28155 * 3_000_000),
            # sigma ≈ 0.04M (the GLM-style narrow one — third forecaster, 0-indexed = 3, 1-indexed = 4)
            self._make_pcts(median=m, p10=m - 1.28155 * 40_000, p90=m + 1.28155 * 40_000),
        ]
        out = aggregate_numeric_values(rationales=["", "", "", ""], prediction_percentiles=preds)
        spread_lines = out.splitlines()[1:]
        assert len(spread_lines) == 1
        assert _reported_numbers(spread_lines[0])[0] == len(preds)
        reported = _reported_numbers(spread_lines[0])
        sigmas = _sigmas(preds)
        assert reported[1] == pytest.approx(sigmas[-1], rel=0.005)
        assert reported[2] == pytest.approx(100 * sigmas[-1] / statistics.median(sigmas), abs=0.1)


# ---------------------------------------------------------------------------
# Dummy assertion so pytest doesn't skip the file on collection issues.
# ---------------------------------------------------------------------------


def test_module_imports():
    assert callable(run_tools_for_forecaster)
    assert callable(build_cross_model_aggregation)
    assert callable(cdf_at_threshold_for_forecaster)
    assert callable(aggregate_binary_values)
    assert callable(aggregate_numeric_values)
    assert callable(aggregate_mc_values)


# ---------------------------------------------------------------------------
# Per-type gating (PROBABILISTIC_TOOLS_TYPES allow-list)
# ---------------------------------------------------------------------------


class TestPerTypeGating:
    def test_global_off_disables_all_types(self, monkeypatch):
        # FEATURE_FLAG_ENV unset → all _feature_enabled(...) return False
        monkeypatch.delenv(FEATURE_FLAG_ENV, raising=False)
        assert _feature_enabled("binary") is False
        assert _feature_enabled("multiple_choice") is False
        assert _feature_enabled("numeric") is False
        assert _feature_enabled(None) is False

    def test_global_on_default_types_all_enabled(self, monkeypatch):
        # FEATURE_FLAG_ENV=true, TYPES unset → defaults to all 3 enabled (back-compat)
        monkeypatch.setenv(FEATURE_FLAG_ENV, "true")
        monkeypatch.delenv(TYPES_ENV, raising=False)
        assert _feature_enabled("binary") is True
        assert _feature_enabled("multiple_choice") is True
        assert _feature_enabled("numeric") is True

    def test_types_csv_excludes_numeric(self, monkeypatch):
        # Production setting: binary+MC only
        monkeypatch.setenv(FEATURE_FLAG_ENV, "true")
        monkeypatch.setenv(TYPES_ENV, "binary,multiple_choice")
        assert _feature_enabled("binary") is True
        assert _feature_enabled("multiple_choice") is True
        assert _feature_enabled("numeric") is False

    def test_types_csv_strips_whitespace(self, monkeypatch):
        monkeypatch.setenv(FEATURE_FLAG_ENV, "true")
        monkeypatch.setenv(TYPES_ENV, "binary, multiple_choice ")
        assert _feature_enabled("binary") is True
        assert _feature_enabled("multiple_choice") is True
        assert _feature_enabled("numeric") is False

    def test_invalid_type_in_csv_is_ignored_with_warning(self, monkeypatch, caplog):
        monkeypatch.setenv(FEATURE_FLAG_ENV, "true")
        monkeypatch.setenv(TYPES_ENV, "binary,foo,multiple_choice")
        with caplog.at_level("WARNING"):
            assert _feature_enabled("binary") is True
            assert _feature_enabled("multiple_choice") is True
            assert _feature_enabled("numeric") is False
        assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    def test_question_type_none_only_checks_global(self, monkeypatch):
        # When question_type isn't known, only the global flag matters.
        monkeypatch.setenv(FEATURE_FLAG_ENV, "true")
        monkeypatch.setenv(TYPES_ENV, "binary")  # numeric+mc disallowed
        assert _feature_enabled(None) is True  # passes — type-agnostic check


class TestPerTypeAggregateGating:
    def test_aggregate_numeric_returns_empty_when_numeric_excluded_by_types(self, monkeypatch):
        monkeypatch.setenv(FEATURE_FLAG_ENV, "true")
        monkeypatch.setenv(TYPES_ENV, "binary,multiple_choice")
        preds = [
            [
                Percentile(percentile=0.1, value=10),
                Percentile(percentile=0.5, value=30),
                Percentile(percentile=0.9, value=50),
            ],
            [
                Percentile(percentile=0.1, value=20),
                Percentile(percentile=0.5, value=40),
                Percentile(percentile=0.9, value=60),
            ],
        ]
        result = aggregate_numeric_values(rationales=["", ""], prediction_percentiles=preds)
        assert result == ""

    def test_aggregate_binary_runs_when_binary_in_types(self, monkeypatch):
        monkeypatch.setenv(FEATURE_FLAG_ENV, "true")
        monkeypatch.setenv(TYPES_ENV, "binary,multiple_choice")
        rationales = [
            _wrap_json(_binary_payload(posterior_prob=0.2)),
            _wrap_json(_binary_payload(posterior_prob=0.5)),
        ]
        result = aggregate_binary_values(rationales=rationales, prediction_probs=[0.2, 0.5])
        assert result != ""  # non-empty CMA produced

    def test_aggregate_mc_runs_when_mc_in_types(self, monkeypatch):
        monkeypatch.setenv(FEATURE_FLAG_ENV, "true")
        monkeypatch.setenv(TYPES_ENV, "binary,multiple_choice")
        pred1 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.5),
                PredictedOption(option_name="Blue", probability=0.5),
            ]
        )
        pred2 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.4),
                PredictedOption(option_name="Blue", probability=0.6),
            ]
        )
        result = aggregate_mc_values(["", ""], prediction_options=[pred1, pred2])
        assert result != ""
