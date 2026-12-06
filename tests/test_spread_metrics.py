"""Tests for spread_metrics module — measures forecaster disagreement."""

import math
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericDistribution, NumericQuestion
from forecasting_tools.data_models.multiple_choice_report import PredictedOption, PredictedOptionList
from forecasting_tools.data_models.numeric_report import Percentile

from metaculus_bot.constants import (
    CONDITIONAL_STACKING_NUMERIC_NORMALIZED_THRESHOLD,
    MANTIC_SITE_URL,
)
from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from metaculus_bot.numeric.date_axis import as_epoch_question
from metaculus_bot.numeric.pipeline import build_numeric_distribution, sanitize_percentiles
from metaculus_bot.numeric.pmf_cdf import build_pmf_distribution
from metaculus_bot.spread_metrics import (
    _key_percentile_values,
    binary_log_odds_spread,
    binary_prob_range_spread,
    compute_spread,
    mc_max_option_spread,
    numeric_percentile_spread,
)
from tests.pipeline_test_helpers import make_real_date_question


class TestBinaryProbRangeSpread:
    def test_moderate_disagreement(self):
        assert binary_prob_range_spread([0.50, 0.68]) == pytest.approx(0.18)

    def test_tail_disagreement(self):
        assert binary_prob_range_spread([0.01, 0.19]) == pytest.approx(0.18)

    def test_all_same(self):
        assert binary_prob_range_spread([0.5, 0.5, 0.5]) == 0.0

    def test_six_model_ensemble(self):
        assert binary_prob_range_spread([0.10, 0.15, 0.25, 0.30, 0.40, 0.55]) == pytest.approx(0.45)

    def test_single_prediction_raises(self):
        with pytest.raises(ValueError, match="at least 2"):
            binary_prob_range_spread([0.5])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="at least 2"):
            binary_prob_range_spread([])


# Helpers


def _make_binary_question(**overrides) -> BinaryQuestion:
    defaults: dict[str, Any] = {
        "question_text": "Will it rain?",
        "id_of_question": 1,
        "page_url": "https://example.com/q/1",
        "background_info": "",
        "resolution_criteria": "",
        "fine_print": "",
    }
    defaults.update(overrides)
    return BinaryQuestion(**defaults)


def _make_mc_question(**overrides) -> MultipleChoiceQuestion:
    defaults: dict[str, Any] = {
        "question_text": "What color?",
        "options": ["Red", "Blue", "Green"],
        "id_of_question": 2,
        "page_url": "https://example.com/q/2",
        "background_info": "",
        "resolution_criteria": "",
        "fine_print": "",
    }
    defaults.update(overrides)
    return MultipleChoiceQuestion(**defaults)


def _make_numeric_question(**overrides) -> NumericQuestion:
    defaults: dict[str, Any] = {
        "question_text": "How many?",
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


def _make_percentile_list(quantile_anchors: dict[float, float]) -> list[Percentile]:
    """Interpolate test values onto the configured percentile grid."""
    anchor_labels = sorted(quantile_anchors)
    anchor_values = [quantile_anchors[label] for label in anchor_labels]
    return [
        Percentile(percentile=percentile, value=float(np.interp(percentile, anchor_labels, anchor_values)))
        for percentile in STANDARD_PERCENTILES
    ]


# binary_log_odds_spread


class TestBinaryLogOddsSpread:
    def test_moderate_disagreement(self):
        """50% vs 68% -- modest spread."""
        spread = binary_log_odds_spread([0.50, 0.68])
        expected = abs(math.log(0.68 / 0.32) - math.log(0.50 / 0.50))
        assert spread == pytest.approx(expected, abs=0.01)
        assert spread == pytest.approx(0.75, abs=0.05)

    def test_tail_disagreement(self):
        """1% vs 19% -- large spread despite similar absolute gap."""
        spread = binary_log_odds_spread([0.01, 0.19])
        assert spread == pytest.approx(3.15, abs=0.1)

    def test_upper_tail_disagreement(self):
        """80% vs 95% -- notable spread."""
        spread = binary_log_odds_spread([0.80, 0.95])
        expected = abs(math.log(0.95 / 0.05) - math.log(0.80 / 0.20))
        assert spread == pytest.approx(expected, abs=0.01)
        assert spread == pytest.approx(1.55, abs=0.2)

    def test_all_same(self):
        """All models agree -- spread is zero."""
        assert binary_log_odds_spread([0.5, 0.5, 0.5]) == 0.0

    def test_extreme_values_clamped(self):
        """Values at the boundary should not raise (clamping works)."""
        spread = binary_log_odds_spread([0.001, 0.999])
        assert spread > 0.0
        assert math.isfinite(spread)

    def test_single_prediction_raises(self):
        with pytest.raises(ValueError, match="at least 2"):
            binary_log_odds_spread([0.5])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="at least 2"):
            binary_log_odds_spread([])


# mc_max_option_spread


class TestMcMaxOptionSpread:
    def test_two_models_one_option_disagreement(self):
        """Two models, 20pp spread on one option."""
        pred1 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.50),
                PredictedOption(option_name="B", probability=0.50),
            ]
        )
        pred2 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.70),
                PredictedOption(option_name="B", probability=0.30),
            ]
        )
        spread = mc_max_option_spread([pred1, pred2])
        assert spread == pytest.approx(0.20, abs=0.001)

    def test_three_models_agreement(self):
        """All three models agree -- spread near zero."""
        pred = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.50),
                PredictedOption(option_name="B", probability=0.50),
            ]
        )
        spread = mc_max_option_spread([pred, pred, pred])
        assert spread == pytest.approx(0.0, abs=0.001)

    def test_disagreement_on_one_option_only(self):
        """Disagreement only on option C; A and B agree."""
        pred1 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.40),
                PredictedOption(option_name="B", probability=0.40),
                PredictedOption(option_name="C", probability=0.20),
            ]
        )
        pred2 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.40),
                PredictedOption(option_name="B", probability=0.25),
                PredictedOption(option_name="C", probability=0.35),
            ]
        )
        spread = mc_max_option_spread([pred1, pred2])
        # max option spread: A=0, B=0.15, C=0.15 -> 0.15
        assert spread == pytest.approx(0.15, abs=0.001)

    def test_single_prediction_raises(self):
        pred = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.50),
                PredictedOption(option_name="B", probability=0.50),
            ]
        )
        with pytest.raises(ValueError, match="at least 2"):
            mc_max_option_spread([pred])

    def test_mismatched_options_raises(self):
        """Predictions with different option sets should raise ValueError."""
        pred1 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.50),
                PredictedOption(option_name="B", probability=0.50),
            ]
        )
        pred2 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.60),
                PredictedOption(option_name="C", probability=0.40),
            ]
        )
        with pytest.raises(ValueError, match="mc_max_option_spread"):
            mc_max_option_spread([pred1, pred2])


# numeric_percentile_spread


class TestNumericPercentileSpread:
    def test_two_models_closed_bounds(self):
        """Two models with different medians on [0, 100]."""
        # Model 1: centered at 40
        model1 = _make_percentile_list({0.1: 20, 0.5: 40, 0.9: 60})
        # Model 2: centered at 60
        model2 = _make_percentile_list({0.1: 40, 0.5: 60, 0.9: 80})
        question = _make_numeric_question()

        spread = numeric_percentile_spread([model1, model2], question)
        # Label-based lookups: |40-20|, |60-40| and |80-60| over the range of 100 are all 0.20.
        assert spread == pytest.approx(0.20, abs=0.01)

    def test_open_ended_bounds_uses_iqr_fallback(self):
        """Open-ended lower bound -- falls back to IQR denominator."""
        model1 = _make_percentile_list({0.1: 20, 0.5: 40, 0.9: 60})
        model2 = _make_percentile_list({0.1: 40, 0.5: 60, 0.9: 80})
        question = _make_numeric_question(open_lower_bound=True, open_upper_bound=True)

        spread = numeric_percentile_spread([model1, model2], question)
        # IQR denominator median(P90) - median(P10) = 70 - 30 = 40; every key spread is 20, so 0.5.
        assert spread == pytest.approx(0.5, abs=0.02)

    def test_all_models_agree(self):
        """All models produce same percentiles -- spread is zero."""
        model = _make_percentile_list({0.1: 20, 0.5: 40, 0.9: 60})
        question = _make_numeric_question()

        spread = numeric_percentile_spread([model, model, model], question)
        assert spread == pytest.approx(0.0, abs=0.001)

    def test_single_prediction_raises(self):
        model = _make_percentile_list({0.1: 20, 0.5: 40, 0.9: 60})
        question = _make_numeric_question()

        with pytest.raises(ValueError, match="at least 2"):
            numeric_percentile_spread([model], question)

    def test_short_percentile_list_raises(self):
        """A partial configured grid that is not the question's own ``cdf_size``-point grid raises.

        Three points on a 201-point question cannot yield the metric's required quantiles without extrapolating
        garbage, so the metric fails fast instead of interpolating.
        """
        short_model = _make_percentile_list({0.1: 20, 0.5: 40, 0.9: 60})[:3]
        full_model = _make_percentile_list({0.1: 20, 0.5: 40, 0.9: 60})
        question = _make_numeric_question()

        with pytest.raises(ValueError, match="standard percentiles"):
            numeric_percentile_spread([short_model, full_model], question)


# compute_spread dispatcher


class TestComputeSpread:
    def test_binary_dispatch(self):
        question = _make_binary_question()
        spread = compute_spread(question, [0.50, 0.68])
        assert spread == pytest.approx(binary_prob_range_spread([0.50, 0.68]))

    def test_binary_dispatch_uses_prob_range_not_log_odds(self):
        """The dispatcher returns the probability range, not the log-odds spread."""
        question = _make_binary_question()
        spread = compute_spread(question, [0.01, 0.19])
        # prob-range = 0.18; log-odds ≈ 3.15 — these must differ noticeably
        assert spread == pytest.approx(0.18, abs=0.01)
        assert spread != pytest.approx(binary_log_odds_spread([0.01, 0.19]), abs=0.5)

    def test_mc_dispatch(self):
        question = _make_mc_question()
        pred1 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.50),
                PredictedOption(option_name="Blue", probability=0.30),
                PredictedOption(option_name="Green", probability=0.20),
            ]
        )
        pred2 = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Red", probability=0.70),
                PredictedOption(option_name="Blue", probability=0.20),
                PredictedOption(option_name="Green", probability=0.10),
            ]
        )
        spread = compute_spread(question, [pred1, pred2])
        assert spread == pytest.approx(mc_max_option_spread([pred1, pred2]))

    def test_numeric_dispatch(self):
        question = _make_numeric_question()
        pcts1 = _make_percentile_list({0.1: 20, 0.5: 40, 0.9: 60})
        pcts2 = _make_percentile_list({0.1: 40, 0.5: 60, 0.9: 80})
        dist_args: dict[str, Any] = {
            "lower_bound": question.lower_bound,
            "upper_bound": question.upper_bound,
            "open_lower_bound": question.open_lower_bound,
            "open_upper_bound": question.open_upper_bound,
            "zero_point": question.zero_point,
        }
        dist1 = NumericDistribution(declared_percentiles=pcts1, **dist_args)
        dist2 = NumericDistribution(declared_percentiles=pcts2, **dist_args)
        spread = compute_spread(question, [dist1, dist2])
        assert spread == pytest.approx(numeric_percentile_spread([pcts1, pcts2], question))

    def test_unknown_type_raises(self):
        unknown_question = Mock()
        with pytest.raises(ValueError, match="Unsupported question type"):
            compute_spread(unknown_question, [0.5, 0.5])


def _build_discrete_resampled_declared(
    question: NumericQuestion, quantile_anchors: dict[float, float]
) -> list[Percentile]:
    """Run configured percentile inputs through the real discrete-resample pipeline."""
    sanitized, zero_point = sanitize_percentiles(_make_percentile_list(quantile_anchors), question)
    distribution = build_numeric_distribution(sanitized, question, zero_point)
    return distribution.declared_percentiles


class TestDiscreteResampledSpread:
    """Regression: discrete numeric questions crashed compute_spread via PercentileSet.

    DiscreteQuestion is modeled as a NumericQuestion with ``cdf_size != 201``. The
    discrete-resample step in build_numeric_distribution replaces each model's
    declared_percentiles with cumulative-probability-labeled grid points, which
    the strict PercentileSet.from_percentiles rejected — hard-crashing aggregation
    on the default CONDITIONAL_STACKING path for EVERY discrete question.
    """

    def test_discrete_declared_labels_are_cumulative_probabilities(self):
        """Sanity-check the fixture: resampled labels are NOT the standard set."""
        question = _make_numeric_question(lower_bound=-0.5, upper_bound=7.5, cdf_size=9)
        declared = _build_discrete_resampled_declared(question, {0.1: 0.5, 0.5: 3.5, 0.9: 7.0})
        labels = sorted(round(p.percentile, 6) for p in declared)
        assert labels != sorted(STANDARD_PERCENTILES)
        # A cumulative-probability grid spans [0, 1] with endpoints pinned for closed bounds.
        assert labels[0] == pytest.approx(0.0, abs=1e-9)
        assert labels[-1] == pytest.approx(1.0, abs=1e-9)

    def test_numeric_percentile_spread_tolerates_discrete_labels(self):
        """numeric_percentile_spread must NOT raise on discrete-resampled percentiles."""
        question = _make_numeric_question(lower_bound=-0.5, upper_bound=7.5, cdf_size=9)
        model1 = _build_discrete_resampled_declared(question, {0.1: 0.5, 0.5: 3.5, 0.9: 7.0})
        model2 = _build_discrete_resampled_declared(question, {0.1: 0.6, 0.5: 3.7, 0.9: 7.05})

        spread = numeric_percentile_spread([model1, model2], question)
        assert isinstance(spread, float)
        assert math.isfinite(spread)
        assert spread >= 0.0

    def test_compute_spread_does_not_crash_on_discrete_question(self):
        """The headline regression: compute_spread on a discrete question returns a float."""
        question = _make_numeric_question(lower_bound=-0.5, upper_bound=7.5, cdf_size=9)
        sanitized1, zp1 = sanitize_percentiles(_make_percentile_list({0.1: 0.5, 0.5: 3.5, 0.9: 7.0}), question)
        sanitized2, zp2 = sanitize_percentiles(_make_percentile_list({0.1: 0.6, 0.5: 3.7, 0.9: 7.05}), question)
        dist1 = build_numeric_distribution(sanitized1, question, zp1)
        dist2 = build_numeric_distribution(sanitized2, question, zp2)

        spread = compute_spread(question, [dist1, dist2])
        assert isinstance(spread, float)
        assert math.isfinite(spread)
        assert spread >= 0.0


class TestContinuousSpreadBehavior:
    """The continuous numeric path computes spread from configured percentile inputs."""

    def test_closed_bounds_exact_value(self):
        model1 = _make_percentile_list({0.1: 20, 0.5: 40, 0.9: 60})
        model2 = _make_percentile_list({0.1: 40, 0.5: 60, 0.9: 80})
        question = _make_numeric_question()
        assert numeric_percentile_spread([model1, model2], question) == 0.2

    def test_open_bounds_iqr_exact_value(self):
        model1 = _make_percentile_list({0.1: 20, 0.5: 40, 0.9: 60})
        model2 = _make_percentile_list({0.1: 40, 0.5: 60, 0.9: 80})
        question = _make_numeric_question(open_lower_bound=True, open_upper_bound=True)
        assert numeric_percentile_spread([model1, model2], question) == 0.5


class TestOpenTailCdfGrid:
    """A CDF grid is recognised by its length, ``question.cdf_size``, never by where its labels start or end.

    On an open-bound question the grid's cumulative-probability labels can legitimately start at
    0.40 (40% of the mass below the displayed lower bound, the "Toy Story" scenario) or end at 0.60
    (the symmetric case above the upper bound), and on a 3-bin Mantic grid with a heavy open tail
    they do both at once with only four points. ``np.interp`` clamps at the ends, so the honest
    answer at a clamped key percentile is the displayed bound.
    """

    def test_open_lower_bound_heavy_below_mass_returns_displayed_bound(self):
        """Open lower bound: labels start at 0.40. P10 clamps to values[0] (displayed lower bound)."""
        displayed_lower = 5.0
        # 40% of the mass is below the displayed lower bound, so the grid spans cumulative probability [0.40, 1.0].
        labels = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
        values = [displayed_lower, 7.0, 9.0, 11.0, 13.0, 16.0, 20.0]
        model_pcts = [Percentile(percentile=p, value=v) for p, v in zip(labels, values, strict=True)]
        question = _make_numeric_question(lower_bound=5.0, upper_bound=20.0, open_lower_bound=True, cdf_size=7)

        p10, p50, p90 = _key_percentile_values(model_pcts, question)
        # np.interp clamps: query 0.10 is below labels[0]=0.40, so returns values[0] = displayed_lower
        assert p10 == pytest.approx(displayed_lower)
        # P50 and P90 interpolate normally inside the grid
        assert p50 == pytest.approx(7.0)  # exactly at labels index 1
        assert p90 == pytest.approx(16.0)  # exactly at labels index 5

    def test_open_upper_bound_heavy_above_mass_returns_displayed_bound(self):
        """Open upper bound: labels end at 0.60. P90 clamps to values[-1] (displayed upper bound)."""
        displayed_upper = 20.0
        # 40% of the mass is above the displayed upper bound, so the grid spans cumulative probability [0.0, 0.60].
        labels = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
        values = [5.0, 7.0, 9.0, 11.0, 13.0, 16.0, displayed_upper]
        model_pcts = [Percentile(percentile=p, value=v) for p, v in zip(labels, values, strict=True)]
        question = _make_numeric_question(lower_bound=5.0, upper_bound=20.0, open_upper_bound=True, cdf_size=7)

        p10, p50, p90 = _key_percentile_values(model_pcts, question)
        # np.interp clamps: query 0.90 is above labels[-1]=0.60, so returns values[-1] = displayed_upper
        assert p90 == pytest.approx(displayed_upper)
        # P10 and P50 interpolate normally inside the grid (0.10 and 0.50 both <= 0.60)
        assert p10 == pytest.approx(7.0)  # exactly at labels index 1
        assert p50 == pytest.approx(16.0)  # exactly at labels index 5

    def test_a_three_point_list_on_a_201_point_question_is_not_a_grid(self):
        """Three points on a 201-point question are a truncated list, not the question's grid, so they raise."""
        labels = [0.40, 0.50, 0.60]
        values = [10.0, 15.0, 20.0]
        model_pcts = [Percentile(percentile=p, value=v) for p, v in zip(labels, values, strict=True)]

        with pytest.raises(ValueError, match="neither the standard percentiles"):
            _key_percentile_values(model_pcts, _make_numeric_question())


class TestDuplicateStandardLabelsHardening:
    """A duplicate configured label fails shut with the metric's own message.

    Unreachable in practice (``filter_to_standard_percentiles`` deduplicates upstream), but the
    length check in ``_has_standard_labels`` is what routes it past ``PercentileSet``; the extra
    entry also cannot be the question's CDF grid.
    """

    def test_duplicate_standard_label_fails_shut_with_the_metrics_message(self):
        """The extra configured label exercises the length check before PercentileSet parsing."""
        standard_labels = list(STANDARD_PERCENTILES)
        standard_values = [float(index) for index in range(len(standard_labels))]
        model_pcts = [Percentile(percentile=p, value=v) for p, v in zip(standard_labels, standard_values, strict=True)]
        duplicate_index = len(standard_labels) // 2
        model_pcts.append(
            Percentile(percentile=standard_labels[duplicate_index], value=standard_values[duplicate_index])
        )
        assert len(model_pcts) == len(STANDARD_PERCENTILES) + 1

        with pytest.raises(ValueError, match="neither the standard percentiles"):
            _key_percentile_values(model_pcts, _make_numeric_question())


class TestCoarseManticGridWithHeavyOpenTail:
    """Two per-bin members on a 3-bin Mantic open-upper grid with 70% above the range compute a spread.

    A built per-bin distribution's ``declared_percentiles`` is the question's own ``cdf_size``-point
    grid (four points on three bins), and with 70% of the mass above the open upper bound its last
    label is 0.30, so the old ``>= 5 points or spans P10-P90`` heuristic rejected it and the question
    was forfeited after the full research and ensemble spend (``route_after_forecasts`` computes the
    spread before the per-type gate is read). Wave C forecasts exactly these grids per bin and tells
    the forecaster that most of a "when will X happen" date question's mass belongs above the range.
    """

    _MEMBER_MOST_LIKELY_FIRST_BIN = (0.0, 0.20, 0.07, 0.03, 0.70)
    _MEMBER_MOST_LIKELY_LAST_BIN = (0.0, 0.03, 0.07, 0.20, 0.70)

    def test_count_question_members_compute_a_finite_spread(self):
        question = _make_numeric_question(
            page_url=f"{MANTIC_SITE_URL}/questions/3/",
            lower_bound=-0.5,
            upper_bound=2.5,
            open_upper_bound=True,
            cdf_size=4,
        )
        members = [
            build_pmf_distribution(self._MEMBER_MOST_LIKELY_FIRST_BIN, question),
            build_pmf_distribution(self._MEMBER_MOST_LIKELY_LAST_BIN, question),
        ]
        assert all(len(m.declared_percentiles) == question.cdf_size for m in members)

        spread = compute_spread(question, members)

        assert math.isfinite(spread)
        assert spread > 0.0

    def test_date_question_members_compute_a_finite_spread_on_the_epoch_view(self):
        """The date path reads the grid length off the epoch view, which carries the question's ``cdf_size``."""
        start = datetime(2026, 9, 8, tzinfo=UTC)
        question = make_real_date_question(
            lower_bound=start, upper_bound=start + timedelta(days=3), cdf_size=4, open_upper_bound=True
        )
        view = as_epoch_question(question)
        members = [
            build_pmf_distribution(self._MEMBER_MOST_LIKELY_FIRST_BIN, view),
            build_pmf_distribution(self._MEMBER_MOST_LIKELY_LAST_BIN, view),
        ]

        spread = compute_spread(question, members)

        assert math.isfinite(spread)
        assert spread > 0.0


# The synthetic grid below is the question's own CDF grid, so the question declares its length.
_PINNED_GRID_POINTS = 6


class TestUndefinedDenominator:
    """An unmeasurable spread must never read as agreement (M11, 2026-08-25).

    On an open-bound question the denominator is the ensemble IQR, and it can
    collapse to zero: an open-bound CDF grid with heavy out-of-bound mass makes
    ``np.interp`` clamp P10 and P90 onto the same displayed bound for every model.
    The old code logged a WARN and returned ``0.0`` — which
    ``route_after_forecasts`` reads as "the models agree", taking MEDIAN, skipping
    stacking and publishing the marker ``spread_below_threshold``. A failed
    measurement now reports ``inf``, which exceeds every threshold, so it
    escalates instead of asserting consensus.
    """

    def _pinned_grid(self, bound_value: float, offset: float) -> list[Percentile]:
        """A CDF grid whose every key percentile interpolates to ``bound_value``.

        Labels start above 0.90, so np.interp clamps P10/P50/P90 to values[0].
        """
        labels = [0.94, 0.96, 0.97, 0.98, 0.99, 1.0]
        assert len(labels) == _PINNED_GRID_POINTS
        values = [bound_value + offset * i for i in range(len(labels))]
        return [Percentile(percentile=p, value=v) for p, v in zip(labels, values, strict=True)]

    def test_zero_iqr_denominator_reports_inf(self, caplog):
        question = _make_numeric_question(open_lower_bound=True, open_upper_bound=True, cdf_size=_PINNED_GRID_POINTS)
        model1 = self._pinned_grid(100.0, 0.0)
        model2 = self._pinned_grid(100.0, 1.0)

        with caplog.at_level("WARNING", logger="metaculus_bot.spread_metrics"):
            spread = numeric_percentile_spread([model1, model2], question)

        assert spread == math.inf
        markers = [r.getMessage() for r in caplog.records if "SPREAD_UNDEFINED:" in r.getMessage()]
        assert len(markers) == 1
        assert "qtype=numeric" in markers[0]
        assert "models=2" in markers[0]

    def test_inf_exceeds_every_threshold(self):
        """The routing consequence: an undefined spread cannot skip stacking."""
        question = _make_numeric_question(open_lower_bound=True, open_upper_bound=True, cdf_size=_PINNED_GRID_POINTS)
        spread = numeric_percentile_spread(
            [self._pinned_grid(100.0, 0.0), self._pinned_grid(100.0, 1.0)],
            question,
        )
        assert spread > CONDITIONAL_STACKING_NUMERIC_NORMALIZED_THRESHOLD
