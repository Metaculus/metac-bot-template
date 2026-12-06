"""End-to-end guards for numeric forecasts with mass beyond open bounds.

Synthetic quantile anchors are interpolated onto the configured input grid, then
the real pipeline must produce a valid Metaculus CDF while retaining tail mass.
"""

from __future__ import annotations

import numpy as np
import pytest
from forecasting_tools import NumericQuestion
from forecasting_tools.data_models.numeric_report import Percentile

from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from metaculus_bot.numeric.pchip_processing import create_fallback_numeric_distribution
from metaculus_bot.numeric.pipeline import build_numeric_distribution, sanitize_percentiles

_MIN_STEP = 5e-5
_MAX_STEP = 0.2


def _question(
    *,
    lower: float,
    upper: float,
    open_lower: bool,
    open_upper: bool,
    cdf_size: int = 201,
) -> NumericQuestion:
    return NumericQuestion(
        question_text="What will the value be?",
        id_of_question=4242,
        id_of_post=4242,
        page_url="https://www.metaculus.com/questions/4242/",
        background_info="",
        resolution_criteria="",
        fine_print="",
        lower_bound=lower,
        upper_bound=upper,
        open_lower_bound=open_lower,
        open_upper_bound=open_upper,
        zero_point=None,
        unit_of_measure="USD",
        cdf_size=cdf_size,
    )


def _declared(anchors: dict[float, float]) -> list[Percentile]:
    """Interpolate synthetic quantile anchors onto the configured percentile grid."""
    anchor_percentiles = sorted(anchors)
    anchor_values = [anchors[percentile] for percentile in anchor_percentiles]
    return [
        Percentile(percentile=percentile, value=float(np.interp(percentile, anchor_percentiles, anchor_values)))
        for percentile in STANDARD_PERCENTILES
    ]


def _assert_valid_metaculus_cdf(cdf: list[Percentile], *, open_lower: bool, open_upper: bool) -> np.ndarray:
    """Assert the 201-point CDF satisfies the Metaculus server-side constraints. Returns the prob array."""
    assert len(cdf) == 201
    probs = np.array([p.percentile for p in cdf], dtype=float)
    steps = np.diff(probs)
    assert np.all(steps >= _MIN_STEP - 1e-10), f"min-step violation: {float(steps.min())}"
    assert np.all(steps <= _MAX_STEP + 1e-9), f"max-step violation: {float(steps.max())}"
    if open_lower:
        assert probs[0] >= 0.001 - 1e-12
    else:
        assert probs[0] == pytest.approx(0.0, abs=1e-9)
    if open_upper:
        assert probs[-1] <= 0.999 + 1e-12
    else:
        assert probs[-1] == pytest.approx(1.0, abs=1e-9)
    return probs


class TestConfiguredPercentileRoundTrip:
    def test_in_range_closed_bounds_produces_valid_cdf(self):
        """A normal in-range forecast on closed bounds produces a valid CDF."""
        question = _question(lower=0.0, upper=100.0, open_lower=False, open_upper=False)
        declared = _declared({0.0: 5.0, 0.5: 50.0, 1.0: 96.0})

        sanitized, zero_point = sanitize_percentiles(declared, question)
        distribution = build_numeric_distribution(sanitized, question, zero_point)

        _assert_valid_metaculus_cdf(distribution.cdf, open_lower=False, open_upper=False)

    def test_in_range_open_bounds_produces_valid_cdf(self):
        """A normal in-range forecast on open bounds produces a valid CDF."""
        question = _question(lower=0.0, upper=100.0, open_lower=True, open_upper=True)
        declared = _declared({0.0: 5.0, 0.5: 50.0, 1.0: 96.0})

        sanitized, zero_point = sanitize_percentiles(declared, question)
        distribution = build_numeric_distribution(sanitized, question, zero_point)

        _assert_valid_metaculus_cdf(distribution.cdf, open_lower=True, open_upper=True)

    def test_mass_below_open_lower_bound_produces_large_cdf0(self):
        """The pipeline carries enough below-floor belief into the CDF."""
        # Open bounds [75M, 150M]; the outcome can resolve far below the floor.
        question = _question(lower=75_000_000.0, upper=150_000_000.0, open_lower=True, open_upper=True)
        declared = _declared({0.0: 30_000_000, 0.5: 68_000_000, 0.6: 74_000_000, 0.8: 90_000_000, 1.0: 160_000_000})

        sanitized, zero_point = sanitize_percentiles(declared, question)
        distribution = build_numeric_distribution(sanitized, question, zero_point)

        cdf = distribution.cdf
        probs = _assert_valid_metaculus_cdf(cdf, open_lower=True, open_upper=True)

        # cdf[0] is the probability mass at or below the open floor. The forecast remains
        # below the floor for more than half its probability mass, so this must exceed 0.5.
        assert cdf[0].value == pytest.approx(75_000_000.0)
        assert probs[0] > 0.5, f"expected large below-floor mass at cdf[0], got {probs[0]}"

    def test_mass_above_open_upper_bound_produces_small_cdf_last(self):
        """The pipeline retains a substantial tail beyond the open upper bound."""
        question = _question(lower=75_000_000.0, upper=150_000_000.0, open_lower=True, open_upper=True)
        declared = _declared({0.0: 90_000_000, 0.3: 140_000_000, 0.4: 158_000_000, 0.5: 165_000_000, 1.0: 260_000_000})

        sanitized, zero_point = sanitize_percentiles(declared, question)
        distribution = build_numeric_distribution(sanitized, question, zero_point)

        cdf = distribution.cdf
        probs = _assert_valid_metaculus_cdf(cdf, open_lower=True, open_upper=True)

        # cdf[-1] is the fraction at or below the open ceiling. The forecast crosses above
        # the ceiling before its median, so the above-ceiling tail remains larger than half.
        assert cdf[-1].value == pytest.approx(150_000_000.0)
        assert probs[-1] < 0.5, f"expected large above-ceiling mass, got cdf[-1]={probs[-1]}"


class TestFallbackCdfRespectsOpenBounds:
    """Regression: the forecasting-tools fallback CDF path must respect open-bound endpoints.

    The wrapper keeps the fallback endpoints inside the platform's accepted probability range.
    """

    def test_fallback_open_bounds_endpoints_pinned(self):
        question = _question(lower=0.0, upper=100.0, open_lower=True, open_upper=True)
        declared = _declared({0.0: 5.0, 0.5: 50.0, 1.0: 96.0})

        distribution = create_fallback_numeric_distribution(declared, question, zero_point=None)
        cdf = distribution.cdf

        assert len(cdf) == 201
        probs = np.array([p.percentile for p in cdf], dtype=float)
        assert probs[0] >= 0.001
        assert probs[-1] <= 0.999
        assert np.all(np.diff(probs) >= 0.0), "fallback CDF must be monotone non-decreasing"

    def test_fallback_open_lower_min_step_satisfied(self):
        """Regression: with the lower tail inside the range, the native builder puts small
        probabilities on the leading bins; pinning cdf[0] to 0.001 + cummax then flattens
        them into 0-step bins, tripping the framework's ``assert diff >= 5e-05`` and
        dropping the model's prediction. safe_cdf_bounds must re-enforce the min-step."""
        question = _question(lower=0.0, upper=100.0, open_lower=True, open_upper=False)
        declared = _declared({0.0: 10.0, 0.5: 50.0, 1.0: 96.0})

        distribution = create_fallback_numeric_distribution(declared, question, zero_point=None)
        cdf = distribution.cdf

        assert len(cdf) == 201
        probs = np.array([p.percentile for p in cdf], dtype=float)
        steps = np.diff(probs)
        assert float(steps.min()) >= _MIN_STEP - 1e-10, f"min-step violation: {float(steps.min())}"
        assert probs[0] >= 0.001

    def test_fallback_coarse_grid_uses_grid_scaled_constraints(self):
        """F4 regression: on a coarse discrete grid (cdf_size < 201) the fallback must scale
        its ``safe_cdf_bounds`` constraints to the grid, not use the 201-grid ``max_step=0.2``.

        The native builder emits ``cdf_size`` points, so a concentrated open-bound
        low-count forecast puts well over 0.2 of mass in one bin. With the 201-grid cap the
        fallback would wrongly redistribute that bin down to 0.2; the grid-scaled cap
        (``0.2 * 200 / (cdf_size - 1)``, vacuous at cdf_size=9) must let the peak stand while
        still honouring the grid's min-step and open-bound endpoints."""
        question = _question(lower=-0.5, upper=7.5, open_lower=False, open_upper=True, cdf_size=9)
        declared = _declared(
            {0.0: 0.02, 0.12: 0.05, 0.24: 0.12, 0.35: 0.3, 0.48: 0.9, 0.62: 1.5, 0.78: 2.5, 0.9: 4.0, 1.0: 6.0}
        )

        distribution = create_fallback_numeric_distribution(declared, question, zero_point=None)
        cdf = distribution.cdf

        assert len(cdf) == question.cdf_size
        probs = np.array([p.percentile for p in cdf], dtype=float)
        steps = np.diff(probs)
        grid_min_step = 0.01 / (question.cdf_size - 1)
        grid_max_step = min(1.0, 0.2 * 200.0 / (question.cdf_size - 1))
        assert float(steps.max()) > _MAX_STEP, "coarse-grid peak must exceed the old 201-grid 0.2 cap"
        assert float(steps.min()) >= grid_min_step - 1e-10, f"grid min-step violation: {float(steps.min())}"
        assert float(steps.max()) <= grid_max_step + 1e-9, f"grid max-step violation: {float(steps.max())}"
        assert bool(np.all(steps > 0.0)), "fallback CDF must be strictly increasing"
        assert probs[-1] <= 0.999 + 1e-12
