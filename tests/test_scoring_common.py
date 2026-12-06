"""Scoring primitives for saved forecasts."""

import numpy as np
import pytest

from metaculus_bot.scoring_common import binary_log_score, brier_score, mc_log_score, numeric_log_score


def test_brier_perfect_prediction_true():
    assert brier_score(1.0, True) == pytest.approx(0.0, abs=1e-3)


def test_brier_perfect_prediction_false():
    assert brier_score(0.0, False) == pytest.approx(0.0, abs=1e-3)


def test_brier_worst_prediction():
    assert brier_score(0.0, True) == pytest.approx(1.0, abs=1e-3)


def test_brier_fifty_fifty():
    assert brier_score(0.5, True) == 0.25


# ---------------------------------------------------------------------------
# Binary log score
# ---------------------------------------------------------------------------


def test_log_score_fifty_fifty():
    assert binary_log_score(0.5, True) == pytest.approx(0.0, abs=0.1)


def test_log_score_perfect_true():
    assert binary_log_score(0.99, True) > 0


def test_log_score_bad_prediction():
    assert binary_log_score(0.01, True) < 0


def test_log_score_symmetry():
    assert binary_log_score(0.9, True) == pytest.approx(binary_log_score(0.1, False), abs=0.1)


def test_numeric_log_score_uniform_cdf_scores_zero():
    """Uniform CDF → each interior PMF bin = 1/N = baseline → score ≈ 0."""
    n = 201
    cdf = [i / (n - 1) for i in range(n)]  # uniform: 0.0, 0.005, 0.01, ..., 1.0
    score = numeric_log_score(
        cdf, resolution=5.0, lower_bound=0.0, upper_bound=10.0, open_lower_bound=False, open_upper_bound=False
    )
    assert score == pytest.approx(0.0, abs=0.5)


def test_numeric_log_score_concentrated_positive():
    """CDF with steep transition at resolution → high PMF in that bucket → positive score."""
    x = np.linspace(0.0, 10.0, 201)
    cdf = (1.0 / (1.0 + np.exp(-(x - 5.0) / 0.3))).tolist()
    cdf[0] = 0.0
    cdf[-1] = 1.0
    score = numeric_log_score(
        cdf, resolution=5.0, lower_bound=0.0, upper_bound=10.0, open_lower_bound=False, open_upper_bound=False
    )
    assert score > 0


def test_numeric_log_score_far_from_resolution_negative():
    """CDF concentrated far from resolution → low PMF in resolution bucket → negative score."""
    x = np.linspace(0.0, 10.0, 201)
    cdf = (1.0 / (1.0 + np.exp(-(x - 2.0) / 0.3))).tolist()
    cdf[0] = 0.0
    cdf[-1] = 1.0
    score = numeric_log_score(
        cdf, resolution=8.0, lower_bound=0.0, upper_bound=10.0, open_lower_bound=False, open_upper_bound=False
    )
    assert score < 0


def test_numeric_log_score_open_bounds_different_baseline():
    """Open bounds lower the interior baseline → same CDF scores higher for interior resolutions."""
    n = 201
    x = np.linspace(0.0, 10.0, n)
    cdf = (1.0 / (1.0 + np.exp(-(x - 5.0) / 2.0))).tolist()
    cdf[0] = 0.001
    cdf[-1] = 0.999

    score_closed = numeric_log_score(
        cdf, resolution=5.0, lower_bound=0.0, upper_bound=10.0, open_lower_bound=False, open_upper_bound=False
    )
    score_open = numeric_log_score(
        cdf, resolution=5.0, lower_bound=0.0, upper_bound=10.0, open_lower_bound=True, open_upper_bound=True
    )
    # Open bounds → lower baseline → higher score for same PMF
    assert score_open > score_closed


def test_numeric_log_score_better_prediction_scores_higher():
    """A CDF centered closer to resolution should score higher than one farther away."""
    x = np.linspace(0.0, 10.0, 201)

    cdf_close = (1.0 / (1.0 + np.exp(-(x - 7.0) / 1.0))).tolist()
    cdf_close[0] = 0.0
    cdf_close[-1] = 1.0

    cdf_far = (1.0 / (1.0 + np.exp(-(x - 3.0) / 1.0))).tolist()
    cdf_far[0] = 0.0
    cdf_far[-1] = 1.0

    score_close = numeric_log_score(
        cdf_close, resolution=7.0, lower_bound=0.0, upper_bound=10.0, open_lower_bound=False, open_upper_bound=False
    )
    score_far = numeric_log_score(
        cdf_far, resolution=7.0, lower_bound=0.0, upper_bound=10.0, open_lower_bound=False, open_upper_bound=False
    )
    assert score_close > score_far


# ---------------------------------------------------------------------------
# MC log score
# ---------------------------------------------------------------------------


def test_mc_log_score_uniform():
    assert mc_log_score([0.25, 0.25, 0.25, 0.25], 0) == pytest.approx(0.0, abs=0.1)


def test_mc_log_score_perfect():
    score = mc_log_score([1.0, 0.0, 0.0], 0)
    assert score == pytest.approx(100.0, abs=2.0)


def test_mc_log_score_wrong():
    assert mc_log_score([0.0, 0.0, 1.0], 0) < -50


def test_mc_log_score_invalid_k():
    with pytest.raises(ValueError, match="Need at least 2 options"):
        mc_log_score([1.0], 0)
