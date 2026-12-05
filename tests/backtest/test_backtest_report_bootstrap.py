"""Calibration intervals resample whole questions, including all their forecasts."""

import numpy as np
import pytest

from metaculus_bot.backtest.metrics import _bootstrap_ece, _reliability


class TestCalibrationBootstrap:
    def test_matches_question_resampling_with_unequal_observation_counts(self) -> None:
        observations = {
            3: [(0.0, 0.0), (0.21, 1.0), (1.0, 1.0)],
            8: [(0.79, 0.0)],
            12: [],
            21: [(0.4, 1.0), (0.2, 0.0)],
        }
        question_ids = [3, 8, 21]
        rng = np.random.default_rng(42)
        estimates = []
        for _ in range(137):
            sample = rng.choice(question_ids, size=len(question_ids), replace=True)
            values = [observation for question_id in sample for observation in observations[int(question_id)]]
            estimates.append(_reliability(values)["ece"])
        expected = np.quantile(estimates, [0.05, 0.95])
        actual = _bootstrap_ece(observations, seed=42, resamples=137)
        assert actual["interval_90"] == pytest.approx(expected)

    def test_rejects_invalid_probability(self) -> None:
        with pytest.raises(ValueError, match="outside"):
            _bootstrap_ece({1: [(1.1, 1.0)]}, seed=1, resamples=10)
