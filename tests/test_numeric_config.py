"""Tests for numeric configuration invariants and per-bin routing behavior."""

import pytest

from metaculus_bot.constants import PLATFORM_MANTIC, PLATFORM_METACULUS
from metaculus_bot.numeric import config as numeric_config
from metaculus_bot.numeric.date_axis import as_epoch_question
from tests.mantic_fakes import load_legacy_date_question, load_preseason_date_question
from tests.pipeline_test_helpers import (
    make_count_question,
    make_real_numeric_question,
    mantic_url,
    metaculus_url,
    on_mantic,
)


def test_standard_percentiles_are_unique_sorted_and_in_range():
    percentiles = numeric_config.STANDARD_PERCENTILES

    assert len(percentiles) == numeric_config.EXPECTED_PERCENTILE_COUNT
    assert sorted(set(percentiles)) == percentiles
    assert all(0 < percentile < 1 for percentile in percentiles)


def test_standard_percentiles_csv_is_generated_from_constant():
    """The CSV label string used in prompts/errors is derived from STANDARD_PERCENTILES, not hardcoded."""
    assert numeric_config.STANDARD_PERCENTILES_CSV == "1,2.5,5,10,20,40,50,60,80,90,95,97.5,99"
    # Must track the constant: every label is its percentile * 100 formatted with %g.
    assert (
        ",".join(f"{p * 100:g}" for p in numeric_config.STANDARD_PERCENTILES) == numeric_config.STANDARD_PERCENTILES_CSV
    )


def test_tail_widening_enable_flag_still_present():
    """The enable flag stays available so tests and env overrides can re-enable widening."""
    assert hasattr(numeric_config, "TAIL_WIDENING_ENABLE")
    assert isinstance(numeric_config.TAIL_WIDENING_ENABLE, bool)


# --- Per-bin elicitation gate: ``elicit_per_bin`` (the numeric and date runners branch on it) ---


class TestElicitPerBinOnRecordedManticQuestions:
    def test_the_twelve_bin_date_question_651_is_elicited_per_bin(self) -> None:
        assert numeric_config.elicit_per_bin(as_epoch_question(on_mantic(load_preseason_date_question()))) is True

    def test_the_legacy_200_bin_date_question_500_stays_on_percentiles(self) -> None:
        assert numeric_config.elicit_per_bin(as_epoch_question(on_mantic(load_legacy_date_question()))) is False

    def test_the_same_payload_without_the_clients_url_rewrite_reads_as_metaculus(self) -> None:
        assert numeric_config.elicit_per_bin(as_epoch_question(load_preseason_date_question())) is False


class TestElicitPerBinOnGridShapes:
    def test_a_201_point_mantic_numeric_question_stays_on_percentiles(self) -> None:
        question = make_real_numeric_question().model_copy(update={"page_url": mantic_url(2001)})
        assert question.cdf_size == numeric_config.PCHIP_CDF_POINTS
        assert numeric_config.elicit_per_bin(question) is False

    def test_a_200_bin_mantic_discrete_question_stays_on_percentiles(self) -> None:
        question = make_count_question(200)
        assert numeric_config.grid_is_outcome_space(question)
        assert numeric_config.elicit_per_bin(question) is False

    @pytest.mark.parametrize("offset", [-1, 0, 1])
    def test_the_threshold_is_inclusive_on_a_mantic_count_question(self, offset: int) -> None:
        bins = numeric_config.PMF_ELICITATION_MAX_BINS + offset
        assert numeric_config.elicit_per_bin(make_count_question(bins)) is (offset <= 0)

    def test_a_30_bin_mantic_numeric_question_with_nominal_bounds_on_the_range_is_elicited_per_bin(self) -> None:
        """Post 560's shape: a plain NumericQuestion (not discrete) on a 30-bin grid is an outcome-space grid too."""
        question = make_real_numeric_question(
            lower_bound=100.0, upper_bound=6100.0, open_lower_bound=True, open_upper_bound=True
        ).model_copy(
            update={
                "page_url": mantic_url(560),
                "cdf_size": 31,
                "nominal_lower_bound": 100.0,
                "nominal_upper_bound": 6100.0,
            }
        )
        assert numeric_config.elicit_per_bin(question) is True


class TestElicitPerBinIsManticOnlyByOneConstant:
    def test_a_metaculus_discrete_question_stays_on_percentiles(self) -> None:
        assert numeric_config.elicit_per_bin(make_count_question(11, page_url=metaculus_url(700))) is False

    def test_adding_metaculus_to_the_platform_set_is_the_whole_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            numeric_config, "PMF_ELICITATION_PLATFORMS", frozenset({PLATFORM_MANTIC, PLATFORM_METACULUS})
        )
        assert numeric_config.elicit_per_bin(make_count_question(11, page_url=metaculus_url(700))) is True
        assert numeric_config.elicit_per_bin(make_count_question(32, page_url=metaculus_url(700))) is False
