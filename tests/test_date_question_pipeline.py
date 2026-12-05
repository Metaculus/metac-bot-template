"""A date question through the forecast pipeline, stage by stage, with the LLM stubbed.

The end-to-end proof lives in ``tests/test_mantic_e2e.py``; this module pins each seam a
``DateQuestion`` crosses on the way, so a regression names its stage. The question object stays a
``DateQuestion`` end to end and the numeric math runs on its epoch-seconds view
(``metaculus_bot/numeric/date_axis.py``), so the seams are: the runner (prompt and parse notes
render dates, the extracted epoch percentiles take the guarded numeric build, the member marker says
``qtype=date``), the routing sites that used to raise on anything but the three classic types
(threshold, spread, combine, the stacking gate), the forecaster's dispatch and its aggregate marker,
and the gap-fill v2 brief and ghost forecast.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from forecasting_tools import GeneralLlm, NumericDistribution, ReasonedPrediction
from forecasting_tools.data_models.data_organizer import PredictionTypes
from forecasting_tools.data_models.numeric_report import NumericReport, Percentile
from forecasting_tools.data_models.questions import DateQuestion

from metaculus_bot.aggregation_pipeline import AggregationPipeline
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.constants import (
    CONDITIONAL_STACKING_NUMERIC_NORMALIZED_THRESHOLD,
    NUMERIC_STACKING_ENABLED_ENV,
)
from metaculus_bot.exceptions import UnitMismatchError
from metaculus_bot.forecaster_runners import (
    build_date_parse_notes,
    build_guarded_numeric_distribution,
    run_date_forecast,
)
from metaculus_bot.numeric.config import STANDARD_PERCENTILES, elicit_per_bin
from metaculus_bot.numeric.date_axis import as_epoch_question, format_epoch, parse_forecast_date, to_epoch
from metaculus_bot.numeric.pipeline import build_numeric_distribution, sanitize_percentiles
from metaculus_bot.numeric.pmf_grid import pmf_grid
from metaculus_bot.numeric.utils import nominal_bounds
from metaculus_bot.prompts import MARKET_SNAPSHOT_SECTION_HEADER
from metaculus_bot.research.agentic.driver_prompt import _question_header, _template_skeleton
from metaculus_bot.research.agentic.loop import _parse_dry_run_forecast
from metaculus_bot.spread_metrics import compute_spread
from metaculus_bot.stacking_route import _conditional_stacking_verdict, _type_gate_enabled
from scripts.telemetry.markers import MARKER_SPECS
from tests.mantic_fakes import load_legacy_date_question, load_preseason_date_question
from tests.pipeline_test_helpers import (
    assert_server_accepts_cdf,
    cdf_heights,
    make_e2e_bot,
    make_real_date_question,
    on_mantic,
    server_min_step,
)

_DAY = timedelta(days=1)
_TEN_DIGIT_EPOCH = re.compile(r"\b1\d{9}\b")


def _iso_z(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _percentile_key(percentile: float) -> str:
    return f"{percentile:g}"


def _displayed_date_bounds(question: DateQuestion) -> tuple[str, str]:
    epoch_question = as_epoch_question(question)
    upper, lower = nominal_bounds(epoch_question)
    return (
        format_epoch(lower, epoch_question.date_granularity),
        format_epoch(upper, epoch_question.date_granularity),
    )


def _source_date_bounds(question: DateQuestion) -> tuple[str, str]:
    epoch_question = as_epoch_question(question)
    return (
        format_epoch(epoch_question.lower_bound, epoch_question.date_granularity),
        format_epoch(epoch_question.upper_bound, epoch_question.date_granularity),
    )


def _spread_over(start: datetime, end: datetime) -> dict[str, str]:
    """The configured standard percentiles spaced evenly between two instants, as ISO strings."""
    span = (end - start).total_seconds()
    count = len(STANDARD_PERCENTILES)
    return {
        _percentile_key(p): _iso_z(start + timedelta(seconds=span * index / (count - 1)))
        for index, p in enumerate(STANDARD_PERCENTILES)
    }


def _date_block(declared: dict[str, str]) -> str:
    return "```json\n" + json.dumps({"question_type": "date", "declared_percentiles": declared}) + "\n```\n"


def _date_reasoning(declared: dict[str, str]) -> str:
    return f"## Analysis\n\nThe realised-volatility clustering points at one session.\n\n{_date_block(declared)}"


def _member(question: DateQuestion, declared: dict[str, str]) -> NumericDistribution:
    """One forecaster's built distribution, through the real sanitize and build on the epoch view."""
    epoch = as_epoch_question(question)
    percentiles = [
        Percentile(percentile=float(key), value=to_epoch(parse_forecast_date(value))) for key, value in declared.items()
    ]
    sanitized, zero_point = sanitize_percentiles(percentiles, epoch, model_name="test-model")
    return build_numeric_distribution(sanitized, epoch, zero_point, model_name="test-model")


@pytest.fixture
def q651() -> DateQuestion:
    return load_preseason_date_question()


@pytest.fixture
def q500() -> DateQuestion:
    return load_legacy_date_question()


@pytest.fixture
def september_16_members(q651: DateQuestion) -> list[NumericDistribution]:
    """Three forecasters all certain the answer is 2026-09-16, each spread inside that day."""
    day = datetime(2026, 9, 16, tzinfo=UTC)
    windows = ((2, 22), (3, 21), (1, 23))
    return [
        _member(q651, _spread_over(day + timedelta(hours=start), day + timedelta(hours=end))) for start, end in windows
    ]


@pytest.fixture
def test_llm() -> GeneralLlm:
    return GeneralLlm(model="test-model", temperature=0.0)


class TestTheRunner:
    @pytest.mark.asyncio
    async def test_run_date_forecast_builds_a_date_distribution_off_the_block(
        self, q651: DateQuestion, test_llm: GeneralLlm, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The whole runner with only the LLM stubbed: the prompt reads as dates, the block rung
        extracts the ISO dates, and the guarded numeric build runs on the epoch view. The recorded
        loader carries a metaculus.com ``page_url``, so this is the percentile path a 12-bin grid
        takes off Mantic; ``TestThePerBinRunner`` below is the same question on its own host."""
        caplog.set_level(logging.INFO, logger="metaculus_bot")
        day = datetime(2026, 9, 16, tzinfo=UTC)
        reasoning = _date_reasoning(_spread_over(day + timedelta(hours=2), day + timedelta(hours=22)))
        invoke = AsyncMock(return_value=reasoning)
        with (
            patch.object(test_llm, "invoke", new=invoke),
            patch("metaculus_bot.forecaster_runners.parse_structured", new=AsyncMock()) as parser,
        ):
            result = await run_date_forecast(q651, "research", test_llm, test_llm)

        prompt = invoke.call_args.args[0]
        assert all(bound in prompt for bound in _displayed_date_bounds(q651))
        assert _TEN_DIGIT_EPOCH.search(prompt) is None
        parser.assert_not_called()  # block rung read the value; no discrete vote, no salvage

        prediction = result.prediction_value
        assert isinstance(prediction, NumericDistribution)
        assert prediction.is_date is True
        heights = cdf_heights(prediction)
        assert len(heights) == as_epoch_question(q651).cdf_size
        assert heights[0] == 0.0
        assert heights[-1] == 1.0
        assert int(np.argmax(np.diff(heights))) == 8

        (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("MEMBER_FORECAST:")]
        assert " qtype=date " in line
        assert line.endswith(" oor_low=0.000000 oor_high=0.000000 forecast_method=single_call")
        assert f"question={q651.id_of_question} " in line

    def test_parse_notes_render_date_bounds_without_epoch_values(self, q651: DateQuestion, q500: DateQuestion) -> None:
        closed = build_date_parse_notes(as_epoch_question(q651))
        assert all(bound in closed for bound in _source_date_bounds(q651))
        assert _TEN_DIGIT_EPOCH.search(closed) is None

        open_upper = build_date_parse_notes(as_epoch_question(q500))
        assert _source_date_bounds(q500)[0] in open_upper
        assert _TEN_DIGIT_EPOCH.search(open_upper) is None

        open_lower_question = make_real_date_question(open_lower_bound=True, date_granularity="")
        open_lower = build_date_parse_notes(as_epoch_question(open_lower_question))
        assert all(bound in open_lower for bound in _source_date_bounds(open_lower_question))
        assert _TEN_DIGIT_EPOCH.search(open_lower) is None

    def test_mass_after_an_open_upper_bound_means_not_by_then(
        self, q500: DateQuestion, test_llm: GeneralLlm, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The modal Mantic date shape: a forecaster who puts 40% of the mass after the window's
        end is saying the event probably does not happen by then. That mass must survive the
        guarded build as ``1 - cdf[-1]`` and show up on the member line."""
        caplog.set_level(logging.INFO, logger="metaculus_bot")
        epoch = as_epoch_question(q500)
        start = datetime(2026, 7, 1, tzinfo=UTC)
        after_window = q500.upper_bound + timedelta(days=60)
        declared = _spread_over(start, after_window)
        percentiles = [
            Percentile(percentile=float(key), value=to_epoch(parse_forecast_date(value)))
            for key, value in declared.items()
        ]

        prediction = build_guarded_numeric_distribution(percentiles, epoch, model_name=test_llm.model)

        assert prediction.is_date is True
        heights = cdf_heights(prediction)
        assert len(heights) == epoch.cdf_size
        assert heights[0] == 0.0  # closed lower bound
        assert 0.3 < 1.0 - heights[-1] <= 0.999
        (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("MEMBER_FORECAST:")]
        assert " qtype=date " in line
        oor_high = float(line.rsplit("oor_high=", 1)[1].split()[0])
        assert oor_high == pytest.approx(1.0 - heights[-1], abs=1e-6)

    def test_every_percentile_on_one_day_publishes_with_the_mass_in_that_day(
        self, q651: DateQuestion, test_llm: GeneralLlm, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The date prompt invites this shape and one-day bins can express it. Before the
        outcome-space carve-out in ``apply_cluster_spreading`` the identical values
        reached the unit-mismatch guard with only the jitter epsilon between them and the member
        was dropped; the gap between "dropped" and "96% on the right day" was one differing
        percentile."""
        caplog.set_level(logging.WARNING, logger="metaculus_bot.numeric.pipeline")
        epoch = as_epoch_question(q651)
        september_16 = to_epoch(parse_forecast_date("2026-09-16"))
        percentiles = [Percentile(percentile=p, value=september_16) for p in STANDARD_PERCENTILES]

        prediction = build_guarded_numeric_distribution(percentiles, epoch, model_name=test_llm.model)

        heights = cdf_heights(prediction)
        mass = np.diff(heights)
        assert len(heights) == epoch.cdf_size
        assert int(np.argmax(mass)) == 8
        assert mass[8] > 0.95
        assert_server_accepts_cdf(heights, cdf_size=epoch.cdf_size, open_lower=False, open_upper=False)
        (line,) = [
            r.getMessage() for r in caplog.records if r.getMessage().startswith("NUMERIC_DEGENERATE_DECLARATION:")
        ]
        assert " n_unique=1 " in line
        assert line.endswith(" spread_applied=true")

    @pytest.mark.parametrize(
        ("open_edge", "terminal_bin"),
        [("lower", 0), ("upper", 11)],
        ids=["open_lower", "open_upper"],
    )
    def test_every_percentile_on_an_open_bound_publishes_with_the_mass_in_the_terminal_bin(
        self, open_edge: str, terminal_bin: int, test_llm: GeneralLlm
    ) -> None:
        """A forecaster who writes the bound's own timestamp at every percentile puts all mass
        in the terminal bin, where the bound value buckets. The symmetric spread used to put
        half the values past an OPEN bound and the build published ``cdf[0] == 0.5``: a coin
        flip on "before the window" invented from a declaration that named nothing before it
        (codex second-opinion review, 2026-09)."""
        question = make_real_date_question(open_lower_bound=open_edge == "lower", open_upper_bound=open_edge == "upper")
        epoch = as_epoch_question(question)
        bound = epoch.lower_bound if open_edge == "lower" else epoch.upper_bound
        percentiles = [Percentile(percentile=p, value=bound) for p in STANDARD_PERCENTILES]

        prediction = build_guarded_numeric_distribution(percentiles, epoch, model_name=test_llm.model)

        heights = cdf_heights(prediction)
        mass = np.diff(heights)
        assert len(heights) == epoch.cdf_size
        out_of_range = heights[0] if open_edge == "lower" else 1.0 - heights[-1]
        assert out_of_range < 0.05, out_of_range  # the structural 0.01 of a P1 on the edge, never the invented 0.5
        assert int(np.argmax(mass)) == terminal_bin
        assert mass[terminal_bin] > 0.9
        assert_server_accepts_cdf(
            heights, cdf_size=epoch.cdf_size, open_lower=open_edge == "lower", open_upper=open_edge == "upper"
        )

    def test_every_percentile_one_day_before_a_closed_lower_bound_is_clamped_in_then_withheld_as_a_point_mass(
        self, test_llm: GeneralLlm, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A whole-set collapse exactly one day before a CLOSED lower bound, the tolerance edge of
        the clamp on a one-day grid. The spreader starts the plateau at the declared value, so the
        clamp, which runs after it, judges the declared distance and accepts it, folding all
        values onto the bound; the unit-mismatch guard then withholds that point mass, exactly as
        it did before the branch. No member has ever published from this shape."""
        caplog.set_level(logging.INFO, logger="metaculus_bot.numeric.bounds_clamping")
        epoch = as_epoch_question(make_real_date_question())
        percentiles = [Percentile(percentile=p, value=epoch.lower_bound - 86_400.0) for p in STANDARD_PERCENTILES]

        with pytest.raises(UnitMismatchError, match="tiny span"):
            build_guarded_numeric_distribution(percentiles, epoch, model_name=test_llm.model)

        clamped = [r for r in caplog.records if r.getMessage().startswith("Clamped lower for Q")]
        assert len(clamped) == len(STANDARD_PERCENTILES)

    def test_every_percentile_two_days_before_a_closed_lower_bound_is_dropped_as_a_scale_error(
        self, test_llm: GeneralLlm
    ) -> None:
        """Beyond the clamp's tolerance the whole-set collapse still raises: starting the plateau at
        the declared value, rather than pulling it inside the range, is what keeps a scale error
        visible to the clamp."""
        epoch = as_epoch_question(make_real_date_question())
        percentiles = [Percentile(percentile=p, value=epoch.lower_bound - 2 * 86_400.0) for p in STANDARD_PERCENTILES]

        with pytest.raises(ValueError, match="too far below lower bound"):
            build_guarded_numeric_distribution(percentiles, epoch, model_name=test_llm.model)

    def test_a_plateau_declared_before_an_open_lower_bound_keeps_its_below_range_mass(
        self, test_llm: GeneralLlm
    ) -> None:
        """The lower declared percentiles sit before the window opens, on an open lower bound:
        a real "probably before the window" declaration. The count-like spread caps the plateau at one bin, a
        full day centred six hours out, so 57% of it lies below the bound; the round-one
        translation rule pulled every plateau inside the range and published the structural 1%
        instead (codex re-check, 2026-09). A partial plateau with room from its neighbours keeps
        its symmetric spread under the pre-branch rule too."""
        epoch = as_epoch_question(make_real_date_question(open_lower_bound=True))
        day = 86_400.0
        values = [epoch.lower_bound - 0.25 * day] * (len(STANDARD_PERCENTILES) - 3) + [
            epoch.lower_bound + day,
            epoch.lower_bound + 6 * day,
            epoch.upper_bound,
        ]
        percentiles = [Percentile(percentile=p, value=v) for p, v in zip(STANDARD_PERCENTILES, values, strict=True)]

        prediction = build_guarded_numeric_distribution(percentiles, epoch, model_name=test_llm.model)

        heights = cdf_heights(prediction)
        assert heights[0] == pytest.approx(0.57, abs=0.01), heights[0]
        assert_server_accepts_cdf(heights, cdf_size=epoch.cdf_size, open_lower=True, open_upper=False)

    def test_a_plateau_one_day_before_a_closed_lower_bound_is_clamped_in_not_dropped(
        self, test_llm: GeneralLlm
    ) -> None:
        """The lower declared percentiles sit one day before a CLOSED lower bound, the clamp's
        tolerance edge on a one-day grid, then three in-range percentiles. The spreader's own clamp folds
        the part of the symmetric spread that lies below the bound onto the standoff before the
        pipeline's tolerance clamp runs, so nothing reaches that clamp outside its tolerance and
        the member publishes with its mass in the first bin."""
        epoch = as_epoch_question(make_real_date_question())
        day = 86_400.0
        values = [epoch.lower_bound - day] * (len(STANDARD_PERCENTILES) - 3) + [
            epoch.lower_bound + day,
            epoch.lower_bound + 6 * day,
            epoch.upper_bound - 0.5 * day,
        ]
        percentiles = [Percentile(percentile=p, value=v) for p, v in zip(STANDARD_PERCENTILES, values, strict=True)]

        prediction = build_guarded_numeric_distribution(percentiles, epoch, model_name=test_llm.model)

        heights = cdf_heights(prediction)
        mass = np.diff(heights)
        assert heights[0] == 0.0
        assert mass[0] > 0.85, mass[0]
        assert_server_accepts_cdf(heights, cdf_size=epoch.cdf_size, open_lower=False, open_upper=False)

    def test_the_fallback_distribution_of_a_201_grid_date_question_still_renders_dates(
        self, q500: DateQuestion, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A high-resolution date question (post 500's shape) takes the PCHIP path and lands in
        ``create_fallback_numeric_distribution`` on any build failure. ``is_date`` has to ride
        that path too, or the published comment renders ten-digit epoch floats on exactly the
        questions whose PCHIP build already failed."""
        epoch = as_epoch_question(q500)
        declared = _spread_over(datetime(2026, 7, 1, tzinfo=UTC), q500.upper_bound - timedelta(days=5))
        percentiles = [
            Percentile(percentile=float(key), value=to_epoch(parse_forecast_date(value)))
            for key, value in declared.items()
        ]
        sanitized, zero_point = sanitize_percentiles(percentiles, epoch)

        def _pchip_fails(*_args, **_kwargs):
            raise ValueError("forced PCHIP failure")

        monkeypatch.setattr("metaculus_bot.numeric.pipeline.generate_pchip_cdf_with_smoothing", _pchip_fails)

        prediction = build_numeric_distribution(sanitized, epoch, zero_point)

        assert type(prediction).__name__ == "BoundSafeNumericDistribution"
        assert prediction.is_date is True
        readable = NumericReport.make_readable_prediction(prediction)
        assert "2026-07-" in readable
        assert " UTC" in readable
        assert _TEN_DIGIT_EPOCH.search(readable) is None
        heights = cdf_heights(prediction)
        assert_server_accepts_cdf(heights, cdf_size=epoch.cdf_size, open_lower=False, open_upper=True)


class TestRoutingSites:
    def test_the_threshold_is_the_numeric_one(self, q651: DateQuestion) -> None:
        pipeline = AggregationPipeline(
            strategy=AggregationStrategy.CONDITIONAL_STACKING,
            stacker_llm=None,
            parser_llm=GeneralLlm(model="test-model"),
            stacking_spread_thresholds={"binary": 0.1, "mc": 0.2, "numeric": 0.3},
        )
        assert pipeline.get_threshold_for_question(q651) == 0.3

    def test_the_spread_is_measured_on_the_epoch_axis(
        self, q651: DateQuestion, september_16_members: list[NumericDistribution]
    ) -> None:
        spread = compute_spread(q651, september_16_members)
        assert 0.0 <= spread < CONDITIONAL_STACKING_NUMERIC_NORMALIZED_THRESHOLD

    def test_the_median_combine_keeps_the_date_axis(
        self, q651: DateQuestion, september_16_members: list[NumericDistribution]
    ) -> None:
        pipeline = AggregationPipeline(
            strategy=AggregationStrategy.CONDITIONAL_STACKING,
            stacker_llm=None,
            parser_llm=GeneralLlm(model="test-model"),
        )
        combined = pipeline._combine_by_type(
            cast(list[PredictionTypes], september_16_members), q651, AggregationStrategy.MEDIAN, error_context="test"
        )
        assert isinstance(combined, NumericDistribution)
        assert combined.is_date is True
        heights = cdf_heights(combined)
        assert len(heights) == as_epoch_question(q651).cdf_size
        assert heights[0] == 0.0
        assert heights[-1] == 1.0
        assert int(np.argmax(np.diff(heights))) == 8
        assert_server_accepts_cdf(
            heights, cdf_size=as_epoch_question(q651).cdf_size, open_lower=False, open_upper=False
        )

    def test_a_date_question_reads_the_numeric_stacking_gate(
        self, q651: DateQuestion, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every flag is off in prod; a date question must not be the one type that stacks anyway."""
        monkeypatch.delenv(NUMERIC_STACKING_ENABLED_ENV, raising=False)
        assert _type_gate_enabled(q651) is False
        monkeypatch.setenv(NUMERIC_STACKING_ENABLED_ENV, "true")
        assert _type_gate_enabled(q651) is True

    def test_the_conditional_verdict_skips_on_agreement_without_raising(
        self, q651: DateQuestion, september_16_members: list[NumericDistribution]
    ) -> None:
        pipeline = AggregationPipeline(
            strategy=AggregationStrategy.CONDITIONAL_STACKING,
            stacker_llm=None,
            parser_llm=GeneralLlm(model="test-model"),
            stacking_spread_thresholds={"numeric": CONDITIONAL_STACKING_NUMERIC_NORMALIZED_THRESHOLD},
        )
        reasoned = [
            ReasonedPrediction(prediction_value=member, reasoning="Model: m\n\nr") for member in september_16_members
        ]
        spread, threshold, skip_reason = _conditional_stacking_verdict(
            pipeline, q651, cast(list[ReasonedPrediction[PredictionTypes]], reasoned)
        )
        assert threshold == CONDITIONAL_STACKING_NUMERIC_NORMALIZED_THRESHOLD
        assert spread <= threshold
        assert skip_reason == "spread_below_threshold"


class TestTheForecaster:
    @pytest.mark.asyncio
    async def test_make_prediction_dispatches_to_the_date_runner(
        self, q651: DateQuestion, test_llm: GeneralLlm
    ) -> None:
        bot = make_e2e_bot(AggregationStrategy.CONDITIONAL_STACKING)
        stub = AsyncMock(return_value=ReasonedPrediction(prediction_value=0.0, reasoning="date reasoning"))
        with (
            patch.object(type(bot), "_run_forecast_on_date", new=stub),
            patch.object(type(bot), "_get_notepad", new=AsyncMock(return_value=MagicMock())),
        ):
            result = await bot._make_prediction(q651, "research", test_llm)
        stub.assert_awaited_once_with(q651, "research", test_llm, None)
        assert result.reasoning.startswith(f"Model: {test_llm.model}\n\n")

    @pytest.mark.asyncio
    async def test_the_aggregate_marker_names_the_date_grid(
        self, q651: DateQuestion, september_16_members: list[NumericDistribution], caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO, logger="metaculus_bot")
        bot = make_e2e_bot(AggregationStrategy.MEDIAN)
        aggregated = await bot._aggregate_predictions(cast(list[PredictionTypes], september_16_members), q651)
        assert isinstance(aggregated, NumericDistribution)
        assert aggregated.is_date is True
        (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("NUMERIC_AGGREGATE:")]
        marker = next(spec for spec in MARKER_SPECS if spec.name == "numeric_aggregate")
        match = marker.regex.search(line)
        assert match is not None
        fields = match.groupdict()
        assert fields["question"] == str(q651.id_of_question)
        assert fields["qtype"] == "date"
        assert int(fields["cdf_size"]) == as_epoch_question(q651).cdf_size
        assert float(fields["oor_low"]) == 0.0
        assert float(fields["oor_high"]) == 0.0
        assert fields["method"] == AggregationStrategy.MEDIAN.value


class TestGapFillV2:
    def test_the_brief_header_and_skeleton_render_dates(self, q651: DateQuestion) -> None:
        header = _question_header(q651)
        expected_bounds = _displayed_date_bounds(q651)
        assert q651.question_text in header
        assert all(bound in header for bound in expected_bounds)

        skeleton = _template_skeleton(q651)
        assert MARKET_SNAPSHOT_SECTION_HEADER in skeleton
        assert all(bound in skeleton for bound in expected_bounds)
        assert _TEN_DIGIT_EPOCH.search(skeleton) is None

    def test_the_open_upper_legacy_shape_renders_timestamps(self, q500: DateQuestion) -> None:
        header = _question_header(q500)
        assert q500.question_text in header
        assert all(bound in header for bound in _displayed_date_bounds(q500))

    def test_the_ghost_summary_reads_a_date_block_in_epoch_seconds(self) -> None:
        day = datetime(2026, 9, 16, tzinfo=UTC)
        declared = _spread_over(day + timedelta(hours=2), day + timedelta(hours=22))
        forecast = _parse_dry_run_forecast(_date_block(declared))
        assert forecast is not None
        assert forecast["qtype"] == "date"
        assert forecast["median"] == to_epoch(parse_forecast_date(declared["0.5"]))
        assert set(forecast["declared_percentiles"]) == set(STANDARD_PERCENTILES)


def _pmf_block(bin_probs: dict[str, float]) -> str:
    return "```json\n" + json.dumps({"question_type": "pmf", "bin_probs": bin_probs}) + "\n```\n"


def _per_bin_reasoning(bin_probs: dict[str, float]) -> str:
    return f"## Analysis\n\nThe session after the FOMC statement is the modal largest move.\n\n{_pmf_block(bin_probs)}"


@pytest.fixture
def q651_on_mantic(q651: DateQuestion) -> DateQuestion:
    """Post 651 on its own host; the recorded loader alone reads as a Metaculus question."""
    return on_mantic(q651)


class TestThePerBinRunner:
    """On its own host the date question takes the per-bin path (``elicit_per_bin`` is true).

    The whole runner with only the LLM stubbed: the prompt asks for one probability per calendar
    day, the ``pmf`` ladder reads the block on its first rung, and ``numeric.pmf_cdf`` builds the
    CDF straight from the declaration, with no percentile in sight. The percentile test
    above keeps the Metaculus-hosted copy on the percentile path, which is the platform gate.
    """

    @pytest.mark.asyncio
    async def test_run_date_forecast_builds_the_distribution_off_the_per_bin_block(
        self, q651_on_mantic: DateQuestion, test_llm: GeneralLlm, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO, logger="metaculus_bot")
        grid = pmf_grid(as_epoch_question(q651_on_mantic))
        weekend = {"2026-09-12", "2026-09-13", "2026-09-19"}
        trading_days = [label for label in grid.labels if label not in weekend]
        bin_probs = dict.fromkeys(grid.labels, 0.0)
        for label in trading_days:
            bin_probs[label] = 0.0125
        bin_probs["2026-09-16"] = 1.0 - 0.0125 * (len(trading_days) - 1)
        invoke = AsyncMock(return_value=_per_bin_reasoning(bin_probs))
        with (
            patch.object(test_llm, "invoke", new=invoke),
            patch("metaculus_bot.forecaster_runners.parse_structured", new=AsyncMock()) as parser,
        ):
            result = await run_date_forecast(q651_on_mantic, "research", test_llm, test_llm)

        prompt = invoke.call_args.args[0]
        assert '"question_type": "pmf"' in prompt
        assert all(f'"{label}"' in prompt for label in grid.labels)
        assert _TEN_DIGIT_EPOCH.search(prompt) is None
        parser.assert_not_called()  # the block rung read the declaration; no vote, no salvage

        prediction = result.prediction_value
        assert isinstance(prediction, NumericDistribution)
        assert prediction.is_date is True
        heights = cdf_heights(prediction)
        cdf_size = len(grid.labels) + 1
        assert len(heights) == cdf_size
        assert heights[0] == 0.0
        assert heights[-1] == 1.0
        assert_server_accepts_cdf(heights, cdf_size=cdf_size, open_lower=False, open_upper=False)
        mass = np.diff(heights)
        assert int(np.argmax(mass)) == 8
        assert mass[8] > 0.88
        for weekend_bin in (4, 5, 11):
            assert mass[weekend_bin] == pytest.approx(server_min_step(12), abs=2e-9)

        (member_line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("MEMBER_FORECAST:")]
        assert f"question={q651_on_mantic.id_of_question} " in member_line
        assert " qtype=date " in member_line
        assert member_line.endswith(" oor_low=0.000000 oor_high=0.000000 elicitation=pmf forecast_method=single_call")
        raw = json.loads(member_line.split(" raw=", 1)[1].split(" ", 1)[0])
        published = json.loads(member_line.split(" published=", 1)[1].split(" ", 1)[0])
        assert len(raw) == len(published) == len(grid.labels) + 2
        assert raw == [0.0, *(bin_probs[label] for label in grid.labels), 0.0]
        assert published[1:-1] == pytest.approx(mass.tolist())

        (rung_line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("EXTRACTION_RUNG:")]
        assert " qtype=pmf " in rung_line
        assert " rung=block " in rung_line

    def test_the_gate_is_the_host(self, q651: DateQuestion, q651_on_mantic: DateQuestion) -> None:
        assert elicit_per_bin(as_epoch_question(q651)) is False
        assert elicit_per_bin(as_epoch_question(q651_on_mantic)) is True
