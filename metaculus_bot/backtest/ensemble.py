"""Recompute cross-pollination aggregates and scores from saved call rows."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import cast

from forecasting_tools import BinaryQuestion, GeneralLlm, MultipleChoiceQuestion, PredictedOptionList
from forecasting_tools.data_models.data_organizer import PredictionTypes
from forecasting_tools.data_models.multiple_choice_report import PredictedOption
from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile
from forecasting_tools.data_models.questions import MetaculusQuestion, NumericQuestion

from metaculus_bot.aggregation_pipeline import AggregationPipeline
from metaculus_bot.aggregation_strategies import (
    AggregationStrategy,
    combine_binary_predictions,
    combine_multiple_choice_predictions,
    combine_numeric_predictions,
)
from metaculus_bot.backtest.reply_scoring import (
    Resolution,
    publish_binary,
    score_binary,
    score_mc,
    score_numeric,
)
from metaculus_bot.numeric.out_of_range_floor import floor_published_tails
from metaculus_bot.numeric.pchip_cdf import build_cdf_value_grid
from metaculus_bot.numeric.pchip_processing import create_pchip_numeric_distribution
from metaculus_bot.numeric.validation import resolve_zero_point


def distribution_from_cdf(cdf: Sequence[float], question: NumericQuestion) -> NumericDistribution:
    zero_point = resolve_zero_point(question)
    values = build_cdf_value_grid(question.lower_bound, question.upper_bound, zero_point, len(cdf))
    percentiles = [
        Percentile(percentile=float(probability), value=float(value))
        for probability, value in zip(cdf, values, strict=True)
    ]
    return create_pchip_numeric_distribution(list(map(float, cdf)), percentiles, question, zero_point)


def _option_list(question: MultipleChoiceQuestion, forecast: Sequence[float]) -> PredictedOptionList:
    if len(question.options) != len(forecast):
        raise ValueError(f"question {question.id_of_question}: forecast length differs from option count")
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=option, probability=float(probability))
            for option, probability in zip(question.options, forecast, strict=True)
        ]
    )


def median_forecast(question: MetaculusQuestion, forecasts: Sequence[float | list[float]]) -> float | list[float]:
    if not forecasts:
        raise ValueError(f"question {question.id_of_question}: cannot aggregate an empty panel")
    strategy = AggregationStrategy.MEDIAN
    if isinstance(question, BinaryQuestion):
        values = []
        for forecast in forecasts:
            if isinstance(forecast, list):
                raise TypeError(f"question {question.id_of_question}: binary forecast must be a scalar")
            values.append(float(forecast))
        return publish_binary(combine_binary_predictions(values, strategy))
    if isinstance(question, MultipleChoiceQuestion):
        ballots = [_option_list(question, cast(list[float], forecast)) for forecast in forecasts]
        combined = combine_multiple_choice_predictions(ballots, strategy)
        return [float(option.probability) for option in combined.predicted_options]
    if isinstance(question, NumericQuestion):
        distributions = [distribution_from_cdf(cast(list[float], forecast), question) for forecast in forecasts]
        combined = combine_numeric_predictions(distributions, question, strategy)
        return [float(point.percentile) for point in combined.get_cdf()]
    raise TypeError(f"unsupported question class {type(question).__name__}")


def mean_forecast(question: MetaculusQuestion, forecasts: Sequence[float | list[float]]) -> float | list[float]:
    if not forecasts:
        raise ValueError(f"question {question.id_of_question}: cannot aggregate an empty panel")
    first = forecasts[0]
    if isinstance(first, list):
        if any(not isinstance(forecast, list) or len(forecast) != len(first) for forecast in forecasts):
            raise ValueError(f"question {question.id_of_question}: ensemble forecast lists must have equal lengths")
        return [statistics.fmean(cast(list[float], forecast)[i] for forecast in forecasts) for i in range(len(first))]
    if any(isinstance(forecast, list) for forecast in forecasts):
        raise ValueError(f"question {question.id_of_question}: ensemble forecast types differ")
    return statistics.fmean(cast(float, forecast) for forecast in forecasts)


def production_forecast(
    question: MetaculusQuestion,
    forecasts: Sequence[float | list[float]],
    discrete_votes: Sequence[bool | None],
    *,
    parser_llm: GeneralLlm,
) -> float | list[float]:
    if not forecasts:
        raise ValueError("cannot aggregate an empty panel")
    qid = question.id_of_question
    assert qid is not None
    pipeline = AggregationPipeline(AggregationStrategy.CONDITIONAL_STACKING, None, parser_llm)
    pipeline.discrete_integer_votes[qid].extend(vote for vote in discrete_votes if vote is not None)
    pipeline.register_expected_base_combine(question)
    if len(forecasts) == 1 and isinstance(question, BinaryQuestion):
        pipeline.skip_reasons[qid] = "single_forecaster"
    predictions: list[PredictionTypes]
    if isinstance(question, BinaryQuestion):
        predictions = [cast(float, value) for value in forecasts]
    elif isinstance(question, MultipleChoiceQuestion):
        predictions = [_option_list(question, cast(list[float], value)) for value in forecasts]
    elif isinstance(question, NumericQuestion):
        predictions = [distribution_from_cdf(cast(list[float], value), question) for value in forecasts]
    else:
        raise TypeError(f"unsupported question class {type(question).__name__}")
    combined = pipeline.base_combine(predictions, question)
    if isinstance(combined, (int, float)):
        return float(combined)
    if isinstance(combined, PredictedOptionList):
        return [float(option.probability) for option in combined.predicted_options]
    assert isinstance(combined, NumericDistribution)
    published = floor_published_tails(combined, question).distribution
    return [float(point.percentile) for point in published.get_cdf()]


def score_forecast(question: MetaculusQuestion, resolution: Resolution, forecast: float | list[float]) -> float:
    if isinstance(question, BinaryQuestion):
        if isinstance(forecast, list):
            raise TypeError(f"question {question.id_of_question}: binary forecast must be a scalar")
        return score_binary(float(forecast), cast(bool, resolution))
    if isinstance(question, MultipleChoiceQuestion):
        return score_mc(cast(list[float], forecast), question.options, cast(str, resolution))
    if isinstance(question, NumericQuestion):
        if isinstance(resolution, (bool, str)):
            raise TypeError(f"question {question.id_of_question}: numeric resolution must be numeric or out of bounds")
        return score_numeric(cast(list[float], forecast), question, resolution)
    raise TypeError(f"unsupported question class {type(question).__name__}")
