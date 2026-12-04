"""Scoring a bench reply the production way: the extraction ladder, the CDF build, the platform log score.

The three per-type paths mirror ``forecaster_runners`` minus its retries: the ladder reads the fenced block
(salvaging through the parser LLM when it must), a binary value is clamped as published, a ballot is
clamped and renormalized, and a percentile set goes through the runners' own guarded build (sanitizer,
CDF build, fail-shut unit-mismatch guard) before its CDF is scored.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from forecasting_tools import BinaryQuestion, GeneralLlm, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import MetaculusQuestion, OutOfBoundsResolution

from metaculus_bot.constants import BINARY_PROB_MAX, BINARY_PROB_MIN
from metaculus_bot.forecaster_runners import (
    binary_prediction_from_reply,
    mc_prediction_from_reply,
    numeric_prediction_from_reply,
)
from metaculus_bot.forecaster_runners import (
    resolve_discrete_vote as extract_discrete_vote,
)
from metaculus_bot.member_forecast import option_vector
from metaculus_bot.scoring_common import binary_log_score, mc_log_score, numeric_log_score

Resolution = bool | float | OutOfBoundsResolution | str

STATUS_SCORED = "scored"
STATUS_EXTRACTION_FAILED = "extraction_failed"
STATUS_BUILD_FAILED = "build_failed"
STATUS_UNIT_MISMATCH = "unit_mismatch"
STATUS_API_ERROR = "api_error"
STATUS_SKIPPED_SPEND_CAP = "skipped_spend_cap"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _canonical_option(value: str) -> Decimal | str:
    stripped = value.strip()
    try:
        number = Decimal(stripped)
    except InvalidOperation:
        return stripped
    return number if number.is_finite() else stripped


def resolve_mc_option(resolution: str, options: Sequence[str]) -> str | None:
    if resolution in options:
        return resolution
    canonical = _canonical_option(resolution)
    matches = [option for option in options if _canonical_option(option) == canonical]
    if len(matches) > 1:
        raise ValueError(f"multiple options match resolution {resolution!r}")
    return matches[0] if matches else None


def typed_resolution(pair: dict[str, Any], question: MetaculusQuestion) -> Resolution:
    """Convert the parsed dataset resolution to the representation used by production scoring."""
    parsed = pair["resolution_parsed"]
    question_id = pair["question_id"]
    if isinstance(question, BinaryQuestion):
        if not isinstance(parsed, bool):
            raise ValueError(f"binary question {question_id} resolution is {parsed!r}, not a bool")
        return parsed
    if isinstance(question, MultipleChoiceQuestion):
        if not isinstance(parsed, str):
            raise ValueError(f"question {question_id} has non-string multiple-choice resolution {parsed!r}")
        option = resolve_mc_option(parsed, question.options)
        if option is None:
            raise ValueError(f"question {question_id} resolved {parsed!r}, not one of {question.options}")
        return option
    if isinstance(parsed, bool) or not isinstance(parsed, (int, float, str)):
        raise ValueError(f"numeric question {question_id} resolution is {parsed!r}")
    if isinstance(parsed, str):
        return OutOfBoundsResolution(parsed)
    return float(parsed)


def resolution_label(resolution: Resolution) -> str:
    return resolution.value if isinstance(resolution, OutOfBoundsResolution) else str(resolution)


def _resolution_float(question: NumericQuestion, resolution: float | OutOfBoundsResolution) -> float:
    """An out-of-bounds resolution lands one unit past the bound, on the scoring axis."""
    if resolution is OutOfBoundsResolution.ABOVE_UPPER_BOUND:
        return question.upper_bound + 1.0
    if resolution is OutOfBoundsResolution.BELOW_LOWER_BOUND:
        return question.lower_bound - 1.0
    return float(resolution)


def publish_binary(prob: float) -> float:
    """The probability as the runner publishes it: clamped to the platform's binary range."""
    return max(BINARY_PROB_MIN, min(BINARY_PROB_MAX, prob))


def score_binary(prob: float, outcome: bool) -> float:
    return binary_log_score(publish_binary(prob), outcome)


def score_mc(vector: Sequence[float], options: Sequence[str], correct: str) -> float:
    return mc_log_score(list(vector), list(options).index(correct))


def score_numeric(cdf: Sequence[float], question: NumericQuestion, resolution: float | OutOfBoundsResolution) -> float:
    return numeric_log_score(
        list(cdf),
        _resolution_float(question, resolution),
        question.lower_bound,
        question.upper_bound,
        open_lower_bound=question.open_lower_bound,
        open_upper_bound=question.open_upper_bound,
        zero_point=question.zero_point,
    )


def score_published(published: dict[str, Any], question: MetaculusQuestion, resolution: Resolution) -> float:
    """The score of the forecast the bot actually published, the reference level beside the bench arms."""
    if isinstance(question, BinaryQuestion):
        assert isinstance(resolution, bool)
        return score_binary(float(published["prob_yes"]), resolution)
    values = [float(v) for v in published["forecast_values"]]
    if isinstance(question, MultipleChoiceQuestion):
        assert isinstance(resolution, str)
        return score_mc(values, question.options, resolution)
    assert isinstance(question, NumericQuestion)
    assert not isinstance(resolution, (bool, str))
    return score_numeric(values, question, resolution)


@dataclass(frozen=True)
class Scored:
    """A reply's score, the value it was scored on, and which ladder rung recovered that value."""

    score: float
    forecast: Any
    rung: str
    block_present: bool
    cdf: list[float] | None = None
    stated_percentiles: list[list[float]] | None = None
    discrete_vote: bool | None = None


async def _score_binary_reply(
    question: BinaryQuestion, outcome: bool, text: str, parser_llm: GeneralLlm, *, model_name: str
) -> Scored:
    result = await binary_prediction_from_reply(question, text, parser_llm, model_name=model_name)
    return Scored(binary_log_score(result.prediction, outcome), result.prediction, result.rung, result.block_present)


async def _score_mc_reply(
    question: MultipleChoiceQuestion, correct: str, text: str, parser_llm: GeneralLlm, *, model_name: str
) -> Scored:
    result = await mc_prediction_from_reply(question, text, parser_llm, model_name=model_name)
    vector = option_vector(result.prediction)
    return Scored(score_mc(vector, question.options, correct), vector, result.rung, result.block_present)


async def _score_numeric_reply(
    question: NumericQuestion,
    resolution: float | OutOfBoundsResolution,
    text: str,
    parser_llm: GeneralLlm,
    *,
    model_name: str,
    resolve_discrete_vote: bool,
) -> Scored:
    """The ``forecast`` recorded is the distribution's own declaration: the sanitized percentiles on the
    201-point grid, the value-axis CDF on a coarser one (``numeric.pipeline._build_discrete_distribution``)."""
    vote = (
        await extract_discrete_vote(text, parser_llm, model_name=model_name, qid=question.id_of_question)
        if resolve_discrete_vote
        else None
    )
    result = await numeric_prediction_from_reply(question, text, parser_llm, model_name=model_name)
    cdf = [float(point.percentile) for point in result.prediction.get_cdf()]
    declared = [[float(p.percentile), float(p.value)] for p in result.prediction.declared_percentiles]
    stated_percentiles = [[float(point.percentile), float(point.value)] for point in result.stated_percentiles]
    return Scored(
        score_numeric(cdf, question, resolution),
        declared,
        result.rung,
        result.block_present,
        cdf,
        stated_percentiles,
        vote,
    )


async def score_reply(
    question: MetaculusQuestion,
    resolution: Resolution,
    text: str,
    parser_llm: GeneralLlm,
    *,
    model_name: str,
    resolve_discrete_vote: bool = False,
) -> Scored:
    """Run the extraction ladder on the reply and score the value it recovers, the production way per type.

    Raises ``ValueExtractionError`` when every rung fails, ``UnitMismatchError`` when the guard trips, and
    ``ValueError`` when the sanitizer or the CDF build rejects the declaration; the caller records each as a
    row status.
    """
    if isinstance(question, BinaryQuestion):
        assert isinstance(resolution, bool)
        return await _score_binary_reply(question, resolution, text, parser_llm, model_name=model_name)
    if isinstance(question, MultipleChoiceQuestion):
        assert isinstance(resolution, str)
        return await _score_mc_reply(question, resolution, text, parser_llm, model_name=model_name)
    assert isinstance(question, NumericQuestion)
    assert not isinstance(resolution, (bool, str))
    return await _score_numeric_reply(
        question, resolution, text, parser_llm, model_name=model_name, resolve_discrete_vote=resolve_discrete_vote
    )
