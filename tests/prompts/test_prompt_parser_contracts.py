"""Behavioral checks for rendered forecast examples and the production parser."""

import re
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import DateQuestion, DiscreteQuestion
from pydantic import BaseModel

from metaculus_bot.constants import METACULUS_HOST
from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from metaculus_bot.numeric.date_axis import as_epoch_question
from metaculus_bot.numeric.pmf_grid import PMF_ABOVE_RANGE_KEY, PMF_BELOW_RANGE_KEY, pmf_grid
from metaculus_bot.numeric.utils import bound_messages, pmf_bound_messages
from metaculus_bot.prompts import (
    asknews_summarizer_prompt,
    binary_prompt,
    date_prompt,
    multiple_choice_prompt,
    numeric_prompt,
    pmf_prompt,
    web_research_prompt,
)
from metaculus_bot.research.agentic.driver_prompt import build_system_prompt, build_user_brief
from metaculus_bot.structured_output_schema import (
    BinaryStructured,
    BlockType,
    DateStructured,
    MultipleChoiceStructured,
    NumericStructured,
    PmfStructured,
    parse_structured_block,
)

_ParsedBlock = TypeVar("_ParsedBlock", bound=BaseModel)
_AS_OF = datetime(2026, 12, 4, tzinfo=UTC)
_PAGE_URL = f"https://www.{METACULUS_HOST}/questions/643/"


def _question_fields(question_text: str) -> dict[str, Any]:
    return {
        "id_of_post": 643,
        "id_of_question": 643,
        "page_url": _PAGE_URL,
        "question_text": question_text,
        "background_info": "The agency publishes quarterly reports on its public website.",
        "resolution_criteria": "Resolves by the number of reports published during 2027.",
        "fine_print": "Only reports issued by the agency count.",
        "open_time": _AS_OF - timedelta(days=30),
        "scheduled_resolution_time": _AS_OF + timedelta(days=365),
        "api_json": {"question": {}},
    }


def _binary_question() -> BinaryQuestion:
    return BinaryQuestion(
        **_question_fields("Will the agency publish at least one report during 2027?"),
    )


def _multiple_choice_question(options: list[str] | None = None) -> MultipleChoiceQuestion:
    return MultipleChoiceQuestion(
        **_question_fields("Which agency will publish the first quarterly report in 2027?"),
        options=options if options is not None else ["Central Office", "Regional Office", "Neither office"],
    )


def _numeric_question(*, open_lower_bound: bool = False, open_upper_bound: bool = False) -> NumericQuestion:
    return NumericQuestion(
        **_question_fields("How many quarterly reports will the agency publish during 2027?"),
        lower_bound=0,
        upper_bound=20,
        open_lower_bound=open_lower_bound,
        open_upper_bound=open_upper_bound,
        unit_of_measure="reports",
        cdf_size=201,
    )


def _date_question() -> DateQuestion:
    lower_bound = datetime(2027, 1, 1, tzinfo=UTC)
    upper_bound = datetime(2028, 1, 1, tzinfo=UTC)
    fields = _question_fields("On what date will the agency publish its first 2027 report?")
    fields["api_json"] = {
        "question": {
            "date_granularity": "",
            "scaling": {"nominal_min": lower_bound.timestamp(), "nominal_max": upper_bound.timestamp()},
        }
    }
    return DateQuestion(
        **fields,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        open_lower_bound=False,
        open_upper_bound=False,
        cdf_size=201,
    )


def _discrete_question(*, open_lower_bound: bool = False, open_upper_bound: bool = True) -> DiscreteQuestion:
    return DiscreteQuestion(
        **_question_fields("How many quarterly reports will the agency publish during 2027?"),
        lower_bound=-0.5,
        upper_bound=20.5,
        open_lower_bound=open_lower_bound,
        open_upper_bound=open_upper_bound,
        unit_of_measure="reports",
        cdf_size=22,
        nominal_lower_bound=0,
        nominal_upper_bound=20,
    )


def _parse_prompt[T: BaseModel](prompt: str, question_type: BlockType, model: type[T]) -> T:
    _assert_formatted_prompt(prompt)
    parsed = parse_structured_block(prompt, question_type)
    assert isinstance(parsed, model)
    return parsed


def _assert_formatted_prompt(prompt: str) -> None:
    _assert_no_unfilled_placeholders(prompt)
    lines = prompt.splitlines()
    section_starts = [
        index for index, line in enumerate(lines) if line.strip().startswith("──") and line.strip().endswith("──")
    ]
    section_ends = [*section_starts[1:], len(lines)]
    assert section_starts
    assert all(
        any(line.strip() for line in lines[start + 1 : end])
        for start, end in zip(section_starts, section_ends, strict=True)
    )


def _assert_no_unfilled_placeholders(prompt: str) -> None:
    assert not re.search(r"\{[A-Za-z_][A-Za-z0-9_]*\}", prompt)


def test_binary_prompt_example_round_trips_through_production_parser() -> None:
    parsed = _parse_prompt(
        binary_prompt(_binary_question(), research="The agency's annual plan schedules four reports."),
        "binary",
        BinaryStructured,
    )

    assert 0 <= parsed.posterior_prob <= 1


def test_multiple_choice_prompt_example_uses_question_options_in_parseable_schema() -> None:
    question = _multiple_choice_question()
    parsed = _parse_prompt(
        multiple_choice_prompt(question, research="The publication schedule is not yet settled."),
        "multiple_choice",
        MultipleChoiceStructured,
    )

    assert set(parsed.option_probs) == set(question.options)


def test_multiple_choice_prompt_round_trips_options_with_json_special_characters() -> None:
    options = ['A "quoted" option', r"A path \ with a slash", "An option\nacross lines"]
    question = _multiple_choice_question(options)
    parsed = _parse_prompt(
        multiple_choice_prompt(question, research="The answer could be any listed outcome."),
        "multiple_choice",
        MultipleChoiceStructured,
    )

    assert set(parsed.option_probs) == set(options)


def test_numeric_prompt_example_round_trips_through_production_parser() -> None:
    question = _numeric_question()
    upper_message, lower_message = bound_messages(question)
    parsed = _parse_prompt(
        numeric_prompt(
            question,
            research="The current annual plan lists four quarterly reports.",
            lower_bound_message=lower_message,
            upper_bound_message=upper_message,
        ),
        "numeric",
        NumericStructured,
    )

    assert parsed.declared_percentiles
    assert set(parsed.declared_percentiles) == set(STANDARD_PERCENTILES)
    values = list(parsed.declared_percentiles.values())
    assert values == sorted(values)


@pytest.mark.parametrize(
    ("open_lower_bound", "open_upper_bound"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_numeric_prompt_emits_structured_tail_fields_for_open_bounds(
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> None:
    question = _numeric_question(open_lower_bound=open_lower_bound, open_upper_bound=open_upper_bound)
    upper_message, lower_message = bound_messages(question)
    parsed = _parse_prompt(
        numeric_prompt(
            question,
            research="The annual plan lists four reports, with possible additions.",
            lower_bound_message=lower_message,
            upper_bound_message=upper_message,
        ),
        "numeric",
        NumericStructured,
    )

    assert (parsed.prob_below_lower_bound is not None) is open_lower_bound
    assert (parsed.prob_above_upper_bound is not None) is open_upper_bound


def test_discrete_numeric_prompt_uses_percentile_forecast_schema() -> None:
    question = _discrete_question()
    upper_message, lower_message = bound_messages(question)
    parsed = _parse_prompt(
        numeric_prompt(
            question,
            research="The annual plan lists four quarterly reports.",
            lower_bound_message=lower_message,
            upper_bound_message=upper_message,
        ),
        "numeric",
        NumericStructured,
    )

    assert parsed.declared_percentiles
    assert set(parsed.declared_percentiles) == set(STANDARD_PERCENTILES)


def test_discrete_prompt_example_round_trips_as_a_valid_probability_mass_function() -> None:
    question = _discrete_question()
    upper_message, lower_message = pmf_bound_messages(question)
    parsed = _parse_prompt(
        pmf_prompt(
            question,
            research="The annual plan lists four quarterly reports, with possible additions.",
            lower_bound_message=lower_message,
            upper_bound_message=upper_message,
        ),
        "pmf",
        PmfStructured,
    )

    assert parsed.bin_probs
    assert tuple(parsed.bin_probs) == pmf_grid(question).keys
    assert sum(parsed.bin_probs.values()) == pytest.approx(1)


@pytest.mark.parametrize(
    ("open_lower_bound", "open_upper_bound"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_discrete_prompt_bin_keys_track_open_bounds(
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> None:
    question = _discrete_question(open_lower_bound=open_lower_bound, open_upper_bound=open_upper_bound)
    upper_message, lower_message = pmf_bound_messages(question)
    parsed = _parse_prompt(
        pmf_prompt(
            question,
            research="The annual plan lists four quarterly reports, with possible additions.",
            lower_bound_message=lower_message,
            upper_bound_message=upper_message,
        ),
        "pmf",
        PmfStructured,
    )

    assert tuple(parsed.bin_probs) == pmf_grid(question).keys
    assert (PMF_BELOW_RANGE_KEY in parsed.bin_probs) is question.open_lower_bound
    assert (PMF_ABOVE_RANGE_KEY in parsed.bin_probs) is question.open_upper_bound
    assert parsed.bin_probs


def test_date_prompt_example_round_trips_through_production_parser() -> None:
    question = _date_question()
    upper_message, lower_message = bound_messages(as_epoch_question(question), stated_tail_fields=True)
    parsed = _parse_prompt(
        date_prompt(
            question,
            research="The agency's schedule places the first report in 2027.",
            lower_bound_message=lower_message,
            upper_bound_message=upper_message,
        ),
        "date",
        DateStructured,
    )

    values = list(parsed.declared_percentiles.values())
    assert set(parsed.declared_percentiles) == set(STANDARD_PERCENTILES)
    assert values == sorted(values)

    epoch_question = as_epoch_question(question)
    epoch_upper_message, epoch_lower_message = bound_messages(epoch_question, stated_tail_fields=True)
    epoch_parsed = _parse_prompt(
        date_prompt(
            epoch_question,
            research="The agency's schedule places the first report in 2027.",
            lower_bound_message=epoch_lower_message,
            upper_bound_message=epoch_upper_message,
        ),
        "date",
        DateStructured,
    )
    assert epoch_parsed.declared_percentiles == parsed.declared_percentiles


@pytest.mark.parametrize(
    ("question_factory", "question_type", "model"),
    [
        pytest.param(_binary_question, "binary", BinaryStructured, id="binary"),
        pytest.param(_multiple_choice_question, "multiple_choice", MultipleChoiceStructured, id="multiple-choice"),
        pytest.param(_numeric_question, "numeric", NumericStructured, id="numeric"),
        pytest.param(_date_question, "date", DateStructured, id="date"),
    ],
)
def test_driver_brief_formats_a_parseable_forecast_skeleton(
    question_factory: Any,
    question_type: BlockType,
    model: type[BaseModel],
) -> None:
    question = question_factory()
    question.resolution_criteria = ""
    question.fine_print = ""
    bundle = "Current briefing sentinel: the agency scheduled four reports."

    brief = build_user_brief(question, bundle)
    assert question.question_text in brief
    assert bundle in brief
    sections = _markdown_section_bodies(brief)
    assert sections
    assert all(section.strip() for section in sections)
    _parse_prompt(brief, question_type, model)


def test_driver_system_prompt_fills_its_date_placeholder() -> None:
    system_prompt = build_system_prompt("2026-12-04")

    assert "2026-12-04" in system_prompt
    _assert_no_unfilled_placeholders(system_prompt)


def test_web_research_prompt_formats_question_criteria_fine_print_and_options() -> None:
    question_text = "Which agency will publish the first quarterly report?"
    resolution_criteria = "Count reports in the agency's public release archive."
    fine_print = "Only releases dated during 2027 count."
    options = ["Central Office", "Regional Office", "Neither office"]

    prompt = web_research_prompt(
        question_text,
        resolution_criteria=resolution_criteria,
        fine_print=fine_print,
        options=options,
    )

    for value in (question_text, resolution_criteria, fine_print, *options):
        assert value in prompt
    _assert_no_unfilled_placeholders(prompt)


def test_asknews_summarizer_formats_all_question_arguments_and_research() -> None:
    values = (
        "Which agency will publish the first quarterly report?",
        "Count reports in the agency's public release archive.",
        "Only releases dated during 2027 count.",
        "2026-12-04",
        "The release calendar lists four quarterly reports.",
    )
    options = ["Central Office", "Regional Office", "Neither office"]

    prompt = asknews_summarizer_prompt(
        question_text=values[0],
        resolution_criteria=values[1],
        fine_print=values[2],
        open_date=values[3],
        research=values[4],
        options=options,
    )

    for value in (*values, *options):
        assert value in prompt
    _assert_no_unfilled_placeholders(prompt)


def _markdown_section_bodies(markdown: str) -> list[str]:
    lines = markdown.splitlines()
    heading_indexes = [index for index, line in enumerate(lines) if line.startswith("## ")]
    return [
        "\n".join(lines[start + 1 : end])
        for start, end in zip(heading_indexes, [*heading_indexes[1:], len(lines)], strict=True)
    ]


@pytest.mark.parametrize(
    ("question_factory", "prompt_builder"),
    [
        pytest.param(_binary_question, binary_prompt, id="binary"),
        pytest.param(_multiple_choice_question, multiple_choice_prompt, id="multiple-choice"),
    ],
)
def test_base_prompt_rejects_missing_open_time(question_factory: Any, prompt_builder: Any) -> None:
    question = question_factory()
    question.open_time = None

    with pytest.raises(AssertionError):
        prompt_builder(question, research="Current briefing sentinel.")


def test_numeric_prompt_rejects_missing_resolution_time() -> None:
    question = _numeric_question()
    question.scheduled_resolution_time = None

    with pytest.raises(AssertionError):
        numeric_prompt(question, research="Current briefing sentinel.", lower_bound_message="", upper_bound_message="")
