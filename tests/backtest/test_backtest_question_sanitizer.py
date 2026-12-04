"""Archived questions are sanitized before prompting."""

from datetime import datetime

import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion
from forecasting_tools.data_models.questions import QuestionState

from metaculus_bot.backtest.manifest import _usable_resolution, prepare_question_for_backtest
from metaculus_bot.backtest.reply_scoring import typed_resolution
from metaculus_bot.prompts import binary_prompt


@pytest.fixture
def binary_question_yes() -> BinaryQuestion:
    return BinaryQuestion(
        question_text="Will it rain tomorrow?",
        id_of_question=1,
        resolution_string="yes",
        community_prediction_at_access_time=0.7,
        state=QuestionState.RESOLVED,
        api_json={},
    )


def test_prepare_sets_state_open(binary_question_yes: BinaryQuestion):
    clean = prepare_question_for_backtest(binary_question_yes)
    assert clean.state == QuestionState.OPEN


def test_prepare_clears_resolution(binary_question_yes: BinaryQuestion):
    clean = prepare_question_for_backtest(binary_question_yes)
    assert clean.resolution_string is None
    assert clean.actual_resolution_time is None


def test_prepare_blanks_background_info_to_an_empty_string():
    """None would be printed as the word "None" under "Question background:" in every forecaster prompt."""
    question = BinaryQuestion(
        question_text="Will it rain tomorrow?",
        id_of_question=1,
        resolution_string="yes",
        state=QuestionState.RESOLVED,
        api_json={},
        background_info="Some background info",
        resolution_criteria="Resolves yes if it rains.",
        fine_print="",
        open_time=datetime(2026, 10, 1),
        scheduled_resolution_time=datetime(2026, 11, 1),
    )
    clean = prepare_question_for_backtest(question)
    assert isinstance(clean, BinaryQuestion)
    assert clean.background_info == ""
    prompt = binary_prompt(clean, "research")
    background_section = prompt.split("Question background:")[1].split("This question's outcome")[0]
    assert background_section.strip() == ""


def test_prepare_is_deep_copy(binary_question_yes: BinaryQuestion):
    clean = prepare_question_for_backtest(binary_question_yes)
    clean.question_text = "MODIFIED"
    assert binary_question_yes.question_text == "Will it rain tomorrow?"


@pytest.mark.parametrize(
    ("resolution", "options", "expected"),
    [
        ("3.0", ["0", "3", "No Decision"], "3"),
        ("3", ["0.0", "3.0", "No Decision"], "3.0"),
        ("No Decision", ["0", "3", "No Decision"], "No Decision"),
    ],
)
def test_numeric_multiple_choice_resolution_matches_option(resolution, options, expected) -> None:
    question = MultipleChoiceQuestion(question_text="Which value?", id_of_question=1, options=options, api_json={})
    row = {
        "question_id": 1,
        "type": "multiple_choice",
        "options": options,
        "resolution_raw": resolution,
        "resolution_parsed": resolution,
    }
    assert _usable_resolution(row)
    assert typed_resolution(row, question) == expected


@pytest.mark.parametrize("qtype", ["date", "conditional"])
def test_manifest_excludes_unsupported_question_types(qtype: str) -> None:
    assert not _usable_resolution({"type": qtype, "resolution_raw": "2026-06-01", "resolution_parsed": "2026-06-01"})


def test_ambiguous_numeric_multiple_choice_resolution_raises() -> None:
    row = {"type": "multiple_choice", "options": ["3", "3.0"], "resolution_raw": "3.00", "resolution_parsed": "3.00"}
    with pytest.raises(ValueError, match="multiple options match"):
        _usable_resolution(row)
