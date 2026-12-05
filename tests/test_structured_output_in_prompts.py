from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock

from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion

from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from metaculus_bot.prompts import binary_prompt, multiple_choice_prompt, numeric_prompt
from metaculus_bot.structured_output_schema import (
    BinaryStructured,
    MultipleChoiceStructured,
    NumericStructured,
    parse_structured_block,
)
from tests.conftest import make_mock_numeric_question

# All three prompts call _forecasting_window_str(question) which asserts on
# open_time / scheduled_resolution_time. Populate in every fixture.
_OPEN = datetime.now() - timedelta(days=30)
_RESOLVE = datetime.now() + timedelta(days=365)


def _make_binary_q() -> BinaryQuestion:
    q = MagicMock(spec=BinaryQuestion)
    q.question_text = "Will X happen?"
    q.background_info = "bg"
    q.resolution_criteria = "rc"
    q.fine_print = ""
    q.open_time = _OPEN
    q.scheduled_resolution_time = _RESOLVE
    q.page_url = "https://www.metaculus.com/questions/1/"
    q.api_json = {"question": {}}
    return q


def _make_mc_q() -> MultipleChoiceQuestion:
    q = MagicMock(spec=MultipleChoiceQuestion)
    q.question_text = "Which color?"
    q.options = ["Red", "Blue", "Green"]
    q.background_info = "bg"
    q.resolution_criteria = "rc"
    q.fine_print = ""
    q.open_time = _OPEN
    q.scheduled_resolution_time = _RESOLVE
    q.page_url = "https://www.metaculus.com/questions/2/"
    q.api_json = {"question": {}}
    return q


def _make_numeric_q() -> NumericQuestion:
    q = make_mock_numeric_question()
    q.open_time = _OPEN
    q.scheduled_resolution_time = _RESOLVE
    return q


class TestPromptExamples:
    def test_binary_example_round_trips(self):
        parsed = parse_structured_block(binary_prompt(_make_binary_q(), research="R"), "binary")
        assert isinstance(parsed, BinaryStructured)
        assert 0 <= parsed.posterior_prob <= 1

    def test_multiple_choice_example_round_trips(self):
        question = _make_mc_q()
        parsed = parse_structured_block(multiple_choice_prompt(question, research="R"), "multiple_choice")
        assert isinstance(parsed, MultipleChoiceStructured)
        assert set(parsed.option_probs) == set(question.options)

    def test_numeric_example_round_trips(self):
        prompt = numeric_prompt(_make_numeric_q(), research="R", lower_bound_message="", upper_bound_message="")
        parsed = parse_structured_block(prompt, "numeric")
        assert isinstance(parsed, NumericStructured)
        assert parsed.declared_percentiles is not None
        assert set(parsed.declared_percentiles) == set(STANDARD_PERCENTILES)
