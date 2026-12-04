"""The gap-fill v2 driver's system prompt and brief as Opus sees them when it researches and then forecasts.

The driver is one of three forecasters and the other two read its notes, tool calls, tool results and
findings, so the rules here are pinned once each by their named constant, and the wording that only fit a
cheap non-forecasting driver serving a panel is pinned absent.
"""

import pytest

from metaculus_bot.research.agentic.driver_prompt import (
    _BATCH_TOOL_CALLS_RULE,
    _COMPUTE_FROM_PRIMARY_DATA_RULE,
    _DELIVER_COMPUTED_TABLE_RULE,
    _DRIVER_ROLE,
    _NO_FORECAST_DURING_RESEARCH_RULE,
    build_system_prompt,
    build_user_brief,
)
from tests.prompt_builders import _binary_q, _flat

_NEW_RULES = (
    _DRIVER_ROLE,
    _BATCH_TOOL_CALLS_RULE,
    _COMPUTE_FROM_PRIMARY_DATA_RULE,
    _DELIVER_COMPUTED_TABLE_RULE,
    _NO_FORECAST_DURING_RESEARCH_RULE,
)


@pytest.fixture
def system_prompt() -> str:
    return _flat(build_system_prompt("2026-12-03"))


class TestDriverRulesAreStatedOnce:
    @pytest.mark.parametrize("rule", _NEW_RULES)
    def test_rule_renders_exactly_once(self, system_prompt: str, rule: str) -> None:
        assert system_prompt.count(_flat(rule)) == 1


class TestDriverRole:
    def test_role_says_the_driver_forecasts_and_peers_read_its_transcript(self) -> None:
        role = _flat(_DRIVER_ROLE)
        assert "then forecast it" in role
        assert "tool call" in role
        assert "findings" in role
        assert "not your thinking" in role

    def test_non_forecasting_panel_framing_is_gone(self, system_prompt: str) -> None:
        assert "your job is not to forecast" not in system_prompt
        assert "research analyst supporting a forecasting panel" not in system_prompt
        assert "never shown to the panel" not in system_prompt
        assert "the panel forecasts as of this date" not in system_prompt
        assert "panel" not in system_prompt

    def test_cut_motivation_sentences_are_gone(self, system_prompt: str) -> None:
        assert "verification is the craft here" not in system_prompt
        assert "an unconfirmed snippet is a liability, not a finding" not in system_prompt
        assert "three facts you have nailed down" not in system_prompt

    def test_brief_names_the_template_as_the_one_the_driver_forecasts_with(self) -> None:
        brief = build_user_brief(_binary_q(), "bundle text")
        assert "## The forecasting template" in brief
        assert "panel's forecasting template" not in brief


class TestDriverResearchRules:
    def test_compute_rule_names_the_python_tool_and_the_historical_spread(self) -> None:
        rule = _flat(_COMPUTE_FROM_PRIMARY_DATA_RULE)
        assert "run_python" in rule
        assert "past windows" in rule

    def test_compute_rule_replaces_the_count_window_nudge(self, system_prompt: str) -> None:
        assert "find counts for several past windows of the same length" not in system_prompt

    def test_table_rule_delivers_the_rows_behind_the_answer(self) -> None:
        rule = _flat(_DELIVER_COMPUTED_TABLE_RULE)
        assert "resolution source" in rule
        assert "rows" in rule
        assert "verbatim" in rule

    def test_no_forecast_rule_covers_notes_calls_and_code_and_excepts_the_dry_run(self) -> None:
        rule = _flat(_NO_FORECAST_DURING_RESEARCH_RULE)
        assert "notes" in rule
        assert "tool calls" in rule
        assert "code" in rule
        assert "set_research_plan" in rule
