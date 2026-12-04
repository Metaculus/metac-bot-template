from __future__ import annotations

import textwrap
from datetime import date
from pathlib import Path

import pytest

from metaculus_bot import prompts as production_prompts
from metaculus_bot.backtest.experiments.prompt_trim import OUTPUT_FORMAT_START, trimmed_prompt
from metaculus_bot.backtest.manifest import QuestionContext, build_contexts, build_manifest, render_in_question_clock
from metaculus_bot.backtest.prompting import render_prompt
from metaculus_bot.prompts import MARKET_SNAPSHOT_SECTION_HEADER
from tests.backtest.backtest_fakes import write_fake_round


def _first_line(constant: str) -> str:
    return textwrap.dedent(constant).strip().splitlines()[0].strip()


@pytest.fixture(scope="module")
def contexts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, QuestionContext]:
    tmp_path = tmp_path_factory.mktemp("trim")
    fake = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake.perf_path,
        fake.archive_dir,
        leak_cutoff=date.fromisoformat("2026-09-17"),
        newest_model_release=date.fromisoformat("2026-10-17"),
        event_map=None,
        fetch=fake.fetch,
    )
    trimmed = build_contexts(manifest, fake.archive_dir)
    return {context.entry.qtype: context for context in trimmed}


@pytest.fixture(scope="module")
def production(tmp_path_factory: pytest.TempPathFactory) -> dict[str, QuestionContext]:
    tmp_path = tmp_path_factory.mktemp("production")
    fake = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake.perf_path,
        fake.archive_dir,
        leak_cutoff=date.fromisoformat("2026-09-17"),
        newest_model_release=date.fromisoformat("2026-10-17"),
        event_map=None,
        fetch=fake.fetch,
    )
    return {context.entry.qtype: context for context in build_contexts(manifest, fake.archive_dir)}


QTYPES = ("binary", "multiple_choice", "numeric", "discrete")


class TestSharedWithProduction:
    @pytest.mark.parametrize("qtype", QTYPES)
    def test_output_format_is_byte_identical(self, contexts, production, qtype: str) -> None:
        production_prompt = render_in_question_clock(production[qtype], render_prompt)
        assert render_in_question_clock(contexts[qtype], trimmed_prompt).endswith(
            production_prompt[production_prompt.index(OUTPUT_FORMAT_START) :]
        )

    @pytest.mark.parametrize("qtype", QTYPES)
    def test_inputs_and_window_rule_are_kept(self, contexts, qtype: str) -> None:
        prompt = render_in_question_clock(contexts[qtype], trimmed_prompt)
        entry = contexts[qtype].entry
        assert f"Criteria for {entry.question_id}." in prompt
        assert f"Archived research for question {entry.question_id}." in prompt
        assert production_prompts.EVENT_WINDOW_RULE in prompt
        assert "Metaculus' spot peer log score" in prompt
        assert _first_line(production_prompts._OWN_KNOWLEDGE_RULE) in prompt

    @pytest.mark.parametrize("qtype", QTYPES)
    def test_trimmed_is_much_shorter(self, contexts, production, qtype: str) -> None:
        assert len(render_in_question_clock(contexts[qtype], trimmed_prompt)) < 0.7 * len(
            render_in_question_clock(production[qtype], render_prompt)
        )


class TestKeptIncidentRules:
    @pytest.mark.parametrize("qtype", QTYPES)
    def test_rules_every_type_keeps(self, contexts, qtype: str) -> None:
        prompt = render_in_question_clock(contexts[qtype], trimmed_prompt)
        for constant in (production_prompts._COUNT_IN_PERIOD_REFERENCE_CLASS, production_prompts._NULL_RESULT_READING):
            assert _first_line(constant) in prompt
        assert "Status quo: this question is open and unresolved as of" in prompt
        assert "[unverified attribution]" in prompt

    @pytest.mark.parametrize("qtype", ["binary", "multiple_choice"])
    def test_timing_rules_on_probability_questions(self, contexts, qtype: str) -> None:
        prompt = render_in_question_clock(contexts[qtype], trimmed_prompt)
        assert _first_line(production_prompts._SOFT_CLOCK_RULE) in prompt
        assert _first_line(production_prompts._HISTORY_DISCHARGED_RULE) in prompt
        assert production_prompts._REMAINING_EXPOSURE_SENTENCE.split(":")[0] in prompt

    @pytest.mark.parametrize("qtype", ["binary", "numeric", "discrete"])
    def test_metric_echo_where_production_has_it(self, contexts, qtype: str) -> None:
        assert "name the EXACT series that resolves this question" in render_in_question_clock(
            contexts[qtype], trimmed_prompt
        )

    def test_multiple_choice_calibration_and_every_option_floor(self, contexts) -> None:
        prompt = render_in_question_clock(contexts["multiple_choice"], trimmed_prompt)
        assert "Calibration audit: if one option is genuinely dominant" in prompt
        assert "You MUST assign a probability to EVERY single option" in prompt
        assert prompt.index("You MUST assign a probability") < prompt.index(OUTPUT_FORMAT_START)

    @pytest.mark.parametrize("qtype", ["numeric", "discrete"])
    def test_continuous_forecastability_outcome_type_and_units(self, contexts, qtype: str) -> None:
        prompt = render_in_question_clock(contexts[qtype], trimmed_prompt)
        assert "Decide how forecastable this quantity is" in prompt
        assert "Match your interval width" in prompt
        assert "Outcome type: decide whether the resolution value is inherently a whole integer" in prompt
        assert "Units: what are the units of the output values and why?" in prompt


class TestCutGenericGuidance:
    CUT_MARKERS = (
        "senior forecaster",
        "Analysis Template",
        "PHASE 1",
        "Strong: multiple independent sources",
        "Red-team",
        "Red team",
        "Odds and delta check",
        "Small delta check",
        "Trajectory check",
        "Bait-and-switch",
        "Consistency line",
        "Anchor on your math",
        "Boolean product",
        "three valid moves",
        "halving",
        "Tail scenarios",
        "Keep your extreme tails",
        "Avoid over-confidence",
        "step (8)",
        "Weigh motivation, not just authority",
        "Unexpected scenario",
        "Blind-spot",
    )

    @pytest.mark.parametrize("qtype", QTYPES)
    def test_generic_guidance_is_gone(self, contexts, qtype: str) -> None:
        prompt = render_in_question_clock(contexts[qtype], trimmed_prompt)
        assert [marker for marker in self.CUT_MARKERS if marker in prompt] == []
        assert _first_line(production_prompts._COUNT_PROCESS_RULE) not in prompt


class TestMarketClause:
    @pytest.mark.parametrize("qtype", QTYPES)
    def test_renders_only_with_a_snapshot(self, contexts, qtype: str) -> None:
        context = contexts[qtype]
        assert "Prediction markets are serious evidence" not in render_in_question_clock(context, trimmed_prompt)
        with_market = trimmed_prompt(context.question, f"research\n{MARKET_SNAPSHOT_SECTION_HEADER}\n| table |")
        assert "Prediction markets are serious evidence" in with_market
        assert with_market.endswith(
            render_prompt(context.question, "x")[render_prompt(context.question, "x").index(OUTPUT_FORMAT_START) :]
        )


def test_contexts_render_the_production_prompt(tmp_path: Path) -> None:
    fake = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake.perf_path,
        fake.archive_dir,
        leak_cutoff=date.fromisoformat("2026-09-17"),
        newest_model_release=date.fromisoformat("2026-10-17"),
        event_map=None,
        fetch=fake.fetch,
    )
    contexts = build_contexts(manifest, fake.archive_dir)
    assert all("Analysis Template" in render_in_question_clock(context, render_prompt) for context in contexts)
