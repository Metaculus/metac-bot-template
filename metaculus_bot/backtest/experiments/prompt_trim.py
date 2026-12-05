"""The trimmed forecaster prompt: production inputs and output format, the incident-backed rules, no generic scaffold.

The head (scoring sentence, own-knowledge rule, market clause, question, criteria, research, forecasting window and,
on continuous questions, units, bounds and scoring rule) and the STRUCTURED FORECAST output format are cut out of the
production render, so they are byte-identical to production by construction. Between them the trimmed prompt states
the rules that carry a receipt from a real miss, each taken verbatim from `metaculus_bot.prompts` (or sliced from the
production render where the template writes it inline), and drops the persona, the phased analysis template and the
generic checklist. The receipts for every kept rule are in docs/prompts.md under the constant's name. Render inside the
production prompt clock (`metaculus_bot.backtest.prompting.prompt_clock`), which also sets the status-quo line's date.
"""

from __future__ import annotations

import re
import textwrap

from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot import prompts as production_prompts
from metaculus_bot.backtest.experiment import Arm, ArmRequest, Experiment, ParentRows
from metaculus_bot.backtest.manifest import QuestionContext
from metaculus_bot.backtest.model_call import first_messages
from metaculus_bot.backtest.models import BacktestModel
from metaculus_bot.backtest.prompting import render_prompt
from metaculus_bot.backtest.report import write_report
from metaculus_bot.constants import BACKTEST_REPORT_PROMPT_TRIM_SEED

TEMPLATE_START = "Reproduce the following analysis template in your answer:"
OUTPUT_FORMAT_START = "── STRUCTURED FORECAST"
MC_OPTION_FLOOR_START = "[**CRITICAL**"
PERSONA_LINE = re.compile(r"^You are a \*{0,2}senior forecaster\*{0,2} .*\n", re.MULTILINE)
GENERIC_PREAMBLE_SENTENCES = (
    " Avoid over-confidence.",
    " Accuracy **and** calibration\n(especially the width of your prediction interval) are critical; how to set that width"
    "\nis step (8) of the template below.",
)
RULES_HEADER = "Check these where they apply:"
RATIONALE_INSTRUCTION = (
    "Think it through, then write a concise rationale that states the numbers your forecast rests on. "
    "End with the block below."
)
STATUS_QUO_RULE = (
    "• Status quo: this question is open and unresolved as of {today}. If nothing changed between now and "
    "resolution, {status_quo_question} To move off that answer, name the specific qualifying event (one that counts "
    "under the window rule above, whether it has occurred or is concretely expected) that changes it."
)
STATUS_QUO_QUESTIONS = {
    "binary": "how would it resolve?",
    "multiple_choice": "which option would it resolve to?",
    "continuous": (
        "what value would it resolve at? Take it from the platform state and the most recent authoritative measurement."
    ),
}
SOURCE_TAG_GLOSS = (
    "• The research tags claims by source tier: [A: ...] official or primary record, [B: ...] wire services and papers "
    "of record, [C: ...] aggregators, advocacy or single-outlet reports (use their cited facts, not their framing), "
    "[D: ...] anonymous or untraceable (suggestive only). [unverified attribution] means the pipeline could not confirm "
    "the cited outlet: treat that claim as untiered, not as low-tier."
)
MC_CALIBRATION_START = "• Calibration audit:"
CONTINUOUS_LINE_STARTS = (
    "- Decide how forecastable this quantity is",
    "- Match your interval width",
)
OUTCOME_TYPE_START = "(9) Outcome type:"
UNITS_CHECK_START = "- Units: what are the units"


STANDALONE_RESOLUTION_DECOMPOSITION_RULE = production_prompts._RESOLUTION_DECOMPOSITION_RULE.replace(
    "0b) ", ""
).replace("in step 5b, ", "")
STANDALONE_CONJUNCTIVE_PRICING_RULE = (
    production_prompts._CONJUNCTIVE_PRICING_RULE.replace("5b) ", "")
    .replace(" in 0b", "")
    .replace(" from 0b", "")
    .replace(" in step 6", "")
    .replace("step-2 ", "")
)


def _block(constant: str) -> str:
    return textwrap.dedent(constant).strip()


def _single_line(text: str, start: str) -> str:
    matches = [line.strip() for line in text.splitlines() if line.strip().startswith(start)]
    if len(matches) != 1:
        raise ValueError(f"expected one production line starting {start!r}, found {len(matches)}")
    return matches[0]


def _split_production(full: str) -> tuple[str, str, str]:
    """The production render cut into its head, its analysis template and its output format."""
    if full.count(TEMPLATE_START) != 1 or full.count(OUTPUT_FORMAT_START) != 1:
        raise ValueError("production prompt no longer has exactly one template start and one output format")
    template_index = full.index(TEMPLATE_START)
    output_index = full.index(OUTPUT_FORMAT_START)
    return full[:template_index], full[template_index:output_index], full[output_index:]


def _trimmed_head(head: str) -> str:
    head, persona_count = PERSONA_LINE.subn("", head, count=1)
    if persona_count != 1:
        raise ValueError("production prompt no longer opens with the persona line")
    for sentence in GENERIC_PREAMBLE_SENTENCES:
        if head.count(sentence) > 1:
            raise ValueError(f"generic preamble sentence appears more than once: {sentence!r}")
        head = head.replace(sentence, "")
    return head.strip()


def _status_quo(kind: str) -> str:
    return STATUS_QUO_RULE.format(today=production_prompts._today_str(), status_quo_question=STATUS_QUO_QUESTIONS[kind])


def _binary_rules() -> list[str]:
    return [
        _status_quo("binary"),
        _block(production_prompts._resolution_metric_echo_bullets("binary")),
        "• " + _block(production_prompts._BINARY_CONDITIONAL_HAZARD_BULLET),
        _block(production_prompts._COUNT_IN_PERIOD_REFERENCE_CLASS),
        _block(production_prompts._SOFT_CLOCK_RULE),
        _block(production_prompts._HISTORY_DISCHARGED_RULE),
        _block(production_prompts._NULL_RESULT_READING),
        SOURCE_TAG_GLOSS,
    ]


def _multiple_choice_rules(template: str) -> list[str]:
    return [
        _status_quo("multiple_choice"),
        "• " + _block(production_prompts._REMAINING_EXPOSURE_SENTENCE),
        _block(production_prompts._COUNT_IN_PERIOD_REFERENCE_CLASS),
        _block(production_prompts._SOFT_CLOCK_RULE),
        _block(production_prompts._HISTORY_DISCHARGED_RULE),
        _block(production_prompts._NULL_RESULT_READING),
        SOURCE_TAG_GLOSS,
        _single_line(template, MC_CALIBRATION_START),
    ]


def _continuous_rules(template: str) -> list[str]:
    rules = [
        _status_quo("continuous"),
        _block(production_prompts._resolution_metric_echo_bullets("numeric")),
        _block(production_prompts._COUNT_IN_PERIOD_REFERENCE_CLASS),
        _block(production_prompts._NULL_RESULT_READING),
        SOURCE_TAG_GLOSS,
    ]
    rules += ["• " + _single_line(template, start).removeprefix("- ") for start in CONTINUOUS_LINE_STARTS]
    rules.append("• " + _single_line(template, OUTCOME_TYPE_START).removeprefix("(9) "))
    rules.append("• " + _single_line(template, UNITS_CHECK_START).removeprefix("- "))
    return rules


def trimmed_prompt(question: MetaculusQuestion, research: str, *, incident_rules: bool = False) -> str:
    """The trimmed prompt for this question type over ``research``."""
    head, template, output_format = _split_production(render_prompt(question, research))
    closing = [RATIONALE_INSTRUCTION]
    if isinstance(question, BinaryQuestion):
        rules = _binary_rules()
    elif isinstance(question, MultipleChoiceQuestion):
        rules = _multiple_choice_rules(template)
        closing.append(template[template.index(MC_OPTION_FLOOR_START) :].strip())
    elif isinstance(question, NumericQuestion):
        rules = _continuous_rules(template)
    else:
        raise TypeError(f"no trimmed prompt for {type(question).__name__}")
    if incident_rules:
        rules.extend([_block(production_prompts._COUNT_PROCESS_RULE), _block(production_prompts._ANCHOR_MATH_RULE)])
        if isinstance(question, BinaryQuestion):
            rules.extend(
                [_block(STANDALONE_RESOLUTION_DECOMPOSITION_RULE), _block(STANDALONE_CONJUNCTIVE_PRICING_RULE)]
            )
    rules_section = "\n".join([RULES_HEADER, *rules])
    return "\n\n".join([_trimmed_head(head), rules_section, *closing, output_format.strip()]) + "\n"


def _production_request(context: QuestionContext, model: BacktestModel, draw: int, parents: ParentRows) -> ArmRequest:
    return ArmRequest(first_messages(render_prompt(context.question, context.research)))


def _trimmed_request(context: QuestionContext, model: BacktestModel, draw: int, parents: ParentRows) -> ArmRequest:
    return ArmRequest(first_messages(trimmed_prompt(context.question, context.research)))


def _incident_request(context: QuestionContext, model: BacktestModel, draw: int, parents: ParentRows) -> ArmRequest:
    return ArmRequest(first_messages(trimmed_prompt(context.question, context.research, incident_rules=True)))


def production_prompt_arm(draws: int) -> Arm:
    return Arm(PRODUCTION_PROMPT_ARM_NAME, draws, _production_request)


PRODUCTION_PROMPT_ARM_NAME = "production_prompt"
TRIMMED_PROMPT_ARM = Arm("trimmed_prompt", 1, _trimmed_request)
INCIDENT_RULES_ARM = Arm("trimmed_plus_incident_rules_prompt", 1, _incident_request)
PROMPT_TRIM = Experiment(
    "prompt_trim",
    (production_prompt_arm(2), TRIMMED_PROMPT_ARM, INCIDENT_RULES_ARM),
    ("deepseek",),
    "mean",
    (
        ("trimmed_prompt", "production_prompt"),
        (INCIDENT_RULES_ARM.name, "production_prompt"),
        (INCIDENT_RULES_ARM.name, "trimmed_prompt"),
    ),
    write_report,
    report_seed=BACKTEST_REPORT_PROMPT_TRIM_SEED,
)
