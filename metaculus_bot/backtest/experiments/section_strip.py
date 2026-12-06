"""Pure text operations for removing the two archived gap-fill sections."""

from __future__ import annotations

from dataclasses import dataclass

from metaculus_bot.backtest.experiment import Arm, ArmRequest, ArmSkip, Experiment, ParentRows
from metaculus_bot.backtest.manifest import QuestionContext
from metaculus_bot.backtest.model_call import first_messages
from metaculus_bot.backtest.models import BacktestModel
from metaculus_bot.backtest.prompting import render_prompt
from metaculus_bot.backtest.report import write_report
from metaculus_bot.constants import BACKTEST_REPORT_PROMPT_TRIM_SEED
from metaculus_bot.performance_analysis.research_tags import GFV2_SECTION_TITLE

V1_SECTION_HEADER = "## Targeted Gap-Fill (second pass)"
V2_SECTION_HEADER = f"## {GFV2_SECTION_TITLE}"
SECTION_SEPARATOR = "\n\n---\n\n"

FULL_ARM = "full"
ARMS: tuple[str, ...] = (FULL_ARM, "minus_v1", "minus_v2", "minus_both")
STRIPPED_ARMS: tuple[str, ...] = ARMS[1:]


@dataclass(frozen=True)
class BundleSections:
    """A bundle cut at its two appended sections."""

    first_pass: str
    v1_block: str
    v2_block: str


def _sole_header_offset(bundle: str, header: str) -> int:
    count = bundle.count(header)
    if count != 1:
        raise ValueError(f"expected exactly one {header!r} in the bundle, found {count}")
    offset = bundle.index(header)
    if bundle[offset - len(SECTION_SEPARATOR) : offset] != SECTION_SEPARATOR:
        raise ValueError(f"{header!r} is not preceded by the section separator")
    return offset


def split_bundle(bundle: str) -> BundleSections:
    """Cut at the two headers; each block carries its leading separator and header."""
    v1_at = _sole_header_offset(bundle, V1_SECTION_HEADER)
    v2_at = _sole_header_offset(bundle, V2_SECTION_HEADER)
    if not v1_at < v2_at:
        raise ValueError("the v1 section must precede the v2 section")
    v1_start = v1_at - len(SECTION_SEPARATOR)
    v2_start = v2_at - len(SECTION_SEPARATOR)
    sections = BundleSections(
        first_pass=bundle[:v1_start], v1_block=bundle[v1_start:v2_start], v2_block=bundle[v2_start:]
    )
    assert sections.first_pass + sections.v1_block + sections.v2_block == bundle
    return sections


def arm_texts(sections: BundleSections) -> dict[str, str]:
    """Build four research variants, checking that each stripped section is the only change."""
    arms = {
        FULL_ARM: sections.first_pass + sections.v1_block + sections.v2_block,
        "minus_v1": sections.first_pass + sections.v2_block,
        "minus_v2": sections.first_pass + sections.v1_block,
        "minus_both": sections.first_pass,
    }
    for arm, lost, kept in (
        ("minus_v1", V1_SECTION_HEADER, V2_SECTION_HEADER),
        ("minus_v2", V2_SECTION_HEADER, V1_SECTION_HEADER),
    ):
        block = sections.v1_block if arm == "minus_v1" else sections.v2_block
        assert lost not in arms[arm], arm
        assert kept in arms[arm], arm
        assert len(arms[FULL_ARM]) - len(arms[arm]) == len(block), arm
    assert V1_SECTION_HEADER not in arms["minus_both"]
    assert V2_SECTION_HEADER not in arms["minus_both"]
    return arms


def _research_request(
    context: QuestionContext, model: BacktestModel, draw: int, parents: ParentRows, *, remove: tuple[str, ...]
) -> ArmRequest | ArmSkip:
    research = context.research
    if not remove:
        return ArmRequest(first_messages(render_prompt(context.question, research)))
    if any(header not in research for header in remove):
        return ArmSkip("skipped_not_applicable")
    headers = (V1_SECTION_HEADER, V2_SECTION_HEADER)
    positions = {header: _sole_header_offset(research, header) for header in headers if header in research}
    if len(positions) == 2 and positions[V1_SECTION_HEADER] >= positions[V2_SECTION_HEADER]:
        raise ValueError("the v1 section must precede the v2 section")
    for header in reversed(headers):
        if header in remove:
            start = positions[header] - len(SECTION_SEPARATOR)
            later = [offset - len(SECTION_SEPARATOR) for offset in positions.values() if offset > positions[header]]
            research = research[:start] + research[min(later) if later else len(research) :]
    return ArmRequest(first_messages(render_prompt(context.question, research)))


def _full(context: QuestionContext, model: BacktestModel, draw: int, parents: ParentRows) -> ArmRequest | ArmSkip:
    return _research_request(context, model, draw, parents, remove=())


def _minus_v1(context: QuestionContext, model: BacktestModel, draw: int, parents: ParentRows) -> ArmRequest | ArmSkip:
    return _research_request(context, model, draw, parents, remove=(V1_SECTION_HEADER,))


def _minus_v2(context: QuestionContext, model: BacktestModel, draw: int, parents: ParentRows) -> ArmRequest | ArmSkip:
    return _research_request(context, model, draw, parents, remove=(V2_SECTION_HEADER,))


def _minus_both(context: QuestionContext, model: BacktestModel, draw: int, parents: ParentRows) -> ArmRequest | ArmSkip:
    return _research_request(context, model, draw, parents, remove=(V1_SECTION_HEADER, V2_SECTION_HEADER))


SECTION_STRIP = Experiment(
    "section_strip",
    (
        Arm("full_research", 3, _full),
        Arm("minus_gap_fill_v1", 3, _minus_v1),
        Arm("minus_gap_fill_v2", 3, _minus_v2),
        Arm("minus_both_gap_fills", 3, _minus_both),
    ),
    ("haiku", "deepseek", "glm"),
    "mean",
    tuple((name, "full_research") for name in ("minus_gap_fill_v1", "minus_gap_fill_v2", "minus_both_gap_fills")),
    write_report,
    report_seed=BACKTEST_REPORT_PROMPT_TRIM_SEED,
)
