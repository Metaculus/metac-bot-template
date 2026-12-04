"""Run the agentic research pass within the remaining research budget."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.constants import (
    GAP_FILL_V2_ENABLED_ENV,
    GAP_FILL_V2_RESEARCH_MARGIN_S,
    env_flag_enabled,
)
from metaculus_bot.time_budget import QuestionTimeBudget

if TYPE_CHECKING:
    from metaculus_bot.research.agentic.types import ResearchLoopResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GapFillOutcome:
    """The research result and accounting returned to the orchestrator."""

    research: str
    v2_payload: dict | None
    v2_errors: int
    budget_cut: bool
    v2_result: ResearchLoopResult | None = None


def _remaining_research_phase_s(time_budget: QuestionTimeBudget | None) -> float | None:
    """Seconds the research phase may still spend, or None for unbounded.

    ``None`` is both "this caller has no budget" and the value ``asyncio.wait`` /
    ``asyncio.wait_for`` already take to mean "no timeout", so it passes straight
    through to them without a sentinel translation.
    """
    if time_budget is None:
        return None
    return time_budget.research_phase_deadline_s()


async def _run_gap_fill_v2(
    question: MetaculusQuestion,
    research: str,
    *,
    active: bool,
    is_benchmarking: bool,
    time_budget: QuestionTimeBudget | None,
    archive_sink: Callable[[dict], None],
    result_sink: Callable[[ResearchLoopResult], None],
) -> tuple[str, bool, int]:
    """Return ``(findings, budget_cut, errors)``; findings is ``""`` when inactive, cut, or failed.

    ``errors`` counts a primary-loop fallback or a crash once per question. The callback
    records fallback and construction failures; archive telemetry captures other loop errors.
    """
    if not active:
        return "", False, 0
    remaining = _remaining_research_phase_s(time_budget)
    if remaining is not None and remaining <= GAP_FILL_V2_RESEARCH_MARGIN_S:
        logger.warning(
            "GAP_FILL_V2_CUT_FOR_BUDGET: question=%s; research phase ran out of budget",
            question.id_of_question,
        )
        return "", True, 0
    errors = 0

    def _count_error(_exc: BaseException) -> None:
        nonlocal errors
        errors += 1

    try:
        from metaculus_bot.research.agentic_gap_fill import (  # noqa: PLC0415 reason: late binding for a patch surface
            run_gap_fill_v2,
        )

        # The research phase's remainder, on top of v2's own wall deadline (which has never bound in prod).
        findings = await asyncio.wait_for(
            run_gap_fill_v2(
                question,
                research,
                is_benchmarking=is_benchmarking,
                archive_sink=archive_sink,
                result_sink=result_sink,
                on_error=_count_error,
                remaining_research_s=time_budget.research_phase_deadline_s if time_budget is not None else None,
            ),
            timeout=_remaining_research_phase_s(time_budget),
        )
        return findings, False, errors
    except TimeoutError:
        # A budget cut, not a crash: it protects the prediction POST and is alertable via research_budget_cut_count.
        logger.warning(
            "GAP_FILL_V2_CUT_FOR_BUDGET: question=%s; research phase ran out of budget",
            getattr(question, "id_of_question", None),
        )
        return "", True, errors
    except Exception:  # HARNESS-SCAN-EXEMPT-broad-except — gap-fill is optional; a failure (import error, unhandled raise) must never kill the forecast
        logger.exception("Gap-fill v2 stage failed; proceeding without it")
        # Path (c): an import failure or an escape past the seam's soft-fail, where no payload and no on_error fires.
        return "", False, errors + 1


async def run_gap_fill_passes(
    question: MetaculusQuestion,
    research: str,
    *,
    fast_path: bool,
    is_benchmarking: bool,
    time_budget: QuestionTimeBudget | None,
) -> GapFillOutcome:
    """Append agentic findings and return the research accounting."""
    gap_fill_budget_s = _remaining_research_phase_s(time_budget)
    skip_optional_gap_fill = fast_path or (gap_fill_budget_s is not None and gap_fill_budget_s <= 0.0)
    gap_fill_v2_active = env_flag_enabled(GAP_FILL_V2_ENABLED_ENV) and not skip_optional_gap_fill
    budget_cut = False
    if skip_optional_gap_fill and env_flag_enabled(GAP_FILL_V2_ENABLED_ENV):
        logger.warning(
            "GAP_FILL_SKIPPED_FOR_BUDGET: question=%s fast_path=%s research_phase_remaining=%s",
            getattr(question, "id_of_question", None),
            str(fast_path).lower(),
            "n/a" if gap_fill_budget_s is None else f"{gap_fill_budget_s:.0f}s",
        )
        budget_cut = True
    if not gap_fill_v2_active:
        return GapFillOutcome(research=research, v2_payload=None, v2_errors=0, budget_cut=budget_cut)

    gap_fill_v2_payload: dict | None = None
    v2_result: ResearchLoopResult | None = None

    def _capture_gap_fill_v2(payload: dict) -> None:
        nonlocal gap_fill_v2_payload
        gap_fill_v2_payload = payload

    def _capture_result(result: ResearchLoopResult) -> None:
        nonlocal v2_result
        v2_result = result

    v2_findings, v2_cut, v2_errors = await _run_gap_fill_v2(
        question,
        research,
        active=gap_fill_v2_active,
        is_benchmarking=is_benchmarking,
        time_budget=time_budget,
        archive_sink=_capture_gap_fill_v2,
        result_sink=_capture_result,
    )
    budget_cut = budget_cut or v2_cut
    # Path (a): the loop's soft-fail leaves telemetry["error"] on the payload; checked here so it cannot double-count.
    if gap_fill_v2_payload is not None:
        v2_telemetry = gap_fill_v2_payload.get("telemetry")
        if v2_errors == 0 and isinstance(v2_telemetry, dict) and v2_telemetry.get("error") is not None:
            v2_errors += 1
    if v2_findings:
        research = f"{research}\n\n---\n\n{v2_findings}"
    return GapFillOutcome(
        research=research,
        v2_payload=gap_fill_v2_payload,
        v2_errors=v2_errors,
        budget_cut=budget_cut,
        v2_result=v2_result,
    )
