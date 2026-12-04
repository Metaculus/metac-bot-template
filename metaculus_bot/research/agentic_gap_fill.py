"""Gap-fill v2 seam — wires the bounded agentic research loop into orchestration.

Keeps ``ResearchOrchestrator`` thin: this module owns prompt/tool/config
construction and the soft-fail boundary, and the orchestrator just gathers the
returned section. The pass never raises and returns ``""`` when disabled,
benchmarking, unsupported question type, or on any failure.

The archive sink receives the trace; the result sink carries the per-question continuation and peer transcript.
"""

import dataclasses
import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.constants import (
    GAP_FILL_V2_CONCLUDE_THRESHOLD,
    GAP_FILL_V2_DEFAULT_CONFIG,
    GAP_FILL_V2_ENABLED_ENV,
    GAP_FILL_V2_FALLBACK_CONFIG,
    GAP_FILL_V2_MAX_GAPS,
    GAP_FILL_V2_RESEARCH_MARGIN_S,
    GAP_FILL_V2_REVERT_TO_TERRA_ENV,
    PERSONAL_ANTHROPIC_KEY_ENV,
    PLATFORM_MANTIC,
    GapFillDriverConfig,
    env_flag_enabled,
)
from metaculus_bot.question_platform import question_platform
from metaculus_bot.research.agentic import (
    LoopConfig,
    build_gap_fill_tools,
    run_agentic_loop,
)
from metaculus_bot.research.agentic.driver_prompt import (
    SupportedQuestion as _SupportedQuestion,
)
from metaculus_bot.research.agentic.driver_prompt import (
    build_system_prompt,
    build_user_brief,
)
from metaculus_bot.research.agentic.peer_transcript import render_peer_transcript
from metaculus_bot.research.agentic.tools import question_ladder_context
from metaculus_bot.research.agentic.types import LoopResult, LoopTelemetry, ResearchLoopResult, ToolSpec
from metaculus_bot.research.fetch_ladder import guard
from metaculus_bot.research.image_persistence import persist_image_views

__all__ = ["run_gap_fill_v2"]

logger = logging.getLogger(__name__)

# Broad by design, v1's policy (targeted.py _GAP_FILL_SOFT_FAIL_EXCEPTIONS): an enrichment layer never costs the forecast.
_GAP_FILL_V2_SOFT_FAIL_EXCEPTIONS: tuple[type[BaseException], ...] = (Exception,)


def selected_loop_config() -> GapFillDriverConfig:
    return (
        GAP_FILL_V2_FALLBACK_CONFIG if env_flag_enabled(GAP_FILL_V2_REVERT_TO_TERRA_ENV) else GAP_FILL_V2_DEFAULT_CONFIG
    )


def _question_ref(question: MetaculusQuestion) -> str:
    return question.page_url or str(question.id_of_question)


def _exit_cause(telemetry: LoopTelemetry, config: LoopConfig) -> str:
    if telemetry.error:
        return "error"
    if telemetry.refusal:
        return "refusal"
    if telemetry.deadline_hit:
        return "deadline"
    if telemetry.concluded_early:
        return "concluded"
    if telemetry.tool_calls >= config.max_tool_calls:
        return "tool_call_limit"
    if telemetry.steps >= config.max_steps:
        return "step_limit"
    return "no_action"


async def _run_with_fallback(
    system_prompt: str,
    user_brief: str,
    tools: list[ToolSpec],
    question_ref: str,
    *,
    is_mantic: bool,
    remaining_research_s: Callable[[], float] | None,
    on_error: Callable[[BaseException], None] | None,
) -> tuple[LoopResult, LoopConfig, GapFillDriverConfig]:
    async def run_driver(driver: GapFillDriverConfig) -> tuple[LoopResult, LoopConfig]:
        remaining = remaining_research_s() if remaining_research_s is not None else float("inf")
        deadline = min(driver.wall_deadline_s, max(0.0, remaining - GAP_FILL_V2_RESEARCH_MARGIN_S))
        anthropic = driver.model.removeprefix("openrouter/").startswith("anthropic/")
        direct = is_mantic and anthropic and bool(os.getenv(PERSONAL_ANTHROPIC_KEY_ENV))
        if is_mantic and anthropic and not direct:
            logger.info("Personal Anthropic key unset; Mantic research loop uses OpenRouter")
        config = LoopConfig(
            model=driver.model,
            route="anthropic" if direct else "openrouter",
            reasoning_effort=driver.effort,
            max_tool_calls=driver.max_tool_calls,
            wall_deadline_s=deadline,
            conclude_threshold_s=GAP_FILL_V2_CONCLUDE_THRESHOLD,
            max_gaps=GAP_FILL_V2_MAX_GAPS,
            question_ref=question_ref,
        )
        result = await run_agentic_loop(
            system_prompt,
            user_brief,
            tools,
            config,
            log_prefix=f"question={question_ref} ",
            fallback_config=driver == GAP_FILL_V2_FALLBACK_CONFIG,
        )
        return result, config

    driver = selected_loop_config()
    result, config = await run_driver(driver)
    telemetry = result.telemetry
    reason = (
        "error"
        if telemetry.error
        else "refusal"
        if telemetry.refusal
        else "zero_tool_calls"
        if telemetry.tool_calls == 0
        else None
    )
    if driver == GAP_FILL_V2_DEFAULT_CONFIG and reason is not None:
        remaining = remaining_research_s() if remaining_research_s is not None else float("inf")
        can_run = remaining >= GAP_FILL_V2_FALLBACK_CONFIG.wall_deadline_s + GAP_FILL_V2_RESEARCH_MARGIN_S
        logger.warning(
            "RESEARCH_LOOP_FALLBACK: question=%s reason=%s outcome=%s",
            question_ref,
            reason,
            "ran" if can_run else "skipped_budget",
        )
        if on_error is not None:
            on_error(RuntimeError(f"research loop fallback: {reason}"))
        if can_run:
            driver = GAP_FILL_V2_FALLBACK_CONFIG
            result, config = await run_driver(driver)
        else:
            result.continuation_context = None
    return result, config, driver


async def run_gap_fill_v2(
    question: MetaculusQuestion,
    bundle_markdown: str,
    *,
    is_benchmarking: bool,
    archive_sink: Callable[[dict[str, Any]], None] | None = None,
    result_sink: Callable[[ResearchLoopResult], None] | None = None,
    on_error: Callable[[BaseException], None] | None = None,
    image_output_dir: Path | str = "research_outputs",
    remaining_research_s: Callable[[], float] | None = None,
) -> str:
    """Run the agentic gap-fill v2 loop and return its findings section.

    Returns ``""`` with zero LLM calls when ``GAP_FILL_V2_ENABLED`` is off, when benchmarking
    (live search sees post-resolution information, the prediction-market provider's leakage
    rule), or for a question type the dry-run scaffold has no template for; soft-fails to
    ``""`` on any error. The archive sink receives the trace; the result sink receives the forecast context.
    ``on_error`` reports construction failures and primary-loop fallback events, never flag-off,
    benchmarking or unsupported-type skips.
    """
    if not env_flag_enabled(GAP_FILL_V2_ENABLED_ENV):
        return ""
    if is_benchmarking:
        return ""
    if not isinstance(question, _SupportedQuestion):
        # Every type the bot forecasts has a template, so only a conditional question reaches this branch.
        logger.info(
            "Gap-fill v2 skipped: unsupported question type %s",
            type(question).__name__,
        )
        return ""
    try:
        # UTC, so the driver's "today" matches the forecaster bundle's "Today:" line regardless of host timezone.
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        system_prompt = build_system_prompt(today)
        user_brief = build_user_brief(question, bundle_markdown)
        # ONE fetch-ladder session and context per question, so known-API tools and rung 0 share
        # both the connector and the Kalshi detail-GET budget across the driver's tool calls.
        async with guard._get_session() as session:
            tools = build_gap_fill_tools(
                question.question_text,
                ctx=question_ladder_context(session=session),
            )
            question_ref = _question_ref(question)
            result, config, driver = await _run_with_fallback(
                system_prompt,
                user_brief,
                tools,
                question_ref,
                is_mantic=question_platform(question) == PLATFORM_MANTIC,
                remaining_research_s=remaining_research_s,
                on_error=on_error,
            )
        if archive_sink is not None:
            archive_payload: dict[str, Any] = {
                "transcript": result.transcript,
                "delivered_evidence": [
                    item.model_dump(exclude={"source_start_char", "source_end_char"})
                    for item in result.delivered_evidence
                ],
                "telemetry": dataclasses.asdict(result.telemetry),
            }
            if result.image_views:
                archive_payload["images"] = persist_image_views(
                    result.image_views,
                    result.image_sources,
                    output_dir=image_output_dir,
                    image_observations=result.image_observations,
                )
            archive_sink(archive_payload)
        if result_sink is not None:
            result_sink(
                ResearchLoopResult(
                    driver_model=driver.model,
                    exit_cause=_exit_cause(result.telemetry, config),
                    findings=result.findings_markdown,
                    peer_transcript=render_peer_transcript(result.transcript),
                    continuation_context=result.continuation_context,
                )
            )
        return result.findings_markdown
    except _GAP_FILL_V2_SOFT_FAIL_EXCEPTIONS as exc:
        logger.exception("Gap-fill v2 seam failed; continuing without v2 findings")
        if on_error is not None:
            on_error(exc)
        return ""
