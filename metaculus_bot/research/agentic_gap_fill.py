"""Gap-fill v2 seam — wires the bounded agentic research loop into orchestration.

Keeps ``ResearchOrchestrator`` thin: this module owns prompt/tool/config
construction and the soft-fail boundary, and the orchestrator just gathers the
returned section. The pass returns an empty result when disabled, benchmarking,
given an unsupported question type, or on failure.
"""

import asyncio
import dataclasses
import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.constants import (
    GAP_FILL_INITIAL_RESOLUTION_IMAGE_MAX,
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
from metaculus_bot.research.fetch_ladder import guard, run_cache
from metaculus_bot.research.image_assets import ImageReadError, ImageView, normalize_image
from metaculus_bot.research.image_persistence import persist_image_views

__all__ = ["run_gap_fill_v2"]

logger = logging.getLogger(__name__)


async def _resolution_image_views(urls: list[str]) -> list[ImageView]:
    views: list[ImageView] = []
    seen: set[str] = set()
    for url in urls:
        source = run_cache.image_source_for(url)
        if url in seen:
            continue
        if source is None:
            logger.warning("RESOLUTION_IMAGE_CACHE_MISS: url=%s", url)
            seen.add(url)
            continue
        if source.url in seen:
            continue
        seen.update((url, source.url))
        try:
            view = await asyncio.to_thread(normalize_image, source.body, source_url=url, final_url=source.url)
        except ImageReadError:
            logger.warning("Resolution-source image could not be normalized: %s", url)
            continue
        views.append(view)
        if len(views) >= GAP_FILL_INITIAL_RESOLUTION_IMAGE_MAX:
            break
    return views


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


def _fallback_reason(telemetry: LoopTelemetry) -> str | None:
    if telemetry.error:
        return "error"
    if telemetry.refusal:
        return "refusal"
    if telemetry.tool_calls == 0:
        return "zero_tool_calls"
    return None


async def _run_with_fallback(
    system_prompt: str,
    user_brief: str,
    tools: list[ToolSpec],
    question_ref: str,
    *,
    is_mantic: bool,
    remaining_research_s: Callable[[], float] | None,
    on_error: Callable[[BaseException], None] | None,
    initial_images: list[ImageView],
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
            initial_images=initial_images,
        )
        return result, config

    driver = selected_loop_config()
    result, config = await run_driver(driver)
    reason = _fallback_reason(result.telemetry)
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


@dataclasses.dataclass(frozen=True)
class GapFillResult:
    findings: str = ""
    archive_payload: dict[str, Any] | None = None
    research_loop_result: ResearchLoopResult | None = None


async def run_gap_fill_v2(
    question: MetaculusQuestion,
    bundle_markdown: str,
    *,
    is_benchmarking: bool,
    on_error: Callable[[BaseException], None] | None = None,
    image_output_dir: Path | str = "research_outputs",
    remaining_research_s: Callable[[], float] | None = None,
    resolution_image_urls: list[str] | None = None,
) -> GapFillResult:
    """Run the agentic gap-fill v2 loop and return its findings and trace.

    Returns an empty result with zero LLM calls when ``GAP_FILL_V2_ENABLED`` is off, when benchmarking
    (live search sees post-resolution information, the prediction-market provider's leakage
    rule), or for a question type the dry-run scaffold has no template for; soft-fails to
    an empty result on error.
    ``on_error`` reports construction failures and primary-loop fallback events, never flag-off,
    benchmarking or unsupported-type skips.
    """
    if not env_flag_enabled(GAP_FILL_V2_ENABLED_ENV):
        return GapFillResult()
    if is_benchmarking:
        return GapFillResult()
    if not isinstance(question, _SupportedQuestion):
        # Every type the bot forecasts has a template, so only a conditional question reaches this branch.
        logger.info(
            "Gap-fill v2 skipped: unsupported question type %s",
            type(question).__name__,
        )
        return GapFillResult()
    try:
        # UTC, so the driver's "today" matches the forecaster bundle's "Today:" line regardless of host timezone.
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        system_prompt = build_system_prompt(today)
        user_brief = build_user_brief(question, bundle_markdown)
        initial_images = await _resolution_image_views(resolution_image_urls or [])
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
                initial_images=initial_images,
            )
        archive_payload: dict[str, Any] = {
            "transcript": result.transcript,
            "delivered_evidence": [
                item.model_dump(exclude={"source_start_char", "source_end_char"}) for item in result.delivered_evidence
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
        research_result = ResearchLoopResult(
            driver_model=driver.model,
            exit_cause=_exit_cause(result.telemetry, config),
            findings=result.findings_markdown,
            peer_transcript=render_peer_transcript(result.transcript),
            continuation_context=result.continuation_context,
        )
        return GapFillResult(result.findings_markdown, archive_payload, research_result)
    except _GAP_FILL_V2_SOFT_FAIL_EXCEPTIONS as exc:
        logger.exception("Gap-fill v2 seam failed; continuing without v2 findings")
        if on_error is not None:
            on_error(exc)
        return GapFillResult()
