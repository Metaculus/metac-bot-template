"""Paid end-to-end probe for the agentic forecaster; never publishes its comment."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import math
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

from forecasting_tools import MetaculusApi, MetaculusQuestion
from forecasting_tools.ai_models import general_llm as ft_general_llm

from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.cli import _forecast_with_callback_drain
from metaculus_bot.credit_telemetry import (
    install_role_spend_tracker,
    log_role_spend,
    reset_role_spend,
    role_spend_rows,
)
from metaculus_bot.forecaster import TemplateForecaster
from metaculus_bot.llm_configs import (
    ASTRA_FORECASTER,
    DISAGREEMENT_ANALYZER_LLM,
    OPUS_FORECASTER,
    PARSER_LLM,
    RESEARCHER_LLM,
    SOL_FORECASTER,
    STACKER_LLM,
    SUMMARIZER_LLM,
)
from metaculus_bot.research import agentic_gap_fill
from metaculus_bot.research.agentic import llm as agentic_llm
from metaculus_bot.research.agentic import peer_transcript as peer_transcript_renderer
from metaculus_bot.research.agentic.types import LoopResult, LoopTelemetry
from scripts.download_research import SOURCE_ARTIFACT, record_source

logger = logging.getLogger(__name__)
ARCHIVE_DIR = Path("backtests/research_archive/by_qid")
DEFAULT_OUTPUT_DIR = Path("scratch/agent_probe")
APPROX_CHARS_PER_TOKEN = 4
# The research flags run_bot_on_tournament.yaml sets; the probe defaults to them so it exercises the production loop.
PRODUCTION_RESEARCH_FLAGS: dict[str, str] = {
    "GAP_FILL_V2_ENABLED": "true",
    "NATIVE_SEARCH_ENABLED": "true",
    "FINANCIAL_DATA_ENABLED": "true",
    "GEMINI_SEARCH_ENABLED": "true",
    "GEMINI_USE_DONATED_OPENROUTER_KEY": "true",
    "PREDICTION_MARKETS_ENABLED": "true",
    "RESOLUTION_SOURCE_ENABLED": "true",
    "RESOLUTION_SOURCE_URL_CONTEXT_ENABLED": "true",
    "TS_ANCHOR_ENABLED": "true",
    "DISABLE_AIOHTTP_TRANSPORT": "true",
}


def apply_production_research_flags() -> None:
    """Default unset research flags to production's values; an explicitly set variable wins."""
    for name, value in PRODUCTION_RESEARCH_FLAGS.items():
        os.environ.setdefault(name, value)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qid",
        dest="qids",
        type=int,
        action="append",
        default=[],
        help="question id; a live-capture archive record is needed to resolve its post URL",
    )
    parser.add_argument("--post-id", dest="post_ids", type=int, action="append", default=[])
    parser.add_argument("--loop-only", action="store_true")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--i-accept-spend", action="store_true")
    args = parser.parse_args(argv)
    if not args.i_accept_spend:
        parser.error("This probe spends real credits; pass --i-accept-spend")
    if not args.qids and not args.post_ids:
        parser.error("provide at least one --qid or --post-id")
    if args.max_usd is not None and (not math.isfinite(args.max_usd) or args.max_usd < 0):
        parser.error("--max-usd must be finite and non-negative")
    return args


def load_question_by_qid(qid: int, archive_dir: Path = ARCHIVE_DIR) -> MetaculusQuestion:
    records = [json.loads(line) for line in (archive_dir / f"{qid}.jsonl").read_text().splitlines() if line.strip()]
    artifacts = [record for record in records if record_source(record) == SOURCE_ARTIFACT]
    if not artifacts:
        raise ValueError(f"No live-capture archive record for question {qid}; use its --post-id")
    record = max(artifacts, key=lambda item: item["timestamp"])
    if record["qid"] != qid or not record["page_url"]:
        raise ValueError(f"Archive record does not identify question {qid}")
    question = MetaculusApi.get_question_by_url(record["page_url"])
    if question.id_of_question != qid:
        raise ValueError(f"Requested question {qid}, but archive URL resolved to {question.id_of_question}")
    return question


def load_question_by_post_id(post_id: int) -> MetaculusQuestion:
    question = MetaculusApi.get_question_by_post_id(post_id)
    if question.id_of_post != post_id:
        raise ValueError(f"Requested post {post_id}, but API returned post {question.id_of_post}")
    return question


def build_forecaster(*, loop_only: bool) -> TemplateForecaster:
    forecasters = [OPUS_FORECASTER] if loop_only else [OPUS_FORECASTER, ASTRA_FORECASTER, SOL_FORECASTER]
    llms: dict[str, Any] = {
        "forecasters": forecasters,
        "stacker": STACKER_LLM,
        "analyzer": DISAGREEMENT_ANALYZER_LLM,
        "summarizer": SUMMARIZER_LLM,
        "parser": PARSER_LLM,
        "researcher": RESEARCHER_LLM,
    }
    return TemplateForecaster(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        aggregation_strategy=AggregationStrategy.MEAN,
        is_benchmarking=False,
        max_questions_per_run=None,
        llms=llms,
    )


def _usage_dict(response: Any) -> dict[str, Any]:
    return response.usage.model_dump()


def _message_is_continuation(messages: list[dict[str, Any]]) -> bool:
    content = messages[-1]["content"]
    if isinstance(content, str):
        return content.startswith("Research is over; now forecast the question.")
    return content[0]["text"].startswith("Research is over; now forecast the question.")


def _cache_usage(usage: dict[str, Any]) -> tuple[int, int]:
    prompt_details = usage.get("prompt_tokens_details") or {}
    read = prompt_details.get("cached_tokens") or usage.get("cache_read_input_tokens") or 0
    write = usage.get("cache_creation_input_tokens") or usage.get("cache_write_input_tokens") or 0
    return read, write


@dataclass
class _CallCapture:
    bot: TemplateForecaster
    original_loop: Callable[..., Awaitable[LoopResult]]
    original_completion: Callable[..., Awaitable[Any]]
    original_member_completion: Callable[..., Awaitable[Any]]
    original_research: Callable[..., Awaitable[str]]
    loop_results: list[LoopResult] = field(default_factory=list)
    turn_output_tokens: list[int] = field(default_factory=list)
    continuation_calls: list[dict[str, Any]] = field(default_factory=list)
    member_calls: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    research_wall_seconds: list[float] = field(default_factory=list)

    async def capture_loop(self, *args: Any, **kwargs: Any) -> LoopResult:
        result = await self.original_loop(*args, **kwargs)
        self.loop_results.append(result)
        return result

    async def capture_completion(
        self,
        messages: list[dict[str, Any]],
        tools_json: list[dict[str, Any]] | None,
        /,
        *,
        tool_choice: str | None = None,
    ) -> Any:
        started = time.monotonic()
        response = await self.original_completion(messages, tools_json, tool_choice=tool_choice)
        usage = _usage_dict(response)
        if _message_is_continuation(messages):
            cache_read, cache_write = _cache_usage(usage)
            self.continuation_calls.append(
                {
                    "wall_seconds": time.monotonic() - started,
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                    "cache_read_tokens": cache_read,
                    "cache_write_tokens": cache_write,
                }
            )
        else:
            self.turn_output_tokens.append(usage.get("completion_tokens", 0))
        return response

    async def capture_member_completion(self, **kwargs: Any) -> Any:
        started = time.monotonic()
        response = await self.original_member_completion(**kwargs)
        model = kwargs["model"]
        roster_models = {llm.model for llm in self.bot._forecaster_llms}
        if model in roster_models:
            usage = _usage_dict(response)
            self.member_calls.setdefault(model, []).append(
                {
                    "wall_seconds": time.monotonic() - started,
                    "output_tokens": usage.get("completion_tokens", 0),
                }
            )
        return response

    async def capture_research(
        self,
        research_question: MetaculusQuestion,
        time_budget: Any = None,
        *,
        result_sink: Callable[[Any], None] | None = None,
    ) -> str:
        phase_started = time.monotonic()
        try:
            return await self.original_research(
                research_question,
                time_budget=time_budget,
                result_sink=result_sink,
            )
        finally:
            self.research_wall_seconds.append(time.monotonic() - phase_started)


async def run_question(bot: TemplateForecaster, question: MetaculusQuestion) -> dict[str, Any]:
    capture = _CallCapture(
        bot,
        agentic_gap_fill.run_agentic_loop,
        agentic_llm.acompletion,
        ft_general_llm.acompletion,
        bot.run_research,
    )

    reset_role_spend()
    started = time.monotonic()
    with (
        patch.object(agentic_gap_fill, "run_agentic_loop", capture.capture_loop),
        patch.object(agentic_llm, "acompletion", capture.capture_completion),
        patch.object(ft_general_llm, "acompletion", capture.capture_member_completion),
        patch.object(bot, "run_research", capture.capture_research),
    ):
        reports = await _forecast_with_callback_drain(lambda: bot.forecast_questions([question]))
    elapsed = time.monotonic() - started
    log_role_spend()

    loop_result = capture.loop_results[-1] if capture.loop_results else None
    telemetry = loop_result.telemetry if loop_result is not None else LoopTelemetry()
    transcript = loop_result.transcript if loop_result is not None else []
    peer_transcript = ""
    if loop_result is not None and loop_result.continuation_context is not None:
        peer_transcript = peer_transcript_renderer.render_peer_transcript(transcript)
    report = reports[0]
    spend_rows = [
        {
            "role": row.role,
            "key": row.key_alias,
            "usd": row.usd,
            "charged_usd": row.charged_usd,
            "calls": row.calls,
        }
        for row in role_spend_rows()
    ]
    return {
        "question_id": question.id_of_question,
        "post_id": question.id_of_post,
        "wall_seconds": {
            "total": elapsed,
            "research": sum(capture.research_wall_seconds),
            "research_loop": telemetry.wall_s,
            "continuation_forecast": sum(call["wall_seconds"] for call in capture.continuation_calls),
            "forecaster_members": {
                model: sum(call["wall_seconds"] for call in calls) for model, calls in capture.member_calls.items()
            },
        },
        "loop_telemetry": {
            "steps": telemetry.steps,
            "per_call_usage": [dataclasses.asdict(row) for row in telemetry.per_call_usage],
            "tool_calls": telemetry.tool_calls,
            "python_calls": telemetry.per_tool_counts.get("run_python", 0),
            "cache_read_tokens": telemetry.cache_read_tokens,
            "cache_write_tokens": telemetry.cache_write_tokens,
            "output_tokens_per_step": capture.turn_output_tokens,
            "findings_gate_rejections": {
                "lint": telemetry.lint_rejections,
                "provenance": telemetry.provenance_rejections,
                "conclude": telemetry.conclude_gate_rejections,
                "total": (
                    telemetry.lint_rejections + telemetry.provenance_rejections + telemetry.conclude_gate_rejections
                ),
            },
        },
        "continuation_forecast": {
            "calls": capture.continuation_calls,
            "cache_read_tokens": sum(call["cache_read_tokens"] for call in capture.continuation_calls),
            "cache_write_tokens": sum(call["cache_write_tokens"] for call in capture.continuation_calls),
        },
        "peer_transcript_chars": len(peer_transcript),
        "peer_transcript_approx_tokens": len(peer_transcript) // APPROX_CHARS_PER_TOKEN,
        "dollars_by_role": spend_rows,
        "total_spend_usd": sum(row["charged_usd"] or 0.0 for row in spend_rows),
        "mean_prediction": report.to_json()["prediction"],
        "comment": report.explanation,
        "peer_transcript": peer_transcript,
    }


QuestionRunner = Callable[[Any, MetaculusQuestion], Awaitable[dict[str, Any]]]


def _persist_question_result(
    output_dir: Path,
    results: list[dict[str, Any]],
    result: dict[str, Any],
    running_total: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    qid = result["question_id"]
    transcript_path = output_dir / f"{qid}.peer_transcript.txt"
    comment_path = output_dir / f"{qid}.comment.txt"
    transcript_path.write_text(result["peer_transcript"])
    comment_path.write_text(result["comment"])
    result["peer_transcript_file"] = transcript_path.name
    result["comment_file"] = comment_path.name
    (output_dir / "probe.json").write_text(
        json.dumps({"questions": results, "total_spend_usd": running_total}, indent=2)
    )


async def run_questions(
    bot: Any,
    questions: Sequence[MetaculusQuestion],
    *,
    output_dir: Path,
    max_usd: float | None,
    question_runner: QuestionRunner = run_question,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    running_total = 0.0
    for question in questions:
        if max_usd is not None and running_total > max_usd:
            logger.warning("SPEND_CAP: prior questions spent $%.4f above cap $%.4f; stopping", running_total, max_usd)
            break
        result = await question_runner(bot, question)
        results.append(result)
        running_total += result["total_spend_usd"]
        _persist_question_result(output_dir, results, result, running_total)
    return {"questions": results, "total_spend_usd": running_total}


def main() -> None:
    args = parse_args()
    apply_production_research_flags()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    questions = [load_question_by_qid(qid) for qid in args.qids]
    questions.extend(load_question_by_post_id(post_id) for post_id in args.post_ids)
    bot = build_forecaster(loop_only=args.loop_only)
    install_role_spend_tracker()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = DEFAULT_OUTPUT_DIR / timestamp
    result = asyncio.run(run_questions(bot, questions, output_dir=output_dir, max_usd=args.max_usd))
    print(json.dumps({**result, "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
