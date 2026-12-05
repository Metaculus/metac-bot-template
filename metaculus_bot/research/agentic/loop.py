"""The gap-fill v2 driver loop: the turn loop, its internal tool handlers, and its completion marker.

``run_agentic_loop`` is the entry point and ``_run_loop_body`` the turn loop;
between them they own message management, the soft-fail/timeout wrapper, and the
``GAP_FILL_V2`` completion marker. The cohesive subsystems the loop drives live
in siblings — ``tool_schemas`` (the advertised tool list), ``loop_state`` (state,
per-turn records, budget), ``provenance`` (URL/quote grounding + tiers),
``gates`` (W1-W4), ``dispatch`` (batch admission, absorption, tool messages) and
``artifact`` (the rendered findings section).

What stays here rather than moving out is load-bearing, not leftover:

* The three internal tool handlers (``set_research_plan`` / ``record_findings`` /
  ``conclude``) and ``_validate_findings_payload``, because they log this
  module's telemetry markers — ``GHOST_PRE`` / ``GHOST_PRE_JSON`` and the
  ``GAP_FILL_V2 quote_mismatch`` WARN are grepped and asserted on the
  ``...agentic.loop`` logger, so relocating them would silently re-key them.
* The per-CALL handler dispatch, which reaches those handlers (moving it to
  ``dispatch`` would close an import cycle).
* The pre-research forecast parser used by the ``GHOST_PRE`` marker.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import ValidationError

from metaculus_bot.constants import GAP_FILL_V2_EVIDENCE_FINDING_MAX_CHARS
from metaculus_bot.numeric.date_axis import to_epoch
from metaculus_bot.question_types import QuestionType
from metaculus_bot.research.agentic import python_tool
from metaculus_bot.research.agentic.artifact import detachment_lint, render_findings
from metaculus_bot.research.agentic.dispatch import (
    _absorb_tool_results,
    _admit_tool_calls,
    _append_tool_messages,
    _format_tool_content,
    _parse_arguments,
    _tool_error_result,
)
from metaculus_bot.research.agentic.gates import (
    _PLAN_REQUIRED_NUDGE,
    _actions_cite_fetch,  # noqa: F401  # re-export: tests/test_agentic_loop.py imports it from this module
    _apply_findings_telemetry,
    _bank_findings,
    _check_image_provenance,
    _coerce_pending_leads,
    _coerce_planned_gaps,
    _evaluate_conclude_gate,
    _finding_content_key,
    _FindingsValidation,
)
from metaculus_bot.research.agentic.image_messages import (
    bind_image_materialization,
    image_reference_message,
    image_source_urls,
)
from metaculus_bot.research.agentic.llm import DefaultLlmCall, LlmCall, build_default_llm_call
from metaculus_bot.research.agentic.loop_state import (
    _budget_line,
    _extract_tool_calls,
    _get_field,
    _LoopState,
    _must_conclude,
    _replay_response_message,
    _ToolCall,
    _ToolExecutionResult,
    cache_token_usage,
    parse_replay_message,
)
from metaculus_bot.research.agentic.provenance import (
    _SPAN_JOINER_MAX_CHARS,  # noqa: F401  # re-export: tests/test_agentic_gates.py imports it from this module
    _harvest_provenance,
    _harvest_verification_tiers,
    _iter_normalized_urls,
    _method_to_tier,  # noqa: F401  # re-export: tests/test_agentic_tools.py imports it from this module
    _normalize_quote_text,  # noqa: F401  # re-export: tests/test_agentic_gates.py imports it from this module
    _normalize_url,
)
from metaculus_bot.research.agentic.tool_schemas import (
    _INTERNAL_TOOL_NAMES,
    _INTERNAL_TOOL_TIMEOUT_S,
    _tool_schemas,
)
from metaculus_bot.research.agentic.types import (
    CallUsage,
    ContinuationContext,
    Finding,
    FindingSupport,
    LoopConfig,
    LoopResult,
    LoopTelemetry,
    ResearchPlan,
    ToolOutcome,
    ToolSpec,
)
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.structured_output_schema import (
    BinaryStructured,
    DateStructured,
    MultipleChoiceStructured,
    NumericStructured,
    extract_json_block,
    parse_structured_block,
)

logger = logging.getLogger(__name__)

_NUDGE = "call conclude or use tools"


def _materialize_text_proposal(raw: dict[str, Any], state: _LoopState) -> tuple[dict[str, Any] | None, str | None]:
    forbidden = {"quote", "retrieved_how", "supports", "verification_tier", "finding_id"} & raw.keys()
    if forbidden:
        return None, f"source evidence fields are code-owned: {', '.join(sorted(forbidden))}"
    refs = raw.get("evidence_refs")
    if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) for ref in refs):
        return None, "text findings require delivered evidence_refs"
    if len(refs) != len(set(refs)) or any(ref not in state.delivered_evidence for ref in refs):
        return None, "unknown or undelivered evidence_ref; use a numbered passage from an earlier tool result"
    evidence = [state.delivered_evidence[ref] for ref in refs]
    if sum(len(item.text) for item in evidence) > GAP_FILL_V2_EVIDENCE_FINDING_MAX_CHARS:
        return None, (
            f"cited evidence exceeds {GAP_FILL_V2_EVIDENCE_FINDING_MAX_CHARS} characters; choose a smaller adequate set"
        )
    if raw.get("evidence_kind") == "run_python" and any(item.retrieval_method != "run_python" for item in evidence):
        return None, "run_python findings require computed evidence"
    source_url = raw.get("source_url")
    if source_url is not None and source_url != evidence[0].source_url:
        return None, "source_url disagrees with cited evidence_ref source"
    return {
        **raw,
        "source_url": evidence[0].source_url,
        "quote": evidence[0].text,
        "retrieved_how": evidence[0].retrieval_method,
        "supports": [
            FindingSupport(
                source_url=item.source_url,
                quote=item.text,
                retrieved_how=item.retrieval_method,
                content_origin=item.content_origin,
                evidence_ref=item.ref,
                clipped=item.clipped,
            ).model_dump()
            for item in evidence
        ],
    }, None


def _finding_provenance_reason(finding: Finding, state: _LoopState) -> str | None:
    if finding.replaces_finding_id and finding.replaces_finding_id not in {
        existing.finding_id for existing in state.findings
    }:
        return "replaces_finding_id is not a banked finding identity"
    if finding.replaces_finding_id:
        duplicate_index = state.seen_finding_keys.get(_finding_content_key(finding))
        if duplicate_index is not None and state.findings[duplicate_index].finding_id != finding.replaces_finding_id:
            return "replacement content already belongs to another current finding; cite that finding or revise the proposal"
    return _check_image_provenance(finding, state)


def _project_finding_identity(finding: Finding, index: int, owners: dict[str, str | None]) -> str | None:
    """Reserve semantic content within one proposal batch before it is banked."""
    content_key = _finding_content_key(finding)
    if finding.replaces_finding_id:
        if owners.get(content_key) not in {None, finding.replaces_finding_id}:
            return "replacement content already belongs to another current finding; cite that finding or revise the proposal"
        for key, owner in list(owners.items()):
            if owner == finding.replaces_finding_id:
                del owners[key]
        owners[content_key] = finding.replaces_finding_id
    else:
        owners.setdefault(content_key, f"pending_{index}")
    return None


def _validate_findings_payload(
    raw_findings: Any,
    state: _LoopState,
    *,
    label: Literal["findings", "final_findings"],
) -> _FindingsValidation:
    if raw_findings is None:
        return _FindingsValidation([], [], 0, 0, 0)
    if not isinstance(raw_findings, list):
        return _FindingsValidation([], [f"{label} must be a list"], 0, 0, 0)

    accepted: list[Finding] = []
    rejected: list[str] = []
    lint_rejections = 0
    provenance_rejections = 0
    quote_mismatch_warnings = 0
    projected_key_owners = {_finding_content_key(finding): finding.finding_id for finding in state.findings}
    for index, raw_finding in enumerate(raw_findings):
        if not isinstance(raw_finding, dict):
            rejected.append(f"{label}[{index}] invalid: expected an object")
            continue
        if raw_finding.get("evidence_kind", "text") in ("text", "run_python"):
            proposal, reason = _materialize_text_proposal(raw_finding, state)
            if reason is not None:
                provenance_rejections += 1
                rejected.append(f"{label}[{index}] rejected: {reason}")
                continue
            assert proposal is not None
            candidate = proposal
        else:
            candidate = raw_finding
        try:
            finding = Finding.model_validate(candidate)
        except ValidationError as exc:
            rejected.append(f"{label}[{index}] invalid: {exc.errors()[0]['msg']}")
            continue
        violations = detachment_lint(finding)
        if violations:
            lint_rejections += 1
            rejected.append(f"{label}[{index}] rejected: {'; '.join(violations)}")
            continue
        provenance_reason = _finding_provenance_reason(finding, state) or _project_finding_identity(
            finding, index, projected_key_owners
        )
        if provenance_reason is not None:
            provenance_rejections += 1
            rejected.append(f"{label}[{index}] rejected: {provenance_reason}")
            continue
        accepted.append(finding)
    return _FindingsValidation(accepted, rejected, lint_rejections, provenance_rejections, quote_mismatch_warnings)


async def _record_findings_tool(state: _LoopState, arguments: dict[str, Any]) -> ToolOutcome:
    validation = _validate_findings_payload(arguments.get("findings"), state, label="findings")
    banked, duplicates = _bank_findings(state, validation.accepted)
    _apply_findings_telemetry(state, validation)

    lines = [f"Recorded {banked} finding(s)."]
    if banked:
        lines.append("Current finding identities: " + ", ".join(f.finding_id or "" for f in state.findings))
    if duplicates:
        lines.append(f"Skipped {duplicates} finding(s) already recorded earlier in this run.")
    if validation.rejected:
        lines.append("Rejected:")
        lines.extend(f"- {item}" for item in validation.rejected)
    return ToolOutcome(content_markdown="\n".join(lines), method="internal")


def _summarize_dry_run(dry_run_forecast: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize a dry-run forecast for the GHOST_PRE_JSON marker."""
    if not isinstance(dry_run_forecast, dict):
        return None
    raw_text = f"```json\n{json.dumps(dry_run_forecast, separators=(',', ':'))}\n```"
    return _parse_dry_run_forecast(raw_text)


async def _set_research_plan_tool(state: _LoopState, arguments: dict[str, Any], config: LoopConfig) -> ToolOutcome:
    """Register the driver's turn-one research plan (W1).

    Stores ``state.research_plan`` (W2 reads its gaps for conclude-time
    accounting) and emits GHOST_PRE / GHOST_PRE_JSON before research, for comparison
    with the continuation forecast.
    """
    gaps, gap_issues = _coerce_planned_gaps(arguments.get("gaps"), max_gaps=config.max_gaps)
    # Rejected, never stored, so the W1 and W2 gates stay armed: docs/agentic_gap_fill.md "The findings gates".
    if not gaps:
        notes = "; ".join(gap_issues) if gap_issues else "provide at least one ranked research gap"
        return ToolOutcome(
            content_markdown=f"Research plan rejected: {_PLAN_REQUIRED_NUDGE} ({notes}).",
            method="internal",
            status="error",
        )

    sensitive = arguments.get("sensitive_assumptions")
    sensitive_assumptions = [item for item in sensitive if isinstance(item, str)] if isinstance(sensitive, list) else []
    raw_dry_run_forecast = arguments.get("dry_run_forecast")
    dry_run_forecast = raw_dry_run_forecast if isinstance(raw_dry_run_forecast, dict) else None

    state.research_plan = ResearchPlan(
        dry_run_forecast=dry_run_forecast,
        sensitive_assumptions=sensitive_assumptions,
        gaps=gaps,
    )
    state.telemetry.plan_gaps = len(gaps)

    forecast = _summarize_dry_run(dry_run_forecast)
    logger.info(
        "%sGHOST_PRE: gaps=%s sensitive_assumptions=%s",
        state.log_prefix,
        len(gaps),
        len(sensitive_assumptions),
    )
    if forecast is not None:
        logger.info("%sGHOST_PRE_JSON: %s", state.log_prefix, json.dumps(forecast, separators=(",", ":")))
    elif raw_dry_run_forecast is not None:
        # Non-random loss, not just a suppressed line: see docs/agentic_gap_fill.md on pre-research forecasts.
        logger.warning(
            "%sGHOST_PRE_JSON suppressed: dry_run_forecast did not parse into a structured forecast; "
            "this question's ghost pair will have no pre-research half",
            state.log_prefix,
        )

    lines = [f"Research plan set: {len(gaps)} gap(s), {len(sensitive_assumptions)} sensitive assumption(s)."]
    if gap_issues:
        lines.append("Notes:")
        lines.extend(f"- {item}" for item in gap_issues)
    return ToolOutcome(content_markdown="\n".join(lines), method="internal")


async def _conclude_tool(
    state: _LoopState, arguments: dict[str, Any], config: LoopConfig, now: Callable[[], float]
) -> ToolOutcome:
    gate_block = _evaluate_conclude_gate(state, arguments, config, now)
    if gate_block is not None:
        return gate_block

    validation = _validate_findings_payload(arguments.get("final_findings"), state, label="final_findings")
    pending_leads, pending_errors = _coerce_pending_leads(arguments.get("pending_leads"))
    banked, duplicates = _bank_findings(state, validation.accepted)
    state.pending_leads = pending_leads
    _apply_findings_telemetry(state, validation)
    state.explicit_conclude = True
    state.stop_loop = True

    lines = [f"Concluded with {banked} final finding(s) and {len(pending_leads)} pending lead(s)."]
    if banked:
        lines.append("Current finding identities: " + ", ".join(f.finding_id or "" for f in state.findings))
    if duplicates:
        lines.append(f"Skipped {duplicates} final finding(s) already recorded earlier in this run.")
    if validation.rejected or pending_errors:
        lines.append("Rejected:")
        lines.extend(f"- {item}" for item in [*validation.rejected, *pending_errors])
    return ToolOutcome(content_markdown="\n".join(lines), method="internal")


async def _run_tool_handler(
    tool_call: _ToolCall,
    arguments: dict[str, Any],
    timeout_s: float,
    *,
    tools_by_name: dict[str, ToolSpec],
    state: _LoopState,
    config: LoopConfig,
    now: Callable[[], float],
) -> ToolOutcome:
    """Dispatch one tool call under its timeout, folding every failure into an outcome."""
    try:
        # Bind inside the boundary: a bad argument becomes an error outcome, not a batch abort.
        if tool_call.name == "set_research_plan":
            handler = _set_research_plan_tool(state, arguments, config)
        elif tool_call.name == "record_findings":
            handler = _record_findings_tool(state, arguments)
        elif tool_call.name == "conclude":
            handler = _conclude_tool(state, arguments, config, now)
        else:
            handler = tools_by_name[tool_call.name].handler(**arguments)
        raw_outcome = await asyncio.wait_for(handler, timeout=timeout_s)
        return ToolOutcome.model_validate(raw_outcome)
    except TimeoutError:
        return ToolOutcome(
            content_markdown=f"Tool timed out after {timeout_s:.2f}s.",
            method="internal",
            status="timeout",
        )
    except ValidationError as exc:
        return ToolOutcome(
            content_markdown=f"Tool returned invalid outcome: {exc.errors()[0]['msg']}",
            method="internal",
            status="error",
        )
    except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except  # tool-execution boundary: any tool failure becomes an error outcome, never a loop crash
        return ToolOutcome(
            content_markdown=f"{type(exc).__name__}: {exc}",
            method="internal",
            status="error",
        )


async def _execute_one_tool_call(
    tool_call: _ToolCall,
    tools_by_name: dict[str, ToolSpec],
    state: _LoopState,
    config: LoopConfig,
    *,
    now: Callable[[], float],
) -> _ToolExecutionResult:
    try:
        arguments = _parse_arguments(tool_call.arguments)
    except (json.JSONDecodeError, ValueError) as exc:
        return _tool_error_result(tool_call, f"Invalid tool arguments: {exc}", config.max_result_chars)

    if tool_call.name in _INTERNAL_TOOL_NAMES:
        timeout_s = _INTERNAL_TOOL_TIMEOUT_S
    else:
        spec = tools_by_name.get(tool_call.name)
        if spec is None:
            return _tool_error_result(tool_call, f"Unknown tool: {tool_call.name}", config.max_result_chars)
        timeout_s = spec.timeout_s

    outcome = await _run_tool_handler(
        tool_call,
        arguments,
        timeout_s,
        tools_by_name=tools_by_name,
        state=state,
        config=config,
        now=now,
    )

    provenance_urls, provenance_text = _harvest_provenance(tool_call.name, arguments, outcome)
    provenance_tiers = _harvest_verification_tiers(tool_call.name, arguments, outcome)
    return _ToolExecutionResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        content=_format_tool_content(tool_call.name, outcome, config.max_result_chars),
        method=outcome.method,
        provenance_urls=provenance_urls,
        provenance_text=provenance_text,
        provenance_tiers=provenance_tiers,
        image_views=outcome.image_views,
        outcome=outcome,
    )


async def _execute_tool_batch(
    tool_calls: list[_ToolCall],
    *,
    tools_by_name: dict[str, ToolSpec],
    state: _LoopState,
    config: LoopConfig,
    now: Callable[[], float],
    must_conclude: bool,
) -> None:
    admitted = _admit_tool_calls(tool_calls, state, config, must_conclude=must_conclude)
    results = await asyncio.gather(
        *[_execute_one_tool_call(tool_call, tools_by_name, state, config, now=now) for tool_call in admitted.accepted]
    )
    _absorb_tool_results(state, results)
    _append_tool_messages(
        tool_calls,
        admitted,
        results,
        state=state,
        config=config,
        budget_line=_budget_line(state, config, now),
    )


def _freeze_result(
    state: _LoopState,
    findings_markdown: str,
) -> LoopResult:
    state.telemetry.findings_count = len(state.findings)
    state.telemetry.pending_leads_count = len(state.pending_leads)
    state.telemetry.concluded_early = state.explicit_conclude and not state.telemetry.deadline_hit
    state.telemetry.wall_s = max(0.0, state.telemetry.wall_s)
    return LoopResult(
        findings_markdown=findings_markdown,
        telemetry=state.telemetry,
        transcript=copy.deepcopy(state.messages),
        image_views=list(state.image_views_by_id.values()),
        image_sources={image_id: sorted(sources) for image_id, sources in state.image_sources_by_id.items()},
        image_observations=copy.deepcopy(state.image_observations_by_id),
        delivered_evidence=list(state.delivered_evidence.values()),
    )


def _log_completion(state: _LoopState, log_prefix: str) -> None:
    """Emit this run's single GAP_FILL_V2 marker line (fields: docs/agentic_gap_fill.md "Telemetry")."""
    per_tool = state.telemetry.per_tool_counts
    searches = per_tool.get("search_news", 0) + per_tool.get("search_web", 0)
    conclusion_usage = (
        state.telemetry.per_call_usage[-1] if state.explicit_conclude and state.telemetry.per_call_usage else None
    )
    logger.info(
        "%sGAP_FILL_V2: model=%s steps=%s tool_calls=%s searches=%s fetches=%s rendered=%s reads=%s "
        "dup_tool_calls=%s deadline_hit=%s concluded_early=%s wall_s=%.2f findings=%s "
        "pending_leads=%s lint_rejections=%s provenance_rejections=%s quote_mismatch_warnings=%s "
        "plan_gaps=%s plan_skipped=%s conclude_gate_rejections=%s python_calls=%s cache_read_tokens=%s "
        "cache_write_tokens=%s fallback_config=%s conclusion_cache_read_tokens=%s conclusion_cache_write_tokens=%s error=%s",
        log_prefix,
        state.telemetry.model,
        state.telemetry.steps,
        state.telemetry.tool_calls,
        searches,
        per_tool.get("fetch", 0),
        state.telemetry.rendered_fetches,
        per_tool.get("read_document", 0),
        state.telemetry.dup_tool_calls,
        state.telemetry.deadline_hit,
        state.explicit_conclude and not state.telemetry.deadline_hit,
        state.telemetry.wall_s,
        len(state.findings),
        len(state.pending_leads),
        state.telemetry.lint_rejections,
        state.telemetry.provenance_rejections,
        state.telemetry.quote_mismatch_warnings,
        state.telemetry.plan_gaps,
        state.telemetry.plan_skipped,
        state.telemetry.conclude_gate_rejections,
        per_tool.get("run_python", 0),
        state.telemetry.cache_read_tokens,
        state.telemetry.cache_write_tokens,
        state.fallback_config,
        conclusion_usage.cache_read_tokens if conclusion_usage else 0,
        conclusion_usage.cache_write_tokens if conclusion_usage else 0,
        state.telemetry.error,
    )


# Derive supported types from the shared question-type definition.
_GHOST_QTYPES: tuple[QuestionType, ...] = get_args(QuestionType)


def _declared_qtype(raw_text: str) -> QuestionType | None:
    """Read the structured block's declared type before calling the matching parser."""
    raw = extract_json_block(raw_text)
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    declared = payload.get("question_type")
    return declared if declared in _GHOST_QTYPES else None


def _parse_dry_run_forecast(raw_text: str) -> dict[str, Any] | None:
    """Parse a structured dry-run forecast into its telemetry representation."""
    declared_type = _declared_qtype(raw_text)
    candidate_qtypes = (declared_type,) if declared_type is not None else _GHOST_QTYPES
    for qtype in candidate_qtypes:
        block = parse_structured_block(raw_text, qtype)
        if isinstance(block, BinaryStructured):
            return {"qtype": "binary", "prob": float(block.posterior_prob)}
        if isinstance(block, MultipleChoiceStructured):
            return {
                "qtype": "multiple_choice",
                "option_probs": {name: float(prob) for name, prob in block.option_probs.items()},
            }
        if isinstance(block, NumericStructured) and block.declared_percentiles:
            declared = {float(pct): float(value) for pct, value in block.declared_percentiles.items()}
            return {"qtype": "numeric", "declared_percentiles": declared, "median": declared.get(0.5)}
        if isinstance(block, DateStructured):
            declared = {float(pct): to_epoch(moment) for pct, moment in block.declared_percentiles.items()}
            return {"qtype": "date", "declared_percentiles": declared, "median": declared.get(0.5)}
    return None


def _accumulate_cache_usage(telemetry: LoopTelemetry, response: Any, tool_call_count: int) -> None:
    usage = _get_field(response, "usage")
    cache_read, cache_write = cache_token_usage(response)
    telemetry.per_call_usage.append(
        CallUsage(
            step=telemetry.steps + 1,
            prompt_tokens=_get_field(usage, "prompt_tokens") or 0,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            completion_tokens=_get_field(usage, "completion_tokens") or 0,
            tool_calls=tool_call_count,
        )
    )
    telemetry.cache_read_tokens += cache_read
    telemetry.cache_write_tokens += cache_write


async def _run_loop_body(
    *,
    state: _LoopState,
    tools: list[ToolSpec],
    config: LoopConfig,
    llm_call: LlmCall,
    continuation_call: LlmCall,
    log_prefix: str,
    now: Callable[[], float],
) -> LoopResult:
    tools_by_name = {tool.name: tool for tool in tools}
    offered_tools = _tool_schemas(tools)

    while not state.stop_loop and state.telemetry.steps < config.max_steps:
        response = await llm_call(state.messages, offered_tools)
        must_conclude = _must_conclude(state, config, now)
        replay = _replay_response_message(response)
        assistant_message = parse_replay_message(replay)
        state.messages.append(replay)
        _accumulate_cache_usage(state.telemetry, response, len(_extract_tool_calls(assistant_message)))
        state.telemetry.steps += 1

        tool_calls = _extract_tool_calls(assistant_message)
        finish_reason = _get_field(_get_field(response, "choices")[0], "finish_reason")
        if finish_reason == "refusal" or (
            state.telemetry.steps == 1
            and finish_reason == "stop"
            and not assistant_message.get("content")
            and not tool_calls
        ):
            state.telemetry.refusal = True
            break
        if tool_calls:
            await _execute_tool_batch(
                tool_calls,
                tools_by_name=tools_by_name,
                state=state,
                config=config,
                now=now,
                must_conclude=must_conclude,
            )
            continue

        if state.nudged_for_no_action:
            state.stop_loop = True
            break

        state.messages.append({"role": "user", "content": _NUDGE})
        state.nudged_for_no_action = True

    return _finalize_loop_exit(state, now, log_prefix, tools=offered_tools, llm_call=continuation_call, config=config)


def _continuation_context(
    state: _LoopState, tools: list[dict[str, Any]], llm_call: LlmCall, config: LoopConfig
) -> ContinuationContext | None:
    if not state.telemetry.steps:
        return None
    messages = copy.deepcopy(state.messages)
    if messages[-1] == {"role": "user", "content": _NUDGE}:
        messages.pop()
    answered = {message.get("tool_call_id") for message in messages if message.get("role") == "tool"}
    for message in list(messages):
        for call in message.get("tool_calls", []):
            if call["id"] not in answered:
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": "Tool call cancelled."})
    return ContinuationContext(messages, tools, llm_call, config.model)


# Jitter allowance for the deadline-versus-inner-timeout test below; see docs/agentic_gap_fill.md.
_DEADLINE_SLOP_S = 0.5


def _finalize_loop_exit(
    state: _LoopState,
    now_fn: Callable[[], float],
    log_prefix: str,
    *,
    tools: list[dict[str, Any]],
    llm_call: LlmCall,
    config: LoopConfig,
) -> LoopResult:
    """Shared soft-fail tail for the deadline-hit and crash exits of the outer
    ``wait_for``: stamp elapsed wall time, render whatever findings were banked,
    emit the completion marker, and freeze. Callers set ``deadline_hit`` /
    ``error`` on ``state.telemetry`` before calling."""
    state.telemetry.wall_s = now_fn() - state.started_at_s
    findings_markdown = render_findings(state.findings, state.pending_leads)
    _log_completion(state, log_prefix)
    result = _freeze_result(state, findings_markdown)
    result.continuation_context = _continuation_context(state, tools, llm_call, config)
    return result


async def run_agentic_loop(
    system_prompt: str,
    user_brief: str,
    tools: list[ToolSpec],
    config: LoopConfig,
    *,
    llm_call: LlmCall | None = None,
    log_prefix: str = "",
    fallback_config: bool = False,
    now: Callable[[], float] | None = None,
    initial_images: list[ImageView] | None = None,
) -> LoopResult:
    now_fn = now or time.monotonic
    base_call = llm_call or build_default_llm_call(config)
    state = _LoopState(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_brief},
        ],
        started_at_s=now_fn(),
        deadline_at_s=now_fn() + config.wall_deadline_s,
        log_prefix=log_prefix,
        fallback_config=fallback_config,
    )
    state.telemetry.model = config.model
    for view in initial_images or []:
        state.image_views_by_id.setdefault(view.image_id, view)
        state.image_sources_by_id.setdefault(view.image_id, set()).update(image_source_urls(view))
        state.image_observations_by_id.setdefault(view.image_id, []).append(view.metadata())
    if state.image_views_by_id:
        state.delivered_image_ids.update(state.image_views_by_id)
        image_message = image_reference_message(state.image_views_by_id, label="Resolution-source images follow.")
        state.messages[1]["content"] = [{"type": "text", "text": user_brief}, *image_message["content"]]
    call = bind_image_materialization(base_call, state.image_views_by_id, state.image_sources_by_id)
    continuation_base = base_call.single_attempt if isinstance(base_call, DefaultLlmCall) else base_call
    continuation_call = bind_image_materialization(
        continuation_base, state.image_views_by_id, state.image_sources_by_id
    )
    # Briefing URLs ground non-discrepancy findings only: docs/agentic_gap_fill.md "The findings gates".
    state.briefing_urls = set(_iter_normalized_urls(user_brief))
    for sources in state.image_sources_by_id.values():
        state.briefing_urls.update(url for source in sources if (url := _normalize_url(source)) is not None)

    temporary_directory = tempfile.TemporaryDirectory(prefix="agentic-python-")

    workspace_token = python_tool.workspace.set(
        python_tool.PythonWorkspace(Path(temporary_directory.name), max_result_chars=config.max_result_chars)
    )
    try:
        return await asyncio.wait_for(
            _run_loop_body(
                state=state,
                tools=tools,
                config=config,
                llm_call=call,
                continuation_call=continuation_call,
                log_prefix=log_prefix,
                now=now_fn,
            ),
            timeout=config.wall_deadline_s,
        )
    except asyncio.CancelledError:
        raise
    except TimeoutError as exc:
        # Classify by elapsed wall time: an inner connection timeout lands in this except too.
        elapsed = now_fn() - state.started_at_s
        if elapsed >= config.wall_deadline_s - _DEADLINE_SLOP_S:
            state.telemetry.deadline_hit = True
        else:
            logger.exception("%sAgentic loop hit a non-deadline TimeoutError; soft-failing", log_prefix)
            # Newline-sanitize: the marker regex captures error= to end-of-line.
            state.telemetry.error = repr(exc).replace("\n", " ")
        return _finalize_loop_exit(
            state,
            now_fn,
            log_prefix,
            tools=_tool_schemas(tools) if state.telemetry.steps else [],
            llm_call=continuation_call,
            config=config,
        )
    except Exception as exc:  # HARNESS-SCAN-EXEMPT-broad-except  # sanctioned package boundary: mirror v1 soft-fail contract and never raise past the harness except on cancellation
        logger.exception("%sAgentic loop failed; soft-failing to banked findings if any", log_prefix)
        # error= is the only field separating a crash from an idle run; sanitize for the marker regex.
        state.telemetry.error = repr(exc).replace("\n", " ")
        return _finalize_loop_exit(
            state,
            now_fn,
            log_prefix,
            tools=_tool_schemas(tools) if state.telemetry.steps else [],
            llm_call=continuation_call,
            config=config,
        )
    finally:
        python_tool.workspace.reset(workspace_token)
        temporary_directory.cleanup()


__all__ = ["LlmCall", "run_agentic_loop"]
