"""Turning one assistant turn's tool calls into exactly one tool message each.

Three stages, in order. ADMISSION (``_admit_tool_calls``) applies the plan gate,
the call budget and duplicate detection, bumping the accepted calls' counters
before any handler runs. ABSORPTION (``_absorb_tool_results``) folds a batch's
provenance URLs, verification tiers and per-method counters into the loop state.
EMISSION (``_append_tool_messages``) writes one tool message per
``tool_call_id`` in the assistant's original order — anything else and the next
LLM turn 400s. The content builders for a refused, unknown or failed call live
here too, since a rejection has to render in exactly the shape a real outcome
does.

The per-CALL handler dispatch stays in ``loop.py``: it reaches the internal
``set_research_plan`` / ``record_findings`` / ``conclude`` handlers, which emit
the loop's own telemetry markers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from metaculus_bot.constants import GAP_FILL_V2_EVIDENCE_PASSAGE_MAX_CHARS, GAP_FILL_V2_TOOL_BUDGET_LINE_RESERVE_CHARS
from metaculus_bot.research.agentic.gates import _PLAN_REQUIRED_NUDGE
from metaculus_bot.research.agentic.image_messages import image_reference_message, image_source_urls
from metaculus_bot.research.agentic.loop_state import (
    _LoopState,
    _ToolCall,
    _ToolExecutionResult,
)
from metaculus_bot.research.agentic.provenance import _TIER_RANK, _normalize_quote_text, _normalize_url
from metaculus_bot.research.agentic.tool_schemas import _INTERNAL_TOOL_NAMES
from metaculus_bot.research.agentic.types import DeliveredEvidence, LoopConfig, ToolOutcome


def _truncate_content(content: str, max_chars: int) -> tuple[str, bool]:
    if len(content) <= max_chars:
        return content, False
    marker = f"\n[truncated at {len(content)} chars]"
    clipped = content[: max(0, max_chars - len(marker))].rstrip()
    return f"{clipped}{marker}", True


def _tool_metadata_lines(tool_name: str, outcome: ToolOutcome, max_chars: int) -> list[str]:
    lines = [f"tool: {tool_name}", f"status: {outcome.status}"]
    if outcome.method:
        lines.append(f"method: {outcome.method}")
    if outcome.local_file is not None:
        lines.append(f"local file: {outcome.local_file}")
    if outcome.links:
        links = [f"- {link}" for link in outcome.links]
        candidate = [*lines, "links:"]
        metadata_limit = max_chars // 2
        for link in links:
            if len("\n".join([*candidate, link])) > metadata_limit:
                break
            candidate.append(link)
        if len(candidate) > len(lines) + 1:
            lines = candidate
    if outcome.truncated and "[truncated at " not in outcome.content_markdown:
        lines.append("truncated: true")
    return lines


def tool_content_body_budget(tool_name: str, outcome: ToolOutcome, max_chars: int) -> int:
    """Characters available for a body after the exact bounded metadata envelope."""
    metadata = "\n".join(_tool_metadata_lines(tool_name, outcome, max_chars))
    return max(0, max_chars - len(metadata) - 2 - GAP_FILL_V2_TOOL_BUDGET_LINE_RESERVE_CHARS)


def _format_tool_content(tool_name: str, outcome: ToolOutcome, max_chars: int) -> str:
    body_budget = tool_content_body_budget(tool_name, outcome, max_chars)
    body, truncated = _truncate_content(outcome.content_markdown, body_budget)
    effective = outcome.model_copy(update={"content_markdown": body, "truncated": outcome.truncated or truncated})
    lines = _tool_metadata_lines(tool_name, effective, max_chars)
    revised_budget = max(
        0,
        max_chars - len("\n".join(lines)) - 2 - GAP_FILL_V2_TOOL_BUDGET_LINE_RESERVE_CHARS,
    )
    if len(body) > revised_budget:
        body, _ = _truncate_content(outcome.content_markdown, revised_budget)
        effective = effective.model_copy(update={"content_markdown": body, "truncated": True})
        lines = _tool_metadata_lines(tool_name, effective, max_chars)
    if effective.content_markdown:
        lines.append("")
        lines.append(effective.content_markdown)
    return "\n".join(lines)[:max_chars]


def _with_budget_line(content: str, budget_line: str, max_chars: int) -> str:
    """Put the bounded budget status in the header, leaving continuation markers last."""
    content, _ = _truncate_content(content, max_chars)
    budget_capacity = max(0, max_chars - len(content))
    bounded_budget_line = budget_line[: min(GAP_FILL_V2_TOOL_BUDGET_LINE_RESERVE_CHARS, budget_capacity)]
    header, separator, body = content.partition("\n\n")
    return f"{header}{bounded_budget_line}\n\n{body}" if separator else f"{content}{bounded_budget_line}"


def _parse_arguments(arguments: str) -> dict[str, Any]:
    if not arguments.strip():
        return {}
    parsed = json.loads(arguments)
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed


def _tool_error_result(tool_call: _ToolCall, message: str, max_result_chars: int) -> _ToolExecutionResult:
    """Synthesize the error tool-response for a call that never reached its handler."""
    outcome = ToolOutcome(content_markdown=message, method="internal", status="error")
    return _ToolExecutionResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        content=_format_tool_content(tool_call.name, outcome, max_result_chars),
    )


def _normalized_call_key(tool_call: _ToolCall) -> tuple[str, str]:
    """(tool, normalized-args) identity for exact-duplicate detection.

    JSON args are re-serialized with sorted keys so key-order shuffles still
    count as the same call; unparseable args fall back to the raw string.
    """
    try:
        normalized = json.dumps(json.loads(tool_call.arguments or "{}"), sort_keys=True)
    except (json.JSONDecodeError, ValueError):
        normalized = tool_call.arguments
    return (tool_call.name, normalized)


_DUPLICATE_CALL_WARNING = (
    "\n[note: this exact tool call was already made earlier in this run — "
    "its result will not have changed. Vary the query/URL or move on.]"
)

_SOURCE_CONTINUATION_RE = re.compile(
    r"\n\[truncated at (?P<offset>\d+) of (?P<total>\d+) chars — call again with start_char=(?P=offset)\]"
)


def _budget_rejected_content(tool_name: str, config: LoopConfig) -> str:
    outcome = ToolOutcome(
        content_markdown=(
            "Tool call rejected: the research budget is exhausted or you must conclude now. "
            "No further external tool calls will run — call conclude to finish, "
            "or record_findings to bank what you already have."
        ),
        method="internal",
        status="error",
    )
    return _format_tool_content(tool_name, outcome, config.max_result_chars)


def _plan_rejected_content(tool_name: str, config: LoopConfig) -> str:
    outcome = ToolOutcome(
        content_markdown=f"Tool call rejected: {_PLAN_REQUIRED_NUDGE}.",
        method="internal",
        status="error",
    )
    return _format_tool_content(tool_name, outcome, config.max_result_chars)


@dataclass
class _AdmittedCalls:
    """Which calls in one batch run, and why each of the rest was refused."""

    accepted: list[_ToolCall]
    duplicate_call_ids: set[str]
    rejected_call_ids: set[str]
    plan_rejected_call_ids: set[str]


def _admit_tool_calls(
    tool_calls: list[_ToolCall], state: _LoopState, config: LoopConfig, *, must_conclude: bool = False
) -> _AdmittedCalls:
    """Apply the plan gate, the call budget, and duplicate detection to one batch.

    Mutates ``state`` exactly as the inline version did — the accepted calls'
    counters are bumped here, before any handler runs, and the plan nudge is
    recorded once per gated batch.
    """
    admitted = _AdmittedCalls(
        accepted=[], duplicate_call_ids=set(), rejected_call_ids=set(), plan_rejected_call_ids=set()
    )

    # Plan gate (W1): external tool calls are rejected until set_research_plan
    # has run. Checked once per batch (before gather), so a parallel batch of
    # external calls emitted before any plan is all rejected together and counts
    # as a single nudge — a driver gets config.max_plan_nudges turns to plan,
    # after which the loop soft-continues (plan_skipped) rather than wedging.
    # Internal tools (set_research_plan/record_findings/conclude) are never
    # plan-gated, so the driver can always plan, bank, or finish.
    plan_gate_active = state.research_plan is None and not state.plan_skipped

    # Clamp the batch to the remaining call slots. With parallel_tool_calls a
    # single turn can emit more calls than budget allows; without this an
    # over-budget batch executes (and bills) every external call, overshooting
    # the max_tool_calls anytime ceiling. Internal bookkeeping tools
    # (record_findings/conclude) are never rejected so the driver can always
    # bank/finish. Rejected calls are NOT counted as executed, so
    # telemetry.tool_calls stays consistent with _must_conclude's gate.
    for tool_call in tool_calls:
        is_internal = tool_call.name in _INTERNAL_TOOL_NAMES
        if not is_internal and (must_conclude or state.telemetry.tool_calls >= config.max_tool_calls):
            admitted.rejected_call_ids.add(tool_call.id)
            continue
        if not is_internal and plan_gate_active:
            admitted.plan_rejected_call_ids.add(tool_call.id)
            continue
        state.telemetry.tool_calls += 1
        state.telemetry.per_tool_counts[tool_call.name] = state.telemetry.per_tool_counts.get(tool_call.name, 0) + 1
        call_key = _normalized_call_key(tool_call)
        if call_key in state.seen_tool_calls:
            state.telemetry.dup_tool_calls += 1
            admitted.duplicate_call_ids.add(tool_call.id)
        else:
            state.seen_tool_calls.add(call_key)
        admitted.accepted.append(tool_call)

    # Record the plan nudge (once per gated batch) and flip to soft-continue
    # once the cap is hit, so the NEXT batch's external calls run un-gated.
    if admitted.plan_rejected_call_ids:
        state.plan_nudges += 1
        if state.plan_nudges >= config.max_plan_nudges:
            state.plan_skipped = True
            state.telemetry.plan_skipped = True
    return admitted


def _absorb_tool_results(state: _LoopState, results: Sequence[_ToolExecutionResult]) -> None:
    """Fold one batch's provenance, verification tiers, and counters into loop state."""
    provenance_texts: list[str] = []
    for result in results:
        if result.method == "rendered":
            state.telemetry.rendered_fetches += 1
        # Accumulate provenance so a LATER turn's record_findings/conclude can
        # verify a finding's source_url against what the driver actually
        # retrieved. Internal tools contribute nothing (see
        # provenance._harvest_provenance).
        state.tool_seen_urls.update(result.provenance_urls)
        # Merge per-call verification tiers, keeping the best tier seen per URL
        # (fetched outranks snippet) — a URL first seen via search then fetched
        # upgrades to "fetched" (W4).
        for url, tier in result.provenance_tiers.items():
            existing = state.url_best_tier.get(url)
            if existing is None or _TIER_RANK[tier] > _TIER_RANK[existing]:
                state.url_best_tier[url] = tier
        if result.provenance_text:
            provenance_texts.append(result.provenance_text)
        for image_view in result.image_views:
            observation = image_view.metadata()
            observations = state.image_observations_by_id.setdefault(image_view.image_id, [])
            if observation not in observations:
                observations.append(observation)
            existing_view = state.image_views_by_id.get(image_view.image_id)
            if existing_view is None:
                state.image_views_by_id[image_view.image_id] = image_view
            else:
                parent_page_urls = tuple(dict.fromkeys((*existing_view.parent_page_urls, *image_view.parent_page_urls)))
                state.image_views_by_id[image_view.image_id] = replace(existing_view, parent_page_urls=parent_page_urls)
            state.image_sources_by_id.setdefault(image_view.image_id, set()).update(image_source_urls(image_view))
    if provenance_texts:
        state.tool_content_normalized = _normalize_quote_text(
            f"{state.tool_content_normalized} {' '.join(provenance_texts)}"
        )


def _append_tool_messages(
    tool_calls: list[_ToolCall],
    admitted: _AdmittedCalls,
    results: Sequence[_ToolExecutionResult],
    *,
    state: _LoopState,
    config: LoopConfig,
    budget_line: str,
) -> None:
    """Emit exactly one tool message per tool_call_id, in the assistant's original order.

    Anything else and the next LLM turn 400s. Rejected calls get a synthetic
    plan-gate / budget-exhausted error response. This is also the only stage that
    can see an outcome, so it owns the one duplicate-detection exemption the
    admission stage cannot make: a throttled fetch's key is evicted from
    ``state.seen_tool_calls`` here (see the inline comment below).
    """
    results_by_id = {result.tool_call_id: result for result in results}
    delivered_image_ids: list[str] = []
    for tool_call in tool_calls:
        if tool_call.id in admitted.plan_rejected_call_ids:
            content = _plan_rejected_content(tool_call.name, config)
        elif tool_call.id in admitted.rejected_call_ids:
            content = _budget_rejected_content(tool_call.name, config)
        else:
            result = results_by_id[tool_call.id]
            # Forget a throttled call so its retry isn't called a duplicate. The
            # throttle outcome is deliberately not cached and its message tells the
            # driver to fetch the same URL again later in the run
            # (tools._throttled_fetch_outcome), so _DUPLICATE_CALL_WARNING's "its
            # result will not have changed. Vary the query/URL or move on." is false
            # exactly here and steers the driver off the URL. Advisory bookkeeping
            # only: max_tool_calls still caps a throttle spin, a re-throttled retry
            # re-registers at admission and is evicted again here, and a retry that
            # succeeds leaves its key in place so a THIRD identical call is still
            # warned.
            if result.method == "throttled":
                state.seen_tool_calls.discard(_normalized_call_key(tool_call))
            content = _delivered_content_for_call(
                result, state, config, duplicate=tool_call.id in admitted.duplicate_call_ids
            )
        state.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "content": _with_budget_line(content, budget_line, config.max_result_chars),
            }
        )
        if tool_call.id not in admitted.rejected_call_ids and tool_call.id not in admitted.plan_rejected_call_ids:
            result = results_by_id[tool_call.id]
            for image_view in result.image_views:
                if (
                    image_view.image_id not in state.delivered_image_ids
                    and image_view.image_id not in delivered_image_ids
                ):
                    delivered_image_ids.append(image_view.image_id)
    if delivered_image_ids:
        state.messages.append(image_reference_message(delivered_image_ids))
        state.delivered_image_ids.update(delivered_image_ids)


def _delivered_content_for_call(
    result: _ToolExecutionResult, state: _LoopState, config: LoopConfig, *, duplicate: bool
) -> str:
    if (
        result.outcome is not None
        and result.outcome.status == "ok"
        and (result.outcome.evidence_passages or result.outcome.evidence_pagination is not None)
    ):
        result.content = _materialize_delivered_evidence(result, state, config)
    if duplicate and len(result.content) + len(_DUPLICATE_CALL_WARNING) <= config.max_result_chars:
        return result.content + _DUPLICATE_CALL_WARNING
    return result.content


def _materialize_delivered_evidence(result: _ToolExecutionResult, state: _LoopState, config: LoopConfig) -> str:
    outcome: ToolOutcome = result.outcome
    if outcome.evidence_pagination is not None:
        return _materialize_paginated_source_evidence(result, state, config)

    body_budget = tool_content_body_budget(result.tool_name, outcome, config.max_result_chars)
    blocks: list[str] = []
    delivered: list[DeliveredEvidence] = []
    used = 0
    omitted = 0
    for index, passage in enumerate(outcome.evidence_passages):
        if (
            _normalize_url(passage.source_url) is None
            or not passage.text.strip()
            or len(passage.text) > GAP_FILL_V2_EVIDENCE_PASSAGE_MAX_CHARS
        ):
            omitted += 1
            continue
        ref = f"ev_{state.next_evidence_number + len(delivered)}"
        block = (
            f"[evidence_ref: {ref}; source: {passage.source_url}; method: {passage.retrieval_method}; "
            f"origin: {passage.content_origin}; clipped: {str(passage.clipped).lower()}]\n{passage.text}"
        )
        if used + len(block) + 2 > max(0, body_budget - 120):
            omitted += len(outcome.evidence_passages) - index
            break
        blocks.append(block)
        used += len(block) + 2
        delivered.append(DeliveredEvidence(**passage.model_dump(), ref=ref, tool_call_id=result.tool_call_id))
    if not delivered:
        note = "[No citable passage was delivered: passages exceeded the evidence or tool-result size limit.]"
        return _format_tool_content(
            result.tool_name,
            outcome.model_copy(update={"content_markdown": f"{note}\n{outcome.content_markdown}"}),
            config.max_result_chars,
        )
    omitted_notice = f"[{omitted} source passage(s) omitted from citable delivery due to size.]\n" if omitted else ""
    if len(omitted_notice) > max(0, body_budget - used - 80):
        omitted_notice = ""
    remaining = max(0, body_budget - used - len(omitted_notice) - 80)
    ordinary, _ = _truncate_content(outcome.content_markdown, remaining)
    ordinary = omitted_notice + ordinary
    body = "\n\n".join([*blocks, ordinary] if ordinary else blocks)
    formatted = _format_tool_content(
        result.tool_name,
        outcome.model_copy(update={"content_markdown": body}),
        config.max_result_chars,
    )
    if any(block not in formatted for block in blocks):
        raise RuntimeError("citable evidence was not delivered inside the tool-result budget")
    state.next_evidence_number += len(delivered)
    state.delivered_evidence.update({item.ref: item for item in delivered})
    return formatted


def _materialize_paginated_source_evidence(result: _ToolExecutionResult, state: _LoopState, config: LoopConfig) -> str:
    outcome: ToolOutcome = result.outcome
    pagination = outcome.evidence_pagination
    if pagination is None:
        raise RuntimeError("source evidence pagination metadata is missing")
    source_window = _validated_source_window(outcome, pagination.source_start_char, pagination.source_total_chars)
    body_budget = tool_content_body_budget(result.tool_name, outcome, config.max_result_chars)
    low = 0
    high = len(source_window)
    while low < high:
        middle = (low + high + 1) // 2
        rendered, _ = _render_paginated_source_prefix(
            source_window,
            outcome,
            tool_call_id=result.tool_call_id,
            source_start_char=pagination.source_start_char,
            source_total_chars=pagination.source_total_chars,
            source_chars=middle,
            first_evidence_number=state.next_evidence_number,
        )
        if len(rendered) <= body_budget:
            low = middle
        else:
            high = middle - 1
    if low == 0 and source_window:
        raise RuntimeError("tool-result budget cannot fit any source text with its evidence metadata")

    rendered_body, delivered = _render_paginated_source_prefix(
        source_window,
        outcome,
        tool_call_id=result.tool_call_id,
        source_start_char=pagination.source_start_char,
        source_total_chars=pagination.source_total_chars,
        source_chars=low,
        first_evidence_number=state.next_evidence_number,
    )
    updated_outcome = outcome.model_copy(
        update={
            "content_markdown": rendered_body,
            "truncated": pagination.source_start_char + low < pagination.source_total_chars,
            "evidence_passages": [],
            "evidence_pagination": None,
        }
    )
    formatted = _format_tool_content(result.tool_name, updated_outcome, config.max_result_chars)
    if len(formatted) > config.max_result_chars:
        raise RuntimeError("paginated source evidence exceeded the tool-result budget")
    if any(f"evidence_ref: {item.ref};" not in formatted for item in delivered):
        raise RuntimeError("citable source evidence was not delivered inside the tool-result budget")
    state.next_evidence_number += len(delivered)
    state.delivered_evidence.update({item.ref: item for item in delivered})
    result.outcome = updated_outcome
    return formatted


def _validated_source_window(outcome: ToolOutcome, source_start_char: int, source_total_chars: int) -> str:
    body = outcome.content_markdown
    continuation = _SOURCE_CONTINUATION_RE.search(body)
    if continuation is None:
        if source_start_char + len(body) != source_total_chars:
            raise RuntimeError("complete source window has an inconsistent total length")
        return body
    if continuation.end() != len(body):
        raise RuntimeError("source continuation marker must end the delivered window")
    if int(continuation.group("total")) != source_total_chars:
        raise RuntimeError("source continuation marker has an inconsistent total length")
    source_window = body[: continuation.start()]
    if int(continuation.group("offset")) != source_start_char + len(source_window):
        raise RuntimeError("source continuation marker has an inconsistent offset")
    return source_window


def _render_paginated_source_prefix(
    source_window: str,
    outcome: ToolOutcome,
    *,
    tool_call_id: str,
    source_start_char: int,
    source_total_chars: int,
    source_chars: int,
    first_evidence_number: int,
) -> tuple[str, list[DeliveredEvidence]]:
    source_end = source_start_char + source_chars
    rendered_parts: list[str] = []
    delivered: list[DeliveredEvidence] = []
    local_cursor = 0
    for passage in outcome.evidence_passages:
        passage_start, passage_end = _validated_passage_offsets(passage)
        if passage_start < source_start_char:
            raise RuntimeError("paginated source evidence precedes its source window")
        if passage_start >= source_end or passage_end > source_end:
            break

        relative_start = passage_start - source_start_char
        relative_end = passage_end - source_start_char
        if relative_start < local_cursor:
            raise RuntimeError("paginated source evidence is out of order or overlaps")
        rendered_parts.append(source_window[local_cursor:relative_start])
        visible_text = source_window[relative_start:relative_end]
        if visible_text != passage.text:
            raise RuntimeError("paginated source evidence does not match its recorded source position")
        if _normalize_url(passage.source_url) is None or not visible_text.strip():
            raise RuntimeError("paginated source evidence is not citable")

        ref = f"ev_{first_evidence_number + len(delivered)}"
        rendered_parts.append(_render_evidence_block(ref, passage, visible_text))
        delivered.append(DeliveredEvidence(**passage.model_dump(), ref=ref, tool_call_id=tool_call_id))
        local_cursor = relative_end

    rendered_parts.append(source_window[local_cursor:source_chars])
    if source_end < source_total_chars:
        rendered_parts.append(_source_continuation_marker(source_end, source_total_chars))
    return "".join(rendered_parts), delivered


def _validated_passage_offsets(passage: Any) -> tuple[int, int]:
    passage_start = passage.source_start_char
    passage_end = passage.source_end_char
    if passage_start is None or passage_end is None:
        raise RuntimeError("paginated source evidence is missing source offsets")
    if passage_end - passage_start != len(passage.text) or len(passage.text) > GAP_FILL_V2_EVIDENCE_PASSAGE_MAX_CHARS:
        raise RuntimeError("paginated source evidence has invalid passage bounds")
    return passage_start, passage_end


def _render_evidence_block(ref: str, passage: Any, visible_text: str) -> str:
    return (
        f"[evidence_ref: {ref}; source: {passage.source_url}; method: {passage.retrieval_method}; "
        f"origin: {passage.content_origin}; clipped: {str(passage.clipped).lower()}]\n{visible_text}"
    )


def _source_continuation_marker(source_end: int, source_total_chars: int) -> str:
    return f"\n[truncated at {source_end} of {source_total_chars} chars — call again with start_char={source_end}]"
