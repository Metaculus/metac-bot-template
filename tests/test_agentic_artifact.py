from __future__ import annotations

import re
from typing import Literal
from unittest.mock import patch

import pytest

from metaculus_bot.research.agentic import artifact
from metaculus_bot.research.agentic.artifact import (
    PENDING_LEADS_END_MARKER,
    PENDING_LEADS_START_MARKER,
    detachment_lint,
    render_findings,
)
from metaculus_bot.research.agentic.types import Finding


def finding(
    claim: str,
    *,
    topic: str = "labor",
    discrepancy: bool = False,
    tier: Literal["fetched", "snippet"] | None = None,
    derivation: str | None = None,
) -> Finding:
    return Finding(
        claim=claim,
        source_url=f"https://example.com/{claim}",
        quote=f"source evidence for {claim}",
        topic=topic,
        retrieved_how="source_method",
        date="2026-07-01",
        discrepancy=discrepancy,
        verification_tier=tier,
        derivation=derivation,
    )


def test_render_findings_empty_returns_empty_string() -> None:
    assert render_findings([], []) == ""


def test_render_findings_sorts_topics_and_preserves_order_within_topic() -> None:
    records = [finding("z", topic="zeta"), finding("a1", topic="alpha"), finding("a2", topic="alpha")]
    with patch.object(artifact, "_finding_body_lines", wraps=artifact._finding_body_lines) as render_body:
        render_findings(records, [])
    assert [call.args[0] for call in render_body.call_args_list] == [records[1], records[2], records[0]]
    assert all(call.kwargs["include_tier"] for call in render_body.call_args_list)


def test_pending_leads_are_delimited_for_the_parser() -> None:
    lead = "Check appendix 42"
    lines = render_findings([], [lead]).splitlines()
    start = lines.index(PENDING_LEADS_START_MARKER)
    end = lines.index(PENDING_LEADS_END_MARKER)
    assert f"- {lead}" in lines[start:end]


def test_corrections_precede_topic_findings_and_group_by_evidence_tier() -> None:
    records = [
        finding("limited", discrepancy=True, tier="snippet"),
        finding("untiered", discrepancy=True),
        finding("fetched", discrepancy=True, tier="fetched"),
        finding("ordinary"),
    ]
    with (
        patch.object(artifact, "_append_correction_block", wraps=artifact._append_correction_block) as append,
        patch.object(artifact, "_finding_body_lines", wraps=artifact._finding_body_lines) as render_body,
    ):
        lines = render_findings(records, []).splitlines()
    headers = [call.args[1] for call in append.call_args_list]
    assert len(set(headers)) == 2
    assert all(header in lines for header in headers)
    assert [call.args[3] for call in append.call_args_list] == [[records[2]], [records[0], records[1]]]
    assert [call.args[0] for call in render_body.call_args_list] == [records[2], records[0], records[1], records[3]]
    assert [call.kwargs["include_tier"] for call in render_body.call_args_list] == [False, False, False, True]


@pytest.mark.parametrize(("discrepancy", "tier"), [(False, None), (True, "fetched"), (True, "snippet")])
def test_derived_finding_reaches_renderer(discrepancy: bool, tier: Literal["fetched", "snippet"] | None) -> None:
    record = finding("record", discrepancy=discrepancy, tier=tier, derivation="11 + 12 = 23")
    with patch.object(artifact, "_finding_body_lines", wraps=artifact._finding_body_lines) as render_body:
        render_findings([record], [])
    assert render_body.call_args.args[0] == record


@pytest.mark.parametrize(
    ("discrepancy", "tier"),
    [(False, None), (False, "fetched"), (False, "snippet"), (True, "fetched"), (True, "snippet")],
)
def test_rendered_finding_preserves_fields(discrepancy: bool, tier: Literal["fetched", "snippet"] | None) -> None:
    record = finding("record", discrepancy=discrepancy, tier=tier, derivation="11 + 12 = 23")
    lines = render_findings([record], []).splitlines()
    fields = [line.partition(": ")[2] for line in lines if ": " in line]
    quotations = [line.removeprefix("> ") for line in lines if line.startswith("> ")]
    assert {record.claim, record.source_url, record.date, record.derivation} <= set(fields)
    assert quotations == [record.quote]
    method_fields = [value for value in fields if value.split(" ", 1)[0] == record.retrieved_how]
    assert len(method_fields) == 1
    if not discrepancy and tier is not None:
        assert tier in re.findall(r"[a-z_]+", method_fields[0])
    if tier is None:
        assert method_fields == [record.retrieved_how]


@pytest.mark.parametrize(("discrepancy", "tier"), [(False, None), (True, "fetched"), (True, "snippet")])
def test_derived_finding_emits_a_distinct_label(discrepancy: bool, tier: Literal["fetched", "snippet"] | None) -> None:
    plain = finding("record", discrepancy=discrepancy, tier=tier)
    derived = plain.model_copy(update={"derivation": "11 + 12 = 23"})
    plain_lines = set(render_findings([plain], []).splitlines())
    derived_lines = set(render_findings([derived], []).splitlines())
    additional_lines = derived_lines - plain_lines
    field_values = {line.partition(": ")[2] for line in additional_lines if ": " in line}
    assert derived.derivation in field_values
    assert len(additional_lines) > 1


def test_detachment_lint_flags_claim_topic_and_discrepancy() -> None:
    record = finding("This likely resolves", topic="Bullish updates", discrepancy=True)
    assert len(detachment_lint(record)) == 2


def test_detachment_lint_exempts_quote_and_derivation() -> None:
    record = finding("Neutral claim", derivation="probably 1 + 1 = 2")
    record.quote = "The odds are improving."
    assert detachment_lint(record) == []
    assert record.derivation is not None
    record.claim = record.derivation
    assert len(detachment_lint(record)) == 1
