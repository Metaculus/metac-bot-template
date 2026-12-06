"""Tests for scripts/reconcile_credit_spend.py.

The script exists because `CREDIT_SPEND: key=personal` is a lower bound: the
personal key reports no `limit_remaining`, so its per-run delta comes from the
lifetime `usage` field, and OpenRouter has typically not settled the run's spend by
the time the end snapshot fires. The settled figure is recoverable only afterwards,
by differencing a run's start usage against its SUCCESSOR's start usage.

These tests pin that arithmetic on synthetic records shaped exactly like
`backtests/telemetry_archive/credit_balance.jsonl`.
"""

from __future__ import annotations

import re

import pytest

from scripts import reconcile_credit_spend as rcs
from scripts.reconcile_credit_spend import RunSpend, aggregate_roles, reconcile, role_spend_by_run


def _snapshot(
    run_id: str, phase: str, usage: float | None, *, ts: str, key: str = "personal", workflow: str = "tournament"
) -> dict:
    """One credit_balance archive record."""
    return {
        "marker": "credit_balance",
        "run_id": run_id,
        "workflow": workflow,
        "run_date": f"{ts}Z",
        "line_ts": ts,
        "key": key,
        "phase": phase,
        "remaining": None,  # personal key is uncapped — the whole reason for the lag
        "usage": usage,
    }


def _run(run_id: str, start_usage: float, end_usage: float, *, hour: int, key: str = "personal") -> list[dict]:
    return [
        _snapshot(run_id, "start", start_usage, ts=f"2026-07-25T{hour:02d}:00:00", key=key),
        _snapshot(run_id, "end", end_usage, ts=f"2026-07-25T{hour:02d}:10:00", key=key),
    ]


class TestSettledSpendRecovery:
    def test_lagged_spend_is_recovered_from_the_next_run(self) -> None:
        """Run A reports 0.00 within-run (usage flat across it) but the next run's start shows
        usage 0.30 higher: that 0.30 is A's real spend, booked late."""
        records = _run("A", 100.00, 100.00, hour=1) + _run("B", 100.30, 100.30, hour=2)
        rows = reconcile(records, "personal")

        assert [row.run_id for row in rows] == ["A", "B"]
        run_a = rows[0]
        assert run_a.within_run_usd == pytest.approx(0.0)
        assert run_a.settled_usd == pytest.approx(0.30)
        assert run_a.lagged_usd == pytest.approx(0.30)

    def test_partially_settled_run_keeps_both_halves(self) -> None:
        """Some spend lands inside the run, the rest after. Both must be accounted."""
        records = _run("A", 100.00, 100.10, hour=1) + _run("B", 100.35, 100.35, hour=2)
        rows = reconcile(records, "personal")
        assert rows[0].within_run_usd == pytest.approx(0.10)
        assert rows[0].settled_usd == pytest.approx(0.35)
        assert rows[0].lagged_usd == pytest.approx(0.25)

    def test_final_run_is_reported_unsettled_not_guessed(self) -> None:
        """No successor means no observation after the settlement window. Reporting a number
        here would be fabricating one, so settled stays None."""
        records = _run("A", 100.00, 100.00, hour=1) + _run("B", 100.30, 100.30, hour=2)
        rows = reconcile(records, "personal")
        final = rows[-1]
        assert final.is_final is True
        assert final.settled_usd is None
        assert final.lagged_usd is None

    def test_settled_totals_close_the_gap_the_marker_left(self) -> None:
        """The archive-level invariant: within-run + lagged == total growth.

        This is the property that proved the diagnosis (settlement lag, not BYOK):
        on the real archive $3.31 + $2.35 == $5.66 exactly. Pinned here in miniature
        so a change to the differencing can't silently break the identity.
        """
        records = (
            _run("A", 100.00, 100.05, hour=1) + _run("B", 100.20, 100.25, hour=2) + _run("C", 100.60, 100.60, hour=3)
        )
        rows = reconcile(records, "personal")
        settled = [row for row in rows if row.settled_usd is not None]
        assert sum(row.settled_usd or 0.0 for row in settled) == pytest.approx(0.60)
        # Every settled row's own halves add up.
        for row in settled:
            assert row.settled_usd == pytest.approx((row.within_run_usd or 0.0) + (row.lagged_usd or 0.0))

    def test_runs_are_ordered_by_snapshot_time_not_dict_order(self) -> None:
        """Successor identification depends on ordering, and archive files are not guaranteed
        chronological (concurrent workflow dispatches interleave)."""
        late = _run("LATE", 100.30, 100.30, hour=5)
        early = _run("EARLY", 100.00, 100.00, hour=1)
        rows = reconcile(late + early, "personal")
        assert [row.run_id for row in rows] == ["EARLY", "LATE"]
        assert rows[0].settled_usd == pytest.approx(0.30)

    def test_unpaired_and_other_key_records_are_ignored(self) -> None:
        records = [
            *_run("A", 100.00, 100.00, hour=1),
            _snapshot("ORPHAN", "start", 999.0, ts="2026-07-25T02:00:00"),  # no end
            _snapshot("D", "start", 5.0, ts="2026-07-25T03:00:00", key="donated"),
            _snapshot("D", "end", 6.0, ts="2026-07-25T03:10:00", key="donated"),
            *_run("B", 100.30, 100.30, hour=4),
        ]
        rows = reconcile(records, "personal")
        assert [row.run_id for row in rows] == ["A", "B"]

    def test_missing_end_usage_yields_none_within_run_but_keeps_the_run_in_the_chain(self) -> None:
        """An end-snapshot fetch failure records usage=None. Treating it as 0 would invent spend,
        so within-run is None. The start usage is still a real observation of the key's balance,
        so the run stays paired: its own spend settles against its successor, and its start
        settles its predecessor."""
        records = (
            _run("A", 100.00, 100.00, hour=1) + _run("B", 100.30, 100.30, hour=2) + _run("C", 100.50, 100.50, hour=3)
        )
        records[3]["usage"] = None  # B's end snapshot
        rows = reconcile(records, "personal")
        assert [row.run_id for row in rows] == ["A", "B", "C"]
        assert rows[0].settled_usd == pytest.approx(0.30)
        assert rows[1].within_run_usd is None
        assert rows[1].settled_usd == pytest.approx(0.20)
        assert rows[1].lagged_usd is None

    def test_a_usage_less_start_snapshot_leaves_the_run_unpaired_and_its_predecessor_settled(self) -> None:
        """A Mantic run never probes the donated key and logs ``CREDIT_BALANCE: key=donated
        phase=start skipped (donated routing disabled)``, which the archive parses into a start
        record with usage=None. That is not an observation of the key's booked balance, so the
        run must neither break its predecessor's settlement chain nor add an all-None row of its
        own: it spent nothing on the key, so the NEXT run's start is the predecessor's settlement
        observation. Before the fix the predecessor read None and a spurious MANTIC row appeared.
        """
        records = [
            *_run("A", 100.00, 100.00, hour=1, key="donated"),
            _snapshot("MANTIC", "start", None, ts="2026-07-25T02:00:00", key="donated", workflow="mantic"),
            _snapshot("MANTIC", "end", None, ts="2026-07-25T02:10:00", key="donated", workflow="mantic"),
            *_run("B", 100.30, 100.40, hour=3, key="donated"),
            *_run("C", 100.60, 100.60, hour=4, key="donated"),
        ]
        rows = reconcile(records, "donated")
        assert [row.run_id for row in rows] == ["A", "B", "C"]
        assert rows[0].settled_usd == pytest.approx(0.30)
        assert rows[1].settled_usd == pytest.approx(0.30)


def _role_row(
    run_id: str,
    role: str,
    key: str,
    *,
    usd: float | None,
    calls: int,
    costed_calls: int | None = None,
    charged_usd: float | None = None,
) -> dict:
    """One credit_role_spend archive record (the harvested CREDIT_ROLE_SPEND line). Without
    ``charged_usd`` it is the pre-2026-09-09 shape, whose only dollar total is ``usd``."""
    row = {
        "marker": "credit_role_spend",
        "run_id": run_id,
        "role": role,
        "key": key,
        "usd": usd,
        "calls": calls,
        "costed_calls": calls if costed_calls is None else costed_calls,
        "byok_usd": None if usd is None else 0.0,
    }
    if charged_usd is not None:
        row["charged_usd"] = charged_usd
    return row


def _printed_percentages(output: str) -> list[int]:
    return [int(value) for value in re.findall(r"(?<!\d)(\d+)%", output)]


def _printed_dollar_amounts(output: str) -> list[float]:
    return [float(value) for value in re.findall(r"\$([\d.]+)", output)]


def _printed_four_decimal_amounts(output: str) -> list[float]:
    return [float(value) for value in re.findall(r"(?<![\w.])(\d+\.\d{4})(?!\w)", output)]


class TestRoleLedgerReconciliation:
    """The per-role ledger measures the same money as the settled delta from the other end
    (OpenRouter's per-call accounting vs. the key's booked balance), so the script has to sum
    it per run ON THE SAME KEY and keep "no cost data" distinct from zero."""

    def test_per_run_total_is_summed_for_the_requested_key_only(self) -> None:
        records = [
            _role_row("A", "forecaster:google", "personal", usd=0.25, calls=1),
            _role_row("A", "parser", "personal", usd=0.0012, calls=3),
            _role_row("A", "forecaster:openai", "donated", usd=0.40, calls=1),  # other key
            _role_row("B", "forecaster:google", "personal", usd=0.30, calls=1),
        ]
        by_run = role_spend_by_run(records, "personal")
        assert by_run["A"].charged_usd == pytest.approx(0.2512)
        assert (by_run["A"].rows, by_run["A"].costed_rows) == (2, 2)
        assert by_run["B"].charged_usd == pytest.approx(0.30)

    def test_charged_usd_is_preferred_and_usd_is_the_fallback_for_older_rows(self) -> None:
        """Rows since 2026-09-09 carry ``charged_usd``, the money actually charged; ``usd`` double
        counts a non-BYOK row that echoed the upstream cost (the personal-key Google slot read
        1.1433 against 0.5716 charged on run 33907102246). Older rows have only ``usd``, and a
        re-harvested older row carries ``charged_usd=None``, which must not shadow ``usd``."""
        records = [
            _role_row("NEW", "forecaster:google", "personal", usd=1.1433, calls=4, charged_usd=0.5716),
            _role_row("OLD", "forecaster:google", "personal", usd=1.1433, calls=4),
            {**_role_row("REHARVESTED", "forecaster:google", "personal", usd=0.2787, calls=1), "charged_usd": None},
        ]
        by_run = role_spend_by_run(records, "personal")
        assert by_run["NEW"].charged_usd == pytest.approx(0.5716)
        assert by_run["OLD"].charged_usd == pytest.approx(1.1433)
        assert by_run["REHARVESTED"].charged_usd == pytest.approx(0.2787)
        (total,) = aggregate_roles(records)
        assert total.charged_usd == pytest.approx(0.5716 + 1.1433 + 0.2787)

    def test_run_with_only_uncosted_rows_reports_none_not_zero(self) -> None:
        records = [_role_row("A", "perplexity_research", "personal", usd=None, calls=2, costed_calls=0)]
        run_a = role_spend_by_run(records, "personal")["A"]
        assert run_a.charged_usd is None
        assert (run_a.rows, run_a.costed_rows) == (1, 0)

    def test_aggregate_orders_by_usd_with_uncosted_last_and_respects_the_run_filter(self) -> None:
        records = [
            _role_row("A", "parser", "donated", usd=0.01, calls=3),
            _role_row("A", "forecaster:openai", "donated", usd=0.40, calls=1),
            _role_row("B", "forecaster:openai", "donated", usd=0.35, calls=1),
            _role_row("B", "untagged", "unknown", usd=None, calls=1, costed_calls=0),
            _role_row("EXCLUDED", "forecaster:openai", "donated", usd=9.0, calls=1),
        ]
        totals = aggregate_roles(records, {"A", "B"})
        assert [(t.role, t.key) for t in totals] == [
            ("forecaster:openai", "donated"),
            ("parser", "donated"),
            ("untagged", "unknown"),
        ]
        assert totals[0].charged_usd == pytest.approx(0.75)
        assert (totals[0].calls, totals[0].costed_calls) == (2, 2)
        assert totals[2].charged_usd is None

    def test_aggregate_without_a_filter_covers_every_run(self) -> None:
        records = [
            _role_row("A", "parser", "donated", usd=0.01, calls=1),
            _role_row("B", "parser", "donated", usd=0.02, calls=1),
        ]
        (total,) = aggregate_roles(records)
        assert total.charged_usd == pytest.approx(0.03)
        assert total.calls == 2


class TestPrintedTotalsAndCoverage:
    """The `--roles` display arithmetic, where two adjacent "totals" and a coverage ratio can
    be read as the same quantity when they are not.

    The fixture is built so the pre-fix code printed ratios ABOVE 100%: the trailing run has
    no successor, so its settled spend is unknown and the settled total cannot include it,
    while the marker sum and the role-ledger sum both did. That is a display bug, but the
    display is the whole product here, and a coverage figure over 100% reads as "the ledger
    found money the balance did not" rather than "these two numbers cover different runs".
    """

    def _rows(self) -> list[RunSpend]:
        """Three runs: A and B settle against their successors at 0.30 each, C is final.

        C's own within-run marker is large (1.00), which is what used to inflate every ratio
        whose denominator had to leave C out.
        """
        records = (
            _run("A", 100.00, 100.10, hour=1) + _run("B", 100.30, 100.40, hour=2) + _run("C", 100.60, 101.60, hour=3)
        )
        return reconcile(records, "personal")

    def _role_records(self) -> list[dict]:
        """Personal-key rows on all three runs, plus one donated row so the table's grand
        total is a different number from the personal key's."""
        return [
            _role_row("A", "forecaster:openai", "personal", usd=0.30, calls=2),
            _role_row("B", "forecaster:openai", "personal", usd=0.30, calls=2),
            _role_row("C", "forecaster:openai", "personal", usd=0.90, calls=2),
            _role_row("B", "parser", "donated", usd=0.05, calls=4),
        ]

    def test_settled_totals_name_their_run_set_and_the_ratio_uses_it(self, capsys) -> None:
        """Capture is 0.20 of marker spend over the 2 settled runs, not 1.20 over all three."""
        rows = self._rows()

        cohort = rcs._print_key_totals(rows)
        out = capsys.readouterr().out

        assert cohort.run_ids == {"A", "B"}, "the final run has no successor, so it is not settled"
        assert cohort.usd == pytest.approx(0.60)
        assert _printed_dollar_amounts(out) == pytest.approx(
            [sum(row.within_run_usd or 0.0 for row in rows), cohort.usd]
        )
        settled_marker_total = sum(row.within_run_usd or 0.0 for row in rows if row.run_id in cohort.run_ids)
        assert _printed_percentages(out) == [round(settled_marker_total / cohort.usd * 100)]

    def test_role_coverage_shares_the_settled_run_set_with_its_denominator(self, capsys) -> None:
        """The ledger total over every selected run stays visible — it is the honest per-key
        figure — but the ratio beside it is 0.60/0.60, not 1.50/0.60."""
        rows = self._rows()
        role_records = self._role_records()
        role_totals = role_spend_by_run(role_records, "personal")

        cohort = rcs._print_key_totals(rows)
        capsys.readouterr()
        rcs._print_role_summary(role_records, role_totals, rows=rows, key="personal", settled=cohort)
        out = capsys.readouterr().out

        selected_run_ids = {row.run_id for row in rows}
        ledger_total = sum(run.charged_usd or 0.0 for run_id, run in role_totals.items() if run_id in selected_run_ids)
        settled_ledger_total = sum(
            run.charged_usd or 0.0 for run_id, run in role_totals.items() if run_id in cohort.run_ids
        )
        assert _printed_dollar_amounts(out) == pytest.approx([ledger_total])
        assert round(settled_ledger_total / cohort.usd * 100) in _printed_percentages(out)

    def test_no_printed_coverage_percentage_exceeds_100(self, capsys) -> None:
        """The regression guard in one line: every ratio's numerator and denominator are summed
        over the same runs, so nothing in this fixture can read over 100%."""
        rows = self._rows()
        role_records = self._role_records()

        cohort = rcs._print_key_totals(rows)
        rcs._print_role_summary(
            role_records,
            role_spend_by_run(role_records, "personal"),
            rows=rows,
            key="personal",
            settled=cohort,
        )
        out = capsys.readouterr().out

        percentages = _printed_percentages(out)
        assert percentages, "the coverage lines must have printed"
        assert max(percentages) <= 100, out

    def test_the_role_table_total_includes_rows_from_both_keys(self, capsys) -> None:
        """It sits one line under a key-filtered total and its `share` column is a fraction of
        it, so two lines reading plain "total" would be two different numbers: the donated
        parser row belongs in the grand total and not in the personal key's."""
        role_records = self._role_records()

        rcs._print_role_table(role_records, {"A", "B", "C"})
        out = capsys.readouterr().out

        amounts = _printed_four_decimal_amounts(out)
        expected_total = sum(record["usd"] or 0.0 for record in role_records)
        assert amounts[-1] == pytest.approx(expected_total)
