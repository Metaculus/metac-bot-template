from __future__ import annotations

import pytest

from metaculus_bot.backtest import spend
from metaculus_bot.backtest.model_call import ModelReply, charged_usd
from metaculus_bot.credit_telemetry import NO_TOKENS, TokenCounts, _CallUsage


def test_budget_stop_reason_on_unpriced_reply() -> None:
    budget = spend.InvocationBudget(budget_usd=1)
    budget.add_reply(ModelReply("answer", NO_TOKENS, None))
    assert budget.stop_reason is not None


def test_budget_ignores_unbilled_empty_reply() -> None:
    budget = spend.InvocationBudget(budget_usd=1)
    budget.add_reply(ModelReply("", TokenCounts(prompt=0, completion=0, cached=0, reasoning=0), None))
    assert budget.stop_reason is None


def test_budget_counts_parser_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spend, "parser_ledger_usd", lambda: 0.25)
    budget = spend.InvocationBudget(budget_usd=1)
    assert budget.committed_usd() == pytest.approx(0.25)
    assert not budget.can_afford(0.8)


def test_budget_counts_only_parser_charges_since_invocation_start(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = {"usd": 0.25}
    monkeypatch.setattr(spend, "parser_ledger_usd", lambda: ledger["usd"])
    budget = spend.InvocationBudget(budget_usd=1, parser_start_usd=ledger["usd"])
    ledger["usd"] = 0.40
    assert budget.committed_usd() == pytest.approx(0.15)


@pytest.mark.parametrize("amount", [float("nan"), float("inf"), -1.0])
def test_budget_rejects_invalid_limit(amount: float) -> None:
    with pytest.raises(ValueError, match="budget"):
        spend.InvocationBudget(amount)


@pytest.mark.parametrize("amount", [float("nan"), float("inf"), -1.0])
def test_budget_rejects_invalid_reply_charge(amount: float) -> None:
    budget = spend.InvocationBudget(1)
    with pytest.raises(ValueError, match="charge"):
        budget.add_reply(ModelReply("answer", NO_TOKENS, amount))


def test_shared_key_without_upstream_charge_fails_shut() -> None:
    usage = _CallUsage(cost_usd=0.0, byok_upstream_usd=None, is_byok=True, tokens=NO_TOKENS)
    with pytest.raises(ValueError, match="upstream"):
        charged_usd(usage)
