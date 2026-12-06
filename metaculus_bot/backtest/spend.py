from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forecasting_tools import GeneralLlm

from metaculus_bot.credit_telemetry import role_spend_rows
from metaculus_bot.fallback_openrouter import build_llm_with_openrouter_fallback

if TYPE_CHECKING:
    from metaculus_bot.backtest.model_call import ModelReply

PARSER_ROLE = "parser"


def build_parser_llm(parser_model: str) -> GeneralLlm:
    """Build the ladder's salvage parser on the personal key at low effort."""
    return build_llm_with_openrouter_fallback(
        f"openrouter/{parser_model}",
        role=PARSER_ROLE,
        temperature=None,
        max_tokens=32_000,
        stream=False,
        timeout=300,
        allowed_tries=1,
        reasoning={"effort": "low"},
    )


def parser_ledger_usd() -> float:
    """The charges recorded for salvage-parser calls."""
    return sum(row.charged_usd or 0.0 for row in role_spend_rows() if row.role == PARSER_ROLE)


@dataclass
class InvocationBudget:
    budget_usd: float
    spent_usd: float = 0.0
    parser_start_usd: float = 0.0
    pending_usd: dict[str, float] = field(default_factory=dict)
    unpriced_calls: int = 0
    refusal: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.budget_usd) or self.budget_usd < 0:
            raise ValueError("budget must be finite and nonnegative")

    def add_reply(self, reply: ModelReply) -> None:
        if reply.charged_usd is None:
            if reply.text.strip() or reply.tokens.prompt or reply.tokens.completion:
                self.unpriced_calls += 1
        else:
            if not math.isfinite(reply.charged_usd) or reply.charged_usd < 0:
                raise ValueError("reply charge must be finite and nonnegative")
            self.spent_usd += reply.charged_usd

    def refuse(self, error: str) -> None:
        self.refusal = error

    def committed_usd(self) -> float:
        return self.spent_usd + sum(self.pending_usd.values()) + parser_ledger_usd() - self.parser_start_usd

    def can_afford(self, estimate_usd: float) -> bool:
        if not math.isfinite(estimate_usd) or estimate_usd < 0:
            raise ValueError("estimate must be finite and nonnegative")
        return self.stop_reason is None and self.committed_usd() + estimate_usd <= self.budget_usd

    @property
    def stop_reason(self) -> str | None:
        if self.refusal is not None:
            return f"the provider refused the key or the model: {self.refusal}"
        if self.unpriced_calls:
            return f"{self.unpriced_calls} reply(ies) carried no charge, so spend cannot be measured"
        if self.committed_usd() >= self.budget_usd:
            return f"committed spend ${self.committed_usd():.4f} reached the budget ${self.budget_usd:.2f}"
        return None


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]
