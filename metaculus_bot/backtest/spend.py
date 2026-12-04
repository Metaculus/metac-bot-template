from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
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
class SpendMeter:
    """Measure spend against the cap, including prior runs and salvage-parser charges.

    The cap is checked before each call, so calls already in flight can exceed it by up to the
    number of concurrent calls times their per-call cost.
    """

    cap_usd: float
    prior_usd: float = 0.0
    forecaster_usd: float = 0.0
    unpriced_calls: int = 0
    refusal: str | None = None

    def add_reply(self, reply: ModelReply) -> None:
        """An empty completion that used no tokens was never billed; every other reply must carry its charge."""
        unbilled_empty = not reply.text.strip() and reply.tokens.prompt == 0 and reply.tokens.completion == 0
        if not (unbilled_empty and reply.charged_usd is None):
            self.add(reply.charged_usd)

    def add(self, reply_charged_usd: float | None) -> None:
        if reply_charged_usd is None:
            self.unpriced_calls += 1
        else:
            self.forecaster_usd += reply_charged_usd

    def refuse(self, error: str) -> None:
        self.refusal = error

    @property
    def measured_usd(self) -> float:
        return self.prior_usd + self.forecaster_usd + parser_ledger_usd()

    @property
    def stop_reason(self) -> str | None:
        if self.refusal is not None:
            return f"the provider refused the key or the model: {self.refusal}"
        if self.unpriced_calls:
            return f"{self.unpriced_calls} reply(ies) carried no charge, so spend cannot be measured against the cap"
        if self.measured_usd >= self.cap_usd:
            return f"measured spend ${self.measured_usd:.4f} reached the cap ${self.cap_usd:.2f}"
        return None


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def _custom_id(identity: tuple[int, str, int, str], digest: str) -> str:
    key = json.dumps([*identity, digest], separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()


class BatchBudget:
    def __init__(self, meter: SpendMeter) -> None:
        self.meter = meter
        self.lock = asyncio.Lock()
        self.pending: dict[str, float] = {}
        self.settled = 0.0
        self.initial_forecaster_usd = meter.forecaster_usd
        self.loaded = False
        self.recorded: dict[str, float] = {}

    def initialize(self, path: Path) -> None:
        if self.loaded:
            return
        self.loaded = True
        rows = _read_records(path.parent / "calls.jsonl")
        latest = {(r["question_id"], r["model"], r["draw"], r["stage"]): r for r in rows}
        for row in latest.values():
            if row.get("cost_usd") is None:
                continue
            custom_id = _custom_id((row["question_id"], row["model"], row["draw"], row["stage"]), row["prompt_sha256"])
            self.recorded[custom_id] = row["cost_usd"]
        for record in _read_records(path):
            if record.get("event") == "rejected":
                self.pending.pop(record["intent_id"], None)
            elif record.get("event") == "failed":
                self.pending.pop(record["batch_id"], None)
            elif record.get("event") == "intent":
                self.pending[record["intent_id"]] = record["estimate"]
            elif "estimate" in record:
                self.pending.pop(record.get("intent_id", ""), None)
                already = sum(self.recorded.get(custom_id, 0.0) for custom_id in record["custom_ids"])
                self.pending[record["batch_id"]] = max(0.0, record["estimate"] - already)
            elif record.get("event") == "completed":
                already = sum(self.recorded.get(custom_id, 0.0) for custom_id in record["custom_ids"])
                self.pending[record["batch_id"]] = max(0.0, record["cost"] - already)

    def committed(self) -> float:
        parser_and_prior = self.meter.measured_usd - self.meter.forecaster_usd + self.initial_forecaster_usd
        return parser_and_prior + self.settled + sum(self.pending.values())
