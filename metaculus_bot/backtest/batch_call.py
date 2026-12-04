"""OpenRouter batch transport and resumable per-model request coordination."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import openai

from metaculus_bot.backtest.model_call import (
    CallKey,
    CallReply,
    ModelReply,
    PlannedCall,
    charged_usd,
    custom_id,
    message_sha256,
)
from metaculus_bot.backtest.models import BacktestModel
from metaculus_bot.backtest.prompting import count_tokens
from metaculus_bot.backtest.spend import InvocationBudget, _read_records
from metaculus_bot.credit_telemetry import NO_TOKENS, TokenCounts, _CallUsage

MAX_REQUESTS_PER_BATCH = 1000
MAX_BATCH_BYTES = 190_000_000
POLL_INTERVAL_SECONDS = 60.0
RATE_LIMIT_BACKOFF_SECONDS = 1.0
MAX_RATE_LIMIT_RETRIES = 5
# OpenRouter can answer 404 for a batch it accepted moments earlier.
NOT_FOUND_BACKOFF_SECONDS = 5.0
MAX_NOT_FOUND_RETRIES = 6
# Polling can last the whole 24 h completion window, so lookups ride out network blips and 5xx answers.
LOOKUP_RETRY_BACKOFF_SECONDS = 5.0
MAX_LOOKUP_RETRIES = 8
HTTP_TIMEOUT = httpx.Timeout(300.0, connect=30.0)
BATCH_ENDPOINT = "https://openrouter.ai/api/v1/batches"
TERMINAL_STATUSES = frozenset({"completed", "failed", "expired", "cancelled"})
logger = logging.getLogger(__name__)


class BatchError(openai.OpenAIError):
    """A batch or individual request could not be completed."""

    def __init__(self, message: str, *, batch_id: str | None = None) -> None:
        super().__init__(message)
        self.batch_id = batch_id


class BatchNotReady(BatchError):
    """Results have not been written yet."""


class BatchRejected(BatchError):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class BatchClient:
    def __init__(self, api_key: str, client: httpx.AsyncClient | None = None) -> None:
        self.api_key = api_key
        self.client = client or httpx.AsyncClient(timeout=HTTP_TIMEOUT)

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            response = await self.client.request(
                method, url, headers={"Authorization": f"Bearer {self.api_key}"}, **kwargs
            )
            if response.status_code != 429:
                return response
            if attempt == MAX_RATE_LIMIT_RETRIES:
                raise BatchRejected("OpenRouter batch rate limit retries exhausted", 429)
            await asyncio.sleep(RATE_LIMIT_BACKOFF_SECONDS * 2**attempt)
        raise AssertionError("unreachable")

    async def submit(self, model: BacktestModel, requests: list[dict[str, Any]]) -> dict[str, Any]:
        body = {
            "endpoint": "/v1/chat/completions",
            "model": model.slug,
            "provider": {"only": [model.provider_only], "allow_fallbacks": False},
            "completion_window": "24h",
            "requests": requests,
        }
        response = await self._request("POST", BATCH_ENDPOINT, json=body)
        if response.status_code != 202:
            if 400 <= response.status_code < 500:
                raise BatchRejected(
                    f"batch submission returned {response.status_code}: {response.text}", response.status_code
                )
            raise BatchError(f"batch submission returned {response.status_code}: {response.text}")
        return response.json()

    async def _lookup(self, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(MAX_LOOKUP_RETRIES + 1):
            try:
                response = await self._request("GET", url, **kwargs)
            except httpx.TransportError:
                if attempt == MAX_LOOKUP_RETRIES:
                    raise
                logger.warning("Batch lookup network error; retrying", exc_info=True)
            else:
                if response.status_code < 500 or attempt == MAX_LOOKUP_RETRIES:
                    return response
                logger.warning("Batch lookup returned %s; retrying", response.status_code)
            await asyncio.sleep(LOOKUP_RETRY_BACKOFF_SECONDS * 2**attempt)
        raise AssertionError("unreachable")

    async def get(self, batch_id: str) -> dict[str, Any]:
        response = await self._lookup(f"{BATCH_ENDPOINT}/{batch_id}")
        for attempt in range(MAX_NOT_FOUND_RETRIES):
            if response.status_code != 404:
                break
            await asyncio.sleep(NOT_FOUND_BACKOFF_SECONDS * (attempt + 1))
            response = await self._lookup(f"{BATCH_ENDPOINT}/{batch_id}")
        if response.status_code != 200:
            raise BatchError(f"batch lookup returned {response.status_code}: {response.text}")
        return response.json()

    async def results(self, batch_id: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {"limit": 500}
            if cursor is not None:
                params["cursor"] = cursor
            response = await self._lookup(f"{BATCH_ENDPOINT}/{batch_id}/results", params=params)
            if response.status_code == 409:
                raise BatchNotReady("batch results are not ready")
            if response.status_code != 200:
                raise BatchError(f"batch results returned {response.status_code}: {response.text}")
            page = response.json()
            rows.extend(page["data"])
            if not page["has_more"]:
                return rows
            cursor = page["next_cursor"]
            if not cursor:
                raise BatchError("batch results page has no next cursor")


def _append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(json.dumps(record) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _recorded_batch_ids(path: Path) -> dict[str, str]:
    latest: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    for row in _read_records(path.parent / "calls.jsonl"):
        key = (row["question_id"], row["arm"], row["model"], row["draw"])
        latest[key] = row
    recorded: dict[str, str] = {}
    for (question_id, arm, model, draw), row in latest.items():
        batch_id = (row.get("usage") or {}).get("batch_id")
        if batch_id is not None:
            item_id = custom_id(CallKey(question_id, arm, model, draw), row["prompt_sha256"])
            recorded[item_id] = batch_id
    return recorded


def _validate_journal_record(record: dict[str, Any]) -> None:
    is_submission = record.get("event") == "intent" or ("estimate" in record and "batch_id" in record)
    if not is_submission:
        return
    if (
        not record.get("calls")
        or {item.get("custom_id") for item in record["calls"]} != set(record["custom_ids"])
        or any(not item.get("key") or not item.get("prompt_sha256") for item in record["calls"])
    ):
        raise BatchError("batch journal lacks call identities; manual reconciliation is required")


def recoverable_ids(path: Path) -> frozenset[str]:
    unresolved: dict[str, list[str]] = {}
    batches: dict[str, list[str]] = {}
    for record in _read_records(path):
        _validate_journal_record(record)
        if record.get("event") == "intent":
            unresolved[record["intent_id"]] = record["custom_ids"]
        elif record.get("event") == "rejected":
            unresolved.pop(record["intent_id"], None)
        elif record.get("event") == "failed":
            batches.pop(record["batch_id"], None)
        elif "batch_id" in record and "estimate" in record:
            unresolved.pop(record.get("intent_id", ""), None)
            batches[record["batch_id"]] = record["custom_ids"]
    if unresolved:
        raise BatchError("an earlier batch submission has an unknown outcome; manual reconciliation is required")
    recorded = _recorded_batch_ids(path)
    return frozenset(
        item_id for batch_id, ids in batches.items() for item_id in ids if recorded.get(item_id) != batch_id
    )


def _timestamp(value: Any) -> str:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, UTC).isoformat()
    return str(value)


class BatchCoordinator:
    def __init__(
        self,
        model: BacktestModel,
        *,
        api_key: str,
        budget: InvocationBudget,
        run_dir: Path,
        output_tokens: int,
        client: httpx.AsyncClient | None = None,
        poll_interval: float = POLL_INTERVAL_SECONDS,
    ) -> None:
        self.model, self.budget, self.output_tokens = model, budget, output_tokens
        self.client = BatchClient(api_key, client)
        self.path = run_dir / "batches.jsonl"
        self.poll_interval = poll_interval
        self.recovery: dict[str, str] = {}
        self.recovery_keys: dict[CallKey, tuple[str, str]] = {}
        self.unresolved: dict[str, list[str]] = {}
        self.on_results: Callable[[dict[CallKey, CallReply | BatchError]], Awaitable[None]] | None = None
        for record in _read_records(self.path):
            _validate_journal_record(record)
            if record.get("model_label") != model.label:
                continue
            if record.get("event") == "intent":
                self.unresolved[record["intent_id"]] = record["custom_ids"]
            elif record.get("event") == "rejected":
                self.unresolved.pop(record["intent_id"], None)
            elif record.get("event") == "failed":
                self.recovery = {key: value for key, value in self.recovery.items() if value != record["batch_id"]}
            elif "estimate" in record and "batch_id" in record:
                self.unresolved.pop(record.get("intent_id", ""), None)
                for item_id in record["custom_ids"]:
                    self.recovery[item_id] = record["batch_id"]
                for item in record.get("calls", []):
                    key = CallKey(**item["key"])
                    self.recovery_keys[key] = (item["prompt_sha256"], item["custom_id"])

        recorded = _recorded_batch_ids(self.path)
        self.recovery = {
            item_id: batch_id for item_id, batch_id in self.recovery.items() if recorded.get(item_id) != batch_id
        }
        self.recovery_keys = {key: value for key, value in self.recovery_keys.items() if value[1] in self.recovery}

    def _validate_calls(self, calls: Sequence[PlannedCall]) -> dict[str, PlannedCall]:
        if self.model.batch_input_usd_per_m is None or self.model.batch_output_usd_per_m is None:
            raise ValueError("model has no batch variant")
        for call in calls:
            if call.key.model != self.model.label:
                raise ValueError("call model differs from batch model")
            if call.prompt_sha256 != message_sha256(call.messages):
                raise ValueError("call prompt digest does not match its messages")
        ids = {custom_id(call.key, call.prompt_sha256): call for call in calls}
        if len(ids) != len(calls) or len({call.key for call in calls}) != len(calls):
            raise ValueError("duplicate call identity")
        return ids

    async def run(self, calls: Sequence[PlannedCall]) -> dict[CallKey, CallReply | BatchError]:
        ids = self._validate_calls(calls)
        if self.unresolved:
            raise BatchError("an earlier batch submission has an unknown outcome; manual reconciliation is required")
        for call in calls:
            prior = self.recovery_keys.get(call.key)
            if prior is not None and prior[0] != call.prompt_sha256:
                raise ValueError(f"question {call.key.question_id}: prompt changed for {call.key.arm}")
        results: dict[str, CallReply | BatchError] = {}
        recovered = {item_id for item_id in ids if item_id in self.recovery}
        for batch_id in {self.recovery[item_id] for item_id in recovered}:
            finished = await self._finish(batch_id)
            results.update(finished)
            if self.on_results is not None:
                await self.on_results(
                    {ids[item_id].key: finished[item_id] for item_id in recovered if item_id in finished}
                )
        pending = [(item_id, call) for item_id, call in ids.items() if item_id not in recovered]
        for group in self._split_groups(pending):
            try:
                finished = await self._submit_group(group)
            except BatchError as exc:
                if self.budget.refusal is None or self.on_results is None:
                    raise
                finished = {item_id: exc for item_id, _ in group}
            results.update(finished)
            if self.on_results is not None:
                await self.on_results({call.key: finished[item_id] for item_id, call in group})
        return {call.key: results[item_id] for item_id, call in ids.items()}

    def _split_groups(self, calls: list[tuple[str, PlannedCall]]) -> list[list[tuple[str, PlannedCall]]]:
        groups: list[list[tuple[str, PlannedCall]]] = []
        group: list[tuple[str, PlannedCall]] = []
        size = 4096
        for item_id, call in calls:
            request_size = len(json.dumps(call.messages).encode()) + len(call.session.encode()) + 1024
            if request_size + 4096 > MAX_BATCH_BYTES:
                raise BatchError("one request exceeds the batch byte limit")
            if group and (len(group) == MAX_REQUESTS_PER_BATCH or size + request_size > MAX_BATCH_BYTES):
                groups.append(group)
                group, size = [], 4096
            group.append((item_id, call))
            size += request_size
        if group:
            groups.append(group)
        return groups

    async def _submit_group(self, group: list[tuple[str, PlannedCall]]) -> dict[str, CallReply | BatchError]:
        input_price, output_price = self.model.batch_input_usd_per_m, self.model.batch_output_usd_per_m
        assert input_price is not None
        assert output_price is not None
        prompt_tokens = sum(count_tokens(self.model.slug, json.dumps(call.messages)) for _, call in group)
        # output_tokens is the documented expected completion size, not the request maximum.
        expected = (prompt_tokens * input_price + len(group) * self.output_tokens * output_price) / 1_000_000
        requests = [
            {
                "custom_id": item_id,
                "body": {
                    "messages": call.messages,
                    "max_tokens": self.model.max_tokens,
                    "reasoning": self.model.reasoning,
                    "session_id": call.session,
                },
            }
            for item_id, call in group
        ]
        async with self.budget.lock:
            if not self.budget.can_afford(expected):
                error = f"batch estimated spend exceeds budget: ${self.budget.committed_usd() + expected:.6f}"
                self.budget.refuse(error)
                raise BatchError(error)
            intent_id = str(uuid.uuid4())
            item_ids = [item_id for item_id, _ in group]
            _append_record(
                self.path,
                {
                    "event": "intent",
                    "intent_id": intent_id,
                    "model_label": self.model.label,
                    "custom_ids": item_ids,
                    "calls": [
                        {"key": vars(call.key), "prompt_sha256": call.prompt_sha256, "custom_id": item_id}
                        for item_id, call in group
                    ],
                    "estimate": expected,
                },
            )
            self.unresolved[intent_id] = item_ids
            self.budget.pending_usd[intent_id] = expected
            try:
                submitted = await self.client.submit(self.model, requests)
            except BatchRejected as exc:
                _append_record(
                    self.path, {"event": "rejected", "intent_id": intent_id, "model_label": self.model.label}
                )
                del self.unresolved[intent_id]
                self.budget.pending_usd.pop(intent_id)
                if exc.status_code in {401, 402, 403}:
                    self.budget.refuse(str(exc))
                raise
            batch_id = submitted["id"]
            _append_record(
                self.path,
                {
                    "batch_id": batch_id,
                    "model_label": self.model.label,
                    "slug": self.model.slug,
                    "custom_ids": item_ids,
                    "calls": [
                        {"key": vars(call.key), "prompt_sha256": call.prompt_sha256, "custom_id": item_id}
                        for item_id, call in group
                    ],
                    "submitted_utc": datetime.now(UTC).isoformat(),
                    "estimate": expected,
                    "intent_id": intent_id,
                },
            )
            del self.unresolved[intent_id]
            self.budget.pending_usd.pop(intent_id)
            self.budget.pending_usd[batch_id] = expected
            for item_id in item_ids:
                self.recovery[item_id] = batch_id
        return await self._finish(batch_id)

    async def _await_terminal(self, batch_id: str) -> dict[str, Any]:
        while True:
            batch = await self.client.get(batch_id)
            if batch["status"] in TERMINAL_STATUSES:
                return batch
            if batch["status"] not in {"validating", "in_progress", "finalizing", "cancelling"}:
                raise BatchError(f"unknown batch status {batch['status']!r}")
            await asyncio.sleep(self.poll_interval)

    async def _finish(self, batch_id: str) -> dict[str, CallReply | BatchError]:
        batch = await self._await_terminal(batch_id)
        if batch["status"] != "completed":
            error = (batch.get("error") or {}).get("message") or batch["status"]
            _append_record(self.path, {"event": "failed", "batch_id": batch_id, "model_label": self.model.label})
            async with self.budget.lock:
                self.budget.pending_usd.pop(batch_id, None)
            for key, value in list(self.recovery.items()):
                if value == batch_id:
                    del self.recovery[key]
            return {key: BatchError(f"batch {batch_id}: {error}") for key in self._batch_ids(batch_id)}
        usage = batch["usage"]
        missing_upstream = (
            usage.get("is_byok") is True and (usage.get("cost_details") or {}).get("upstream_inference_cost") is None
        )
        cost = None if missing_upstream else _reported_charge(usage)
        ids = self._batch_ids(batch_id)
        _append_record(
            self.path,
            {
                "event": "completed",
                "batch_id": batch_id,
                "model_label": self.model.label,
                "custom_ids": ids,
                "cost": cost,
            },
        )
        if batch_id in self.budget.pending_usd and cost is not None:
            self.budget.pending_usd[batch_id] = cost
        while True:
            try:
                rows = await self.client.results(batch_id)
                break
            except BatchNotReady:
                await asyncio.sleep(self.poll_interval)
        returned = [row["custom_id"] for row in rows]
        if len(returned) != len(set(returned)) or set(returned) != set(ids):
            raise BatchError("batch results do not match submitted request IDs")
        replies = _build_replies(rows, cost, self.model, batch)
        self.budget.unpriced_calls += sum(
            isinstance(reply, CallReply) and bool(reply.pricing_error) for reply in replies.values()
        )
        async with self.budget.lock:
            if batch_id in self.budget.pending_usd:
                self.budget.pending_usd.pop(batch_id)
                if cost is not None:
                    self.budget.spent_usd += cost
        return replies

    def _batch_ids(self, batch_id: str) -> list[str]:
        return [
            custom_id
            for record in _read_records(self.path)
            if record.get("batch_id") == batch_id
            and record.get("model_label") == self.model.label
            and "estimate" in record
            for custom_id in record.get("custom_ids", [])
        ]


def _reported_charge(usage: dict[str, Any]) -> float | None:
    """OpenRouter's charge under the production BYOK rule: a BYOK route reports cost 0 and the provider's charge
    as cost_details.upstream_inference_cost."""
    upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost")
    is_byok = usage.get("is_byok") is True
    if is_byok and upstream is None:
        raise BatchError("BYOK usage reports no upstream_inference_cost")
    charge = charged_usd(
        _CallUsage(
            cost_usd=None if usage.get("cost") is None else float(usage["cost"]),
            byok_upstream_usd=None if upstream is None else float(upstream),
            is_byok=is_byok,
            tokens=NO_TOKENS,
        )
    )
    if charge is not None and (not math.isfinite(charge) or charge < 0):
        raise BatchError("batch charge must be finite and nonnegative")
    return charge


def _allocate_batch_cost(missing: list[dict[str, Any]], unallocated: float, model: BacktestModel) -> dict[str, float]:
    """Split the batch charge not covered by per-item costs across rows, in proportion to their token price."""
    weights = [
        row["response"]["body"]["usage"].get("prompt_tokens", 0) * model.batch_input_usd_per_m
        + row["response"]["body"]["usage"].get("completion_tokens", 0) * model.batch_output_usd_per_m
        for row in missing
    ]
    if missing and sum(weights) <= 0:
        raise BatchError("batch cost cannot be allocated across successful rows")
    return {
        row["custom_id"]: unallocated * weight / sum(weights) if sum(weights) else 0.0
        for row, weight in zip(missing, weights, strict=True)
    }


def _batch_charges(
    rows: list[dict[str, Any]], cost: float | None, model: BacktestModel
) -> tuple[dict[str, float | None], dict[str, float], str | None]:
    good = [row for row in rows if not row.get("error") and (row.get("response") or {}).get("status_code") == 200]
    item_unpriced = any(
        (usage := row["response"]["body"]["usage"]).get("is_byok") is True
        and (usage.get("cost_details") or {}).get("upstream_inference_cost") is None
        for row in good
    )
    pricing_error = "batch usage has no measurable charge" if cost is None or item_unpriced else None
    item_charges: dict[str, float | None] = (
        {row["custom_id"]: _reported_charge(row["response"]["body"]["usage"]) for row in good}
        if pricing_error is None
        else {row["custom_id"]: None for row in good}
    )
    explicit = sum(charge for charge in item_charges.values() if charge is not None)
    missing = [row for row in good if item_charges[row["custom_id"]] is None]
    allocations = _allocate_batch_cost(missing, cost - explicit, model) if cost is not None else {}
    if (
        pricing_error is None
        and cost is not None
        and (explicit > cost + 1e-9 or (not missing and abs(explicit - cost) > 1e-9))
    ):
        raise BatchError("batch cost cannot be allocated across successful rows")
    return item_charges, allocations, pricing_error


def _build_replies(
    rows: list[dict[str, Any]], cost: float | None, model: BacktestModel, batch: dict[str, Any]
) -> dict[str, CallReply | BatchError]:
    item_charges, allocations, pricing_error = _batch_charges(rows, cost, model)
    result: dict[str, CallReply | BatchError] = {}
    for row in rows:
        custom_id = row["custom_id"]
        response = row.get("response") or {}
        if row.get("error") or response.get("status_code") != 200:
            result[custom_id] = BatchError(
                str(row.get("error") or f"HTTP {response.get('status_code')}"), batch_id=str(batch["id"])
            )
            continue
        body = response["body"]
        usage = dict(body["usage"])
        usage["batch_id"] = str(batch["id"])
        charge = item_charges[custom_id]
        present = charge is not None
        if charge is None and custom_id in allocations:
            charge = allocations[custom_id]
        usage["cost_source"] = "item" if present else "batch_allocation"
        if pricing_error:
            usage["cost_source"] = "pricing_error"
            usage["batch_usage"] = batch["usage"]
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        tokens = TokenCounts(
            prompt=usage.get("prompt_tokens", 0),
            completion=usage.get("completion_tokens", 0),
            cached=prompt_details.get("cached_tokens", 0),
            reasoning=completion_details.get("reasoning_tokens", 0),
        )
        result[custom_id] = CallReply(
            ModelReply(body["choices"][0]["message"].get("content") or "", tokens, charge),
            usage,
            prompt_details.get("cache_write_tokens", 0),
            model.upstream_provider,
            body.get("id") or response.get("request_id"),
            _timestamp(batch["created_at"]),
            _timestamp(batch["finalized_at"]),
            pricing_error=pricing_error,
        )
    return result
