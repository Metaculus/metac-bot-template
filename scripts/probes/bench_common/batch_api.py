"""OpenRouter batch transport and resumable per-model request coordination."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import openai

from metaculus_bot.credit_telemetry import NO_TOKENS, TokenCounts, _CallUsage
from scripts.probes.bench_common.paid_call import MAX_COMPLETION_TOKENS, ModelReply, SpendMeter, charged_usd
from scripts.probes.bench_common.prompting import count_tokens
from scripts.probes.cross_pollination_bench.models import REASONING, BenchModel
from scripts.probes.cross_pollination_bench.request import BenchReply, bench_call_identity, message_sha256

MAX_REQUESTS_PER_BATCH = 1000
MAX_BATCH_BYTES = 190_000_000
POLL_INTERVAL_SECONDS = 60.0
QUIET_PERIOD_SECONDS = 0.1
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

    async def submit(self, model: BenchModel, requests: list[dict[str, Any]]) -> dict[str, Any]:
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


@dataclass
class _Queued:
    custom_id: str
    messages: list[dict[str, Any]]
    session: str
    future: asyncio.Future[BenchReply]


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def _append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(json.dumps(record) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _timestamp(value: Any) -> str:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, UTC).isoformat()
    return str(value)


def _custom_id(identity: tuple[int, str, int, str], digest: str) -> str:
    key = json.dumps([*identity, digest], separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()


class BatchCoordinator:
    def __init__(
        self,
        model: BenchModel,
        *,
        api_key: str,
        meter: SpendMeter,
        run_dir: Path,
        output_tokens: int,
        budget: BatchBudget,
        client: httpx.AsyncClient | None = None,
        poll_interval: float = POLL_INTERVAL_SECONDS,
        quiet_period: float = QUIET_PERIOD_SECONDS,
    ) -> None:
        self.model, self.meter, self.output_tokens, self.budget = model, meter, output_tokens, budget
        self.client = BatchClient(api_key, client)
        self.path = run_dir / "batches.jsonl"
        self.budget.initialize(self.path)
        self.poll_interval, self.quiet_period = poll_interval, quiet_period
        self.queue: list[_Queued] = []
        self.flush_task: asyncio.Task[None] | None = None
        self.recovery: dict[str, str] = {}
        self.unresolved: dict[str, list[str]] = {}
        self.recovery_tasks: dict[str, asyncio.Task[dict[str, BenchReply | BatchError]]] = {}
        for record in _read_records(self.path):
            if record.get("model_label") != model.label:
                continue
            if record.get("event") == "rejected":
                self.unresolved.pop(record["intent_id"], None)
            elif record.get("event") == "intent":
                self.unresolved[record["intent_id"]] = record["custom_ids"]
            elif record.get("event") == "failed":
                self.recovery = {key: value for key, value in self.recovery.items() if value != record["batch_id"]}
            elif "custom_ids" in record:
                self.unresolved.pop(record.get("intent_id", ""), None)
                for custom_id in record["custom_ids"]:
                    self.recovery[custom_id] = record["batch_id"]

    async def call(self, messages: list[dict[str, Any]], session: str) -> BenchReply:
        identity = bench_call_identity.get()
        if identity is None:
            raise ValueError("batch calls require a question, model, draw and stage identity")
        custom_id = _custom_id(identity, message_sha256(messages))
        if any(custom_id in ids for ids in self.unresolved.values()):
            raise BatchError("an earlier batch submission has an unknown outcome; manual reconciliation is required")
        if custom_id in self.recovery:
            batch_id = self.recovery[custom_id]
            if batch_id not in self.recovery_tasks:
                self.recovery_tasks[batch_id] = asyncio.create_task(self._finish(batch_id))
            result = (await self.recovery_tasks[batch_id]).get(custom_id, BatchError("batch omitted request"))
            if isinstance(result, BatchError):
                raise result
            if custom_id in self.budget.recorded:
                result.usage["batch_previously_recorded"] = True
            return result
        future: asyncio.Future[BenchReply] = asyncio.get_running_loop().create_future()
        self.queue.append(_Queued(custom_id, messages, session, future))
        if self.flush_task is not None and not self.flush_task.done():
            self.flush_task.cancel()
        self.flush_task = asyncio.create_task(self._flush())
        return await future

    async def _flush(self) -> None:
        await asyncio.sleep(self.quiet_period)
        queued, self.queue = self.queue, []
        # Set this to None before awaiting network calls so later stages can queue independently.
        self.flush_task = None

        async def process(group: list[_Queued]) -> None:
            try:
                await self._submit_group(group)
            except Exception as exc:
                for item in group:
                    if not item.future.done():
                        item.future.set_exception(exc)
                raise

        groups: list[list[_Queued]] = []
        group: list[_Queued] = []
        size = 4096
        for item in queued:
            request_size = len(json.dumps(item.messages).encode()) + len(item.session.encode()) + 1024
            if request_size > MAX_BATCH_BYTES:
                item.future.set_exception(BatchError("one request exceeds the batch byte limit"))
                continue
            if group and (len(group) == MAX_REQUESTS_PER_BATCH or size + request_size > MAX_BATCH_BYTES):
                groups.append(group)
                group, size = [], 4096
            group.append(item)
            size += request_size
        if group:
            groups.append(group)
        await asyncio.gather(*(process(group) for group in groups))

    async def _submit_group(self, group: list[_Queued]) -> None:
        prompt_tokens = sum(count_tokens(self.model.slug, json.dumps(item.messages)) for item in group)
        expected = (
            prompt_tokens * self.model.batch_input_usd_per_m
            + len(group) * self.output_tokens * self.model.batch_output_usd_per_m
        ) / 1_000_000
        worst = (
            prompt_tokens * self.model.batch_input_usd_per_m
            + len(group) * MAX_COMPLETION_TOKENS * self.model.batch_output_usd_per_m
        ) / 1_000_000
        requests = [
            {
                "custom_id": item.custom_id,
                "body": {
                    "messages": item.messages,
                    "max_tokens": MAX_COMPLETION_TOKENS,
                    "reasoning": REASONING,
                    "session_id": item.session,
                },
            }
            for item in group
        ]
        logger.info("Batch %s expected $%.6f, worst case $%.6f", self.model.label, expected, worst)
        async with self.budget.lock:
            if self.meter.stop_reason is not None:
                raise BatchError(self.meter.stop_reason)
            if self.budget.committed() + expected > self.meter.cap_usd:
                error = f"batch estimated spend exceeds cap: ${self.budget.committed() + expected:.6f}"
                self.meter.refuse(error)
                raise BatchError(error)
            intent_id = str(uuid.uuid4())
            intent = {
                "event": "intent",
                "intent_id": intent_id,
                "model_label": self.model.label,
                "custom_ids": [item.custom_id for item in group],
                "estimate": expected,
            }
            _append_record(self.path, intent)
            self.unresolved[intent_id] = intent["custom_ids"]
            self.budget.pending[intent_id] = expected
            try:
                submitted = await self.client.submit(self.model, requests)
            except BatchRejected as exc:
                _append_record(
                    self.path, {"event": "rejected", "intent_id": intent_id, "model_label": self.model.label}
                )
                del self.unresolved[intent_id]
                self.budget.pending.pop(intent_id)
                if exc.status_code in {401, 402, 403}:
                    self.meter.refuse(str(exc))
                raise
            batch_id = submitted["id"]
            record = {
                "batch_id": batch_id,
                "model_label": self.model.label,
                "slug": self.model.slug,
                "custom_ids": [item.custom_id for item in group],
                "submitted_utc": datetime.now(UTC).isoformat(),
                "estimate": expected,
                "intent_id": intent_id,
            }
            _append_record(self.path, record)
            del self.unresolved[intent_id]
            self.budget.pending.pop(intent_id)
            self.budget.pending[batch_id] = expected
            for item in group:
                self.recovery[item.custom_id] = batch_id
        results = await self._finish(batch_id)
        for item in group:
            result = results.get(item.custom_id, BatchError(f"batch {batch_id} omitted request {item.custom_id}"))
            if not item.future.done():
                if isinstance(result, BatchError):
                    item.future.set_exception(result)
                else:
                    item.future.set_result(result)

    async def _await_terminal(self, batch_id: str) -> dict[str, Any]:
        while True:
            batch = await self.client.get(batch_id)
            if batch["status"] in TERMINAL_STATUSES:
                return batch
            if batch["status"] not in {"validating", "in_progress", "finalizing", "cancelling"}:
                raise BatchError(f"unknown batch status {batch['status']!r}")
            await asyncio.sleep(self.poll_interval)

    async def _finish(self, batch_id: str) -> dict[str, BenchReply | BatchError]:
        batch = await self._await_terminal(batch_id)
        if batch["status"] != "completed":
            error = (batch.get("error") or {}).get("message") or batch["status"]
            _append_record(self.path, {"event": "failed", "batch_id": batch_id, "model_label": self.model.label})
            async with self.budget.lock:
                self.budget.pending.pop(batch_id, None)
            for key, value in list(self.recovery.items()):
                if value == batch_id:
                    del self.recovery[key]
            return {key: BatchError(f"batch {batch_id}: {error}") for key in self._batch_ids(batch_id)}
        cost = _reported_charge(batch["usage"])
        if cost is None:
            raise BatchError(f"completed batch {batch_id} reports no cost")
        ids = self._batch_ids(batch_id)
        already = sum(self.budget.recorded.get(custom_id, 0.0) for custom_id in ids)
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
        self.budget.pending[batch_id] = max(0.0, cost - already)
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
        async with self.budget.lock:
            self.budget.pending.pop(batch_id, None)
            self.budget.settled += max(0.0, cost - already)
        return replies

    def _batch_ids(self, batch_id: str) -> list[str]:
        return [
            custom_id
            for record in _read_records(self.path)
            if record.get("batch_id") == batch_id and "estimate" in record
            for custom_id in record.get("custom_ids", [])
        ]


def _reported_charge(usage: dict[str, Any]) -> float | None:
    """OpenRouter's charge under the production BYOK rule: a BYOK route reports cost 0 and the provider's charge
    as cost_details.upstream_inference_cost."""
    upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost")
    is_byok = usage.get("is_byok") is True
    if is_byok and upstream is None:
        raise BatchError("BYOK usage reports no upstream_inference_cost")
    return charged_usd(
        _CallUsage(
            cost_usd=None if usage.get("cost") is None else float(usage["cost"]),
            byok_upstream_usd=None if upstream is None else float(upstream),
            is_byok=is_byok,
            tokens=NO_TOKENS,
        )
    )


def _allocate_batch_cost(missing: list[dict[str, Any]], unallocated: float, model: BenchModel) -> dict[str, float]:
    """Split the batch charge not covered by per-item costs across rows, in proportion to their token price."""
    weights = [
        row["response"]["body"]["usage"].get("prompt_tokens", 0) * model.batch_input_usd_per_m
        + row["response"]["body"]["usage"].get("completion_tokens", 0) * model.batch_output_usd_per_m
        for row in missing
    ]
    if missing and sum(weights) <= 0 and abs(unallocated) > 1e-9:
        raise BatchError("batch cost cannot be allocated across successful rows")
    return {
        row["custom_id"]: unallocated * weight / sum(weights) if sum(weights) else 0.0
        for row, weight in zip(missing, weights, strict=True)
    }


def _build_replies(
    rows: list[dict[str, Any]], cost: float, model: BenchModel, batch: dict[str, Any]
) -> dict[str, BenchReply | BatchError]:
    good = [row for row in rows if not row.get("error") and (row.get("response") or {}).get("status_code") == 200]
    item_charges = {row["custom_id"]: _reported_charge(row["response"]["body"]["usage"]) for row in good}
    explicit = sum(charge for charge in item_charges.values() if charge is not None)
    missing = [row for row in good if item_charges[row["custom_id"]] is None]
    allocations = _allocate_batch_cost(missing, cost - explicit, model)
    if explicit > cost + 1e-9 or (not missing and abs(explicit - cost) > 1e-9):
        raise BatchError("batch cost cannot be allocated across successful rows")
    result: dict[str, BenchReply | BatchError] = {}
    for row in rows:
        custom_id = row["custom_id"]
        response = row.get("response") or {}
        if row.get("error") or response.get("status_code") != 200:
            result[custom_id] = BatchError(str(row.get("error") or f"HTTP {response.get('status_code')}"))
            continue
        body = response["body"]
        usage = dict(body["usage"])
        charge = item_charges[custom_id]
        present = charge is not None
        if charge is None:
            charge = allocations[custom_id]
        usage["cost_source"] = "item" if present else "batch_allocation"
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        tokens = TokenCounts(
            prompt=usage.get("prompt_tokens", 0),
            completion=usage.get("completion_tokens", 0),
            cached=prompt_details.get("cached_tokens", 0),
            reasoning=completion_details.get("reasoning_tokens", 0),
        )
        result[custom_id] = BenchReply(
            ModelReply(body["choices"][0]["message"].get("content") or "", tokens, charge),
            usage,
            prompt_details.get("cache_write_tokens", 0),
            model.upstream_provider,
            body.get("id") or response.get("request_id"),
            _timestamp(batch["created_at"]),
            _timestamp(batch["finalized_at"]),
        )
    return result
