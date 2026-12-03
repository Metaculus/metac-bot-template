from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.probes.bench_common import batch_api
from scripts.probes.bench_common.batch_api import BatchBudget, BatchCoordinator, BatchError
from scripts.probes.bench_common.paid_call import SpendMeter
from scripts.probes.cross_pollination_bench.models import BENCH_MODELS
from scripts.probes.cross_pollination_bench.request import BenchReply, bench_call_identity, first_messages


@pytest.fixture(autouse=True)
def no_lookup_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_api, "NOT_FOUND_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(batch_api, "LOOKUP_RETRY_BACKOFF_SECONDS", 0.0)


class FakeBatchServer:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.batches: dict[str, dict[str, Any]] = {}
        self.rate_limit = False
        self.fail_get = False
        self.fail_submit = False
        self.failed_batch = False
        self.item_cost = False
        self.bad_items = False
        self.polls: dict[str, int] = {}
        self.not_found_lookups = 0
        self.transient_lookups = 0
        self.byok = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.rate_limit:
            self.rate_limit = False
            return httpx.Response(429)
        if request.method == "POST":
            if self.fail_submit:
                raise httpx.ReadError("submission outcome unknown")
            payload = json.loads(request.content)
            assert list(payload) == ["endpoint", "model", "provider", "completion_window", "requests"]
            batch_id = str(len(self.batches))
            self.batches[batch_id] = payload
            return httpx.Response(202, json={"id": batch_id, "status": "validating"})
        batch_id = request.url.path.split("/")[-2 if request.url.path.endswith("/results") else -1]
        if self.transient_lookups:
            self.transient_lookups -= 1
            raise httpx.ConnectTimeout("simulated network blip")
        if self.fail_get:
            raise httpx.ReadError("simulated interruption")
        payload = self.batches[batch_id]
        if request.url.path.endswith("/results"):
            rows = [
                {
                    "custom_id": item["custom_id"],
                    "error": None,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "id": item["custom_id"],
                            "choices": [{"message": {"content": item["body"]["session_id"]}}],
                            "usage": {
                                "prompt_tokens": (payload["requests"].index(item) + 1) * 10,
                                "completion_tokens": 5,
                            },
                        },
                    },
                }
                for item in reversed(payload["requests"])
            ]
            if self.item_cost:
                for row in rows:
                    row["response"]["body"]["usage"].update(self.usage_charging(0.02 / len(rows)))
            if self.bad_items:
                rows[0]["error"], rows[0]["response"] = {"message": "item failed"}, None
                rows[1]["response"]["body"]["choices"][0]["message"]["content"] = ""
            offset = int(request.url.params.get("cursor", "0"))
            return httpx.Response(
                200,
                json={
                    "data": rows[offset : offset + 1],
                    "has_more": offset + 1 < len(rows),
                    "next_cursor": str(offset + 1),
                },
            )
        if self.not_found_lookups:
            self.not_found_lookups -= 1
            return httpx.Response(404, json={"error": {"code": 404, "message": f"Batch job {batch_id} not found."}})
        if self.failed_batch:
            return httpx.Response(
                200, json={"id": batch_id, "status": "failed", "error": {"message": "failed upstream"}}
            )
        self.polls[batch_id] = self.polls.get(batch_id, 0) + 1
        if self.polls[batch_id] <= 2:
            return httpx.Response(
                200, json={"id": batch_id, "status": ("validating", "in_progress")[self.polls[batch_id] - 1]}
            )
        return httpx.Response(
            200,
            json={
                "id": batch_id,
                "status": "completed",
                "created_at": 1,
                "finalized_at": 2,
                "usage": self.usage_charging(0.02),
            },
        )

    def usage_charging(self, charge: float) -> dict[str, Any]:
        if self.byok:
            return {"cost": 0, "is_byok": True, "cost_details": {"upstream_inference_cost": charge}}
        return {"cost": charge}


async def invoke(coordinator: BatchCoordinator, number: int) -> Any:
    token = bench_call_identity.set((number, "haiku", 1, "first"))
    try:
        return await coordinator.call(first_messages(f"question {number}"), f"session-{number}")
    finally:
        bench_call_identity.reset(token)


def coordinator(tmp_path: Path, server: FakeBatchServer, cap: float = 1.0) -> BatchCoordinator:
    meter = SpendMeter(cap)
    return BatchCoordinator(
        BENCH_MODELS[0],
        api_key="fake",
        meter=meter,
        run_dir=tmp_path,
        output_tokens=100,
        budget=BatchBudget(meter),
        client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
        poll_interval=0,
        quiet_period=0.01,
    )


async def test_batch_results_are_matched_and_cost_allocated(tmp_path: Path) -> None:
    server = FakeBatchServer()
    batch = coordinator(tmp_path, server)
    replies = await asyncio.gather(invoke(batch, 1), invoke(batch, 2))
    assert [reply.reply.text for reply in replies] == ["session-1", "session-2"]
    assert sum(reply.reply.charged_usd or 0 for reply in replies) == pytest.approx(0.02)
    assert replies[0].reply.charged_usd < replies[1].reply.charged_usd
    assert all(reply.usage["cost_source"] == "batch_allocation" for reply in replies)
    assert len(server.batches) == 1
    assert len([request for request in server.requests if request.url.path.endswith("/results")]) == 2


async def test_cap_blocks_all_network(tmp_path: Path) -> None:
    server = FakeBatchServer()
    batch = coordinator(tmp_path, server, cap=0.00000001)
    with pytest.raises(BatchError, match="spend"):
        await invoke(batch, 1)
    assert not server.requests


async def test_rate_limit_is_retried(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.rate_limit = True
    batch = coordinator(tmp_path, server)
    assert (await invoke(batch, 1)).reply.text == "session-1"
    assert len([request for request in server.requests if request.method == "POST"]) == 2


async def test_lookup_right_after_submit_tolerates_not_found(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.not_found_lookups = 2
    assert (await invoke(coordinator(tmp_path, server), 1)).reply.text == "session-1"
    assert len([request for request in server.requests if request.method == "POST"]) == 1


async def test_lookup_that_stays_not_found_raises(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.not_found_lookups = batch_api.MAX_NOT_FOUND_RETRIES + 1
    with pytest.raises(BatchError, match="404"):
        await invoke(coordinator(tmp_path, server), 1)


async def test_network_blips_while_polling_are_retried(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.transient_lookups = batch_api.MAX_LOOKUP_RETRIES
    assert (await invoke(coordinator(tmp_path, server), 1)).reply.text == "session-1"
    assert len([request for request in server.requests if request.method == "POST"]) == 1


async def test_resume_recovers_submitted_batch(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.fail_get = True
    with pytest.raises(httpx.ReadError):
        await invoke(coordinator(tmp_path, server), 1)
    server.fail_get = False
    assert (await invoke(coordinator(tmp_path, server), 1)).reply.text == "session-1"
    assert len([request for request in server.requests if request.method == "POST"]) == 1


async def test_unknown_submit_outcome_fails_shut_on_resume(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.fail_submit = True
    with pytest.raises(httpx.ReadError):
        await invoke(coordinator(tmp_path, server), 1)
    server.fail_submit = False
    with pytest.raises(BatchError, match="unknown outcome"):
        await invoke(coordinator(tmp_path, server), 1)
    assert len(server.requests) == 1


async def test_failed_batch_surfaces_error(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.failed_batch = True
    with pytest.raises(BatchError, match="failed upstream"):
        await invoke(coordinator(tmp_path, server), 1)


async def test_item_errors_and_empty_reply(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.bad_items = True
    batch = coordinator(tmp_path, server)
    results = await asyncio.gather(invoke(batch, 1), invoke(batch, 2), return_exceptions=True)
    assert isinstance(results[0], BenchReply)
    assert results[0].reply.text == ""
    assert results[0].reply.charged_usd == pytest.approx(0.02)
    assert isinstance(results[1], BatchError)


@pytest.mark.parametrize("item_cost", [False, True])
async def test_byok_batch_charges_upstream_cost(tmp_path: Path, item_cost: bool) -> None:
    server = FakeBatchServer()
    server.byok, server.item_cost = True, item_cost
    batch = coordinator(tmp_path, server)
    replies = await asyncio.gather(invoke(batch, 1), invoke(batch, 2))
    assert sum(reply.reply.charged_usd or 0 for reply in replies) == pytest.approx(0.02)
    assert batch.budget.committed() == pytest.approx(0.02)


async def test_explicit_item_cost(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.item_cost = True
    batch = coordinator(tmp_path, server)
    replies = await asyncio.gather(invoke(batch, 1), invoke(batch, 2))
    assert [reply.reply.charged_usd for reply in replies] == [0.01, 0.01]
    assert all(reply.usage["cost_source"] == "item" for reply in replies)


async def test_request_count_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_api, "MAX_REQUESTS_PER_BATCH", 1)
    server = FakeBatchServer()
    batch = coordinator(tmp_path, server)
    await asyncio.gather(invoke(batch, 1), invoke(batch, 2))
    assert len(server.batches) == 2
