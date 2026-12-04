from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from metaculus_bot.backtest import batch_call as batch_api
from metaculus_bot.backtest.batch_call import BatchCoordinator, BatchError
from metaculus_bot.backtest.model_call import BenchReply, CallKey, PlannedCall, first_messages, message_sha256
from metaculus_bot.backtest.models import CHEAP_MODELS
from metaculus_bot.backtest.spend import InvocationBudget
from tests.backtest.backtest_fakes import FakeBatchServer


@pytest.fixture(autouse=True)
def no_lookup_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_api, "NOT_FOUND_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(batch_api, "LOOKUP_RETRY_BACKOFF_SECONDS", 0.0)


def planned(number: int) -> PlannedCall:
    messages = first_messages(f"question {number}")
    return PlannedCall(
        CallKey(number, "first", "haiku", 1), messages, message_sha256(messages), f"session-{number}", {}
    )


async def invoke_many(coordinator: BatchCoordinator, *numbers: int) -> list[Any]:
    calls = [planned(number) for number in numbers]
    results = await coordinator.run(calls)
    return [results[call.key] for call in calls]


async def invoke(coordinator: BatchCoordinator, number: int) -> Any:
    result = (await invoke_many(coordinator, number))[0]
    if isinstance(result, BatchError):
        raise result
    return result


def coordinator(tmp_path: Path, server: FakeBatchServer, cap: float = 1.0) -> BatchCoordinator:
    return BatchCoordinator(
        CHEAP_MODELS[0],
        api_key="fake",
        run_dir=tmp_path,
        output_tokens=100,
        budget=InvocationBudget(cap),
        client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
        poll_interval=0,
    )


async def test_batch_results_are_matched_and_cost_allocated(tmp_path: Path) -> None:
    server = FakeBatchServer()
    batch = coordinator(tmp_path, server)
    replies = await invoke_many(batch, 1, 2)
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


async def test_resume_rejects_changed_prompt_for_submitted_key(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.fail_get = True
    with pytest.raises(httpx.ReadError):
        await invoke(coordinator(tmp_path, server), 1)
    server.fail_get = False
    call = planned(1)
    messages = first_messages("edited")
    changed = PlannedCall(call.key, messages, message_sha256(messages), call.session, {})
    with pytest.raises(ValueError, match="prompt changed"):
        await coordinator(tmp_path, server).run([changed])
    assert len([request for request in server.requests if request.method == "POST"]) == 1


@pytest.mark.parametrize("status", ["failed", "expired", "cancelled"])
async def test_recovered_terminal_batch_is_not_retried_in_same_invocation(tmp_path: Path, status: str) -> None:
    server = FakeBatchServer()
    server.fail_get = True
    with pytest.raises(httpx.ReadError):
        await invoke(coordinator(tmp_path, server), 1)
    server.fail_get = False

    def terminal(request: httpx.Request) -> httpx.Response:
        server.requests.append(request)
        return httpx.Response(200, json={"id": "0", "status": status})

    resumed = coordinator(tmp_path, server)
    resumed.client.client = httpx.AsyncClient(transport=httpx.MockTransport(terminal))
    with pytest.raises(BatchError, match=status):
        await invoke(resumed, 1)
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
    results = await invoke_many(batch, 1, 2)
    assert isinstance(results[0], BenchReply)
    assert results[0].reply.text == ""
    assert results[0].reply.charged_usd == pytest.approx(0.02)
    assert isinstance(results[1], BatchError)


@pytest.mark.parametrize("item_cost", [False, True])
async def test_byok_batch_charges_upstream_cost(tmp_path: Path, item_cost: bool) -> None:
    server = FakeBatchServer()
    server.byok, server.item_cost = True, item_cost
    batch = coordinator(tmp_path, server)
    replies = await invoke_many(batch, 1, 2)
    assert sum(reply.reply.charged_usd or 0 for reply in replies) == pytest.approx(0.02)
    assert batch.budget.committed_usd() == pytest.approx(0.02)


async def test_explicit_item_cost(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.item_cost = True
    batch = coordinator(tmp_path, server)
    replies = await invoke_many(batch, 1, 2)
    assert [reply.reply.charged_usd for reply in replies] == [0.01, 0.01]
    assert all(reply.usage["cost_source"] == "item" for reply in replies)


async def test_request_count_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_api, "MAX_REQUESTS_PER_BATCH", 1)
    server = FakeBatchServer()
    batch = coordinator(tmp_path, server)
    await invoke_many(batch, 1, 2)
    assert len(server.batches) == 2


async def test_batch_byte_limit_splits_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert batch_api.MAX_BATCH_BYTES == 190_000_000
    monkeypatch.setattr(batch_api, "MAX_BATCH_BYTES", 5300)
    server = FakeBatchServer()
    await invoke_many(coordinator(tmp_path, server), 1, 2)
    assert len(server.batches) == 2


async def test_duplicate_results_raise(tmp_path: Path) -> None:
    server = FakeBatchServer()

    def duplicate(request: httpx.Request) -> httpx.Response:
        response = server(request)
        if request.url.path.endswith("/results"):
            payload = response.json()
            payload["data"] = payload["data"] * 2
            payload["has_more"] = False
            return httpx.Response(200, json=payload)
        return response

    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(duplicate))
    with pytest.raises(BatchError, match="do not match"):
        await invoke(batch, 1)


async def test_missing_results_raise(tmp_path: Path) -> None:
    server = FakeBatchServer()

    def omit(request: httpx.Request) -> httpx.Response:
        response = server(request)
        if request.url.path.endswith("/results"):
            return httpx.Response(200, json={"data": [], "has_more": False})
        return response

    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(omit))
    with pytest.raises(BatchError, match="do not match"):
        await invoke(batch, 1)


@pytest.mark.parametrize("status", [400, 401, 402, 403])
async def test_submit_rejection_frees_estimate_and_journals(tmp_path: Path, status: int) -> None:
    server = FakeBatchServer()
    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(status)))
    with pytest.raises(batch_api.BatchRejected):
        await invoke(batch, 1)
    assert not batch.budget.pending_usd
    assert bool(batch.budget.refusal) == (status in {401, 402, 403})
    assert json.loads((tmp_path / "batches.jsonl").read_text().splitlines()[-1])["event"] == "rejected"


async def test_results_wait_on_409(tmp_path: Path) -> None:
    server = FakeBatchServer()
    attempts = 0

    def not_ready(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.url.path.endswith("/results") and attempts == 0:
            attempts += 1
            return httpx.Response(409)
        return server(request)

    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(not_ready))
    assert (await invoke(batch, 1)).reply.text == "session-1"
    assert attempts == 1


async def test_rate_limit_exhaustion_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_api, "RATE_LIMIT_BACKOFF_SECONDS", 0.0)
    batch = coordinator(tmp_path, FakeBatchServer())
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(429)))
    with pytest.raises(batch_api.BatchRejected, match="rate limit"):
        await invoke(batch, 1)


@pytest.mark.parametrize("status", ["failed", "expired", "cancelled"])
async def test_terminal_failure_reports_every_call(tmp_path: Path, status: str) -> None:
    server = FakeBatchServer()

    def terminal(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"status": status})
        return server(request)

    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(terminal))
    results = await invoke_many(batch, 1, 2)
    assert all(isinstance(result, BatchError) and status in str(result) for result in results)
    assert json.loads((tmp_path / "batches.jsonl").read_text().splitlines()[-1])["event"] == "failed"


async def test_lookup_retries_5xx_and_rate_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_api, "RATE_LIMIT_BACKOFF_SECONDS", 0.0)
    server = FakeBatchServer()
    failures = [500, 429]

    def transient(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and failures:
            return httpx.Response(failures.pop(0))
        return server(request)

    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(transient))
    assert (await invoke(batch, 1)).reply.text == "session-1"
    assert not failures


async def test_zero_weight_allocation_raises(tmp_path: Path) -> None:
    server = FakeBatchServer()

    def zero_tokens(request: httpx.Request) -> httpx.Response:
        response = server(request)
        if request.url.path.endswith("/results"):
            payload = response.json()
            payload["data"][0]["response"]["body"]["usage"] = {"prompt_tokens": 0, "completion_tokens": 0}
            return httpx.Response(200, json=payload)
        return response

    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(zero_tokens))
    with pytest.raises(BatchError, match="cannot be allocated"):
        await invoke(batch, 1)


async def test_byok_without_upstream_charge_preserves_reply(tmp_path: Path) -> None:
    server = FakeBatchServer()

    def no_upstream(request: httpx.Request) -> httpx.Response:
        response = server(request)
        if request.method == "GET" and response.status_code == 200:
            payload = response.json()
            if payload.get("status") == "completed":
                payload["usage"] = {"cost": 0, "is_byok": True}
                return httpx.Response(200, json=payload)
        return response

    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(no_upstream))
    reply = await invoke(batch, 1)
    assert reply.reply.text
    assert reply.reply.charged_usd is None
    assert reply.pricing_error
    assert reply.usage["batch_usage"]["is_byok"]


async def test_more_than_1000_requests_split_into_batches(tmp_path: Path) -> None:
    server = FakeBatchServer()

    def all_results(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/results"):
            batch_id = request.url.path.split("/")[-2]
            requests = server.batches[batch_id]["requests"]
            data = [
                {
                    "custom_id": item["custom_id"],
                    "response": {
                        "status_code": 200,
                        "body": {
                            "choices": [{"message": {"content": "answer"}}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                        },
                    },
                }
                for item in requests
            ]
            return httpx.Response(200, json={"data": data, "has_more": False})
        return server(request)

    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(all_results))
    calls = [planned(number) for number in range(1001)]
    results = await batch.run(calls)
    assert len(results) == 1001
    assert sorted(len(payload["requests"]) for payload in server.batches.values()) == [1, 1000]


async def test_oversized_single_request_is_rejected_before_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(batch_api, "MAX_BATCH_BYTES", 5000)
    server = FakeBatchServer()
    with pytest.raises(BatchError, match="byte limit"):
        await invoke(coordinator(tmp_path, server), 1)
    assert not server.requests


async def test_old_submitted_journal_requires_manual_reconciliation(tmp_path: Path) -> None:
    server = FakeBatchServer()
    journal = {"batch_id": "old", "model_label": CHEAP_MODELS[0].label, "custom_ids": ["old"], "estimate": 0.1}
    (tmp_path / "batches.jsonl").write_text(json.dumps(journal) + "\n")
    with pytest.raises(BatchError, match="manual reconciliation is required"):
        await invoke(coordinator(tmp_path, server), 1)
    assert not [request for request in server.requests if request.method == "POST"]


async def test_unpriced_completed_batch_keeps_replies(tmp_path: Path) -> None:
    server = FakeBatchServer()

    def handle(request):
        response = server(request)
        if request.method == "GET" and not request.url.path.endswith("/results"):
            payload = response.json()
            if payload.get("status") == "completed":
                payload["usage"] = {"is_byok": True, "cost": 0}
                return httpx.Response(200, json=payload)
        return response

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    batch = BatchCoordinator(
        CHEAP_MODELS[0],
        api_key="fake",
        budget=InvocationBudget(1),
        run_dir=tmp_path,
        output_tokens=100,
        client=client,
        poll_interval=0,
    )
    replies = await batch.run([planned(1)])
    reply = replies[planned(1).key]
    assert isinstance(reply, BenchReply)
    assert reply.reply.text
    assert reply.pricing_error
    assert reply.usage["batch_id"] == "0"
    assert len([request for request in server.requests if request.method == "POST"]) == 1


async def test_item_unpriced_with_known_batch_total_preserves_charge_and_reply(tmp_path: Path) -> None:
    server = FakeBatchServer()

    def handle(request: httpx.Request) -> httpx.Response:
        response = server(request)
        if request.url.path.endswith("/results"):
            payload = response.json()
            payload["data"][0]["response"]["body"]["usage"].update({"is_byok": True, "cost": 0})
            return httpx.Response(200, json=payload)
        return response

    batch = coordinator(tmp_path, server)
    batch.client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    reply = await invoke(batch, 1)
    assert reply.reply.text == "session-1"
    assert reply.reply.charged_usd == pytest.approx(0.02)
    assert reply.pricing_error
    assert reply.usage["is_byok"] is True
    assert batch.budget.stop_reason
    assert batch.budget.spent_usd == pytest.approx(0.02)
