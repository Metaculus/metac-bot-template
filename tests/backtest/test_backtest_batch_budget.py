from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from metaculus_bot.backtest import batch_call
from metaculus_bot.backtest.batch_call import BatchCoordinator, BatchError
from metaculus_bot.backtest.model_call import CallKey, CallReply, PlannedCall, first_messages, message_sha256
from metaculus_bot.backtest.models import BENCH_MODELS
from metaculus_bot.backtest.spend import InvocationBudget
from tests.backtest.backtest_fakes import FakeBatchServer


def planned() -> PlannedCall:
    messages = first_messages("question")
    return PlannedCall(CallKey(1, "first", "haiku", 1), messages, message_sha256(messages), "session", {})


def make_batch(
    path: Path, server: FakeBatchServer, budget: InvocationBudget, model=BENCH_MODELS[0]
) -> BatchCoordinator:
    return BatchCoordinator(
        model,
        api_key="fake",
        budget=budget,
        run_dir=path,
        output_tokens=100,
        client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
        poll_interval=0,
    )


async def test_batch_refuses_model_without_batch_variant(tmp_path: Path) -> None:
    server = FakeBatchServer()
    model = replace(BENCH_MODELS[0], batch_input_usd_per_m=None)
    with pytest.raises(ValueError, match="no batch variant"):
        await make_batch(tmp_path, server, InvocationBudget(1), model).run([planned()])
    assert not (tmp_path / "batches.jsonl").exists()


async def test_batch_refuses_when_estimate_exceeds_budget(tmp_path: Path) -> None:
    server = FakeBatchServer()
    budget = InvocationBudget(0.000000001)
    with pytest.raises(BatchError):
        await make_batch(tmp_path, server, budget).run([planned()])
    assert budget.refusal
    assert not (tmp_path / "batches.jsonl").exists()


async def test_unresolved_intent_fails_shut_on_resume(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.fail_submit = True
    with pytest.raises(httpx.ReadError):
        await make_batch(tmp_path, server, InvocationBudget(1)).run([planned()])
    server.fail_submit = False
    with pytest.raises(BatchError, match="unknown outcome"):
        await make_batch(tmp_path, server, InvocationBudget(1)).run([planned()])
    assert len([request for request in server.requests if request.method == "POST"]) == 1


async def test_recovered_batch_not_charged_to_new_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_call, "LOOKUP_RETRY_BACKOFF_SECONDS", 0.0)
    server = FakeBatchServer()
    server.fail_get = True
    with pytest.raises(httpx.ReadError):
        await make_batch(tmp_path, server, InvocationBudget(1)).run([planned()])
    server.fail_get = False
    budget = InvocationBudget(0.01)
    result = await make_batch(tmp_path, server, budget).run([planned()])
    reply = result[planned().key]
    assert isinstance(reply, CallReply)
    assert reply.reply.charged_usd == pytest.approx(0.02)
    assert budget.committed_usd() == 0


async def test_batch_charge_uses_upstream_cost_on_shared_key(tmp_path: Path) -> None:
    server = FakeBatchServer()
    server.byok = True
    result = await make_batch(tmp_path, server, InvocationBudget(1)).run([planned()])
    reply = result[planned().key]
    assert isinstance(reply, CallReply)
    assert reply.reply.charged_usd == pytest.approx(0.02)


async def test_billed_empty_reply_recovered_without_a_second_charge(tmp_path: Path) -> None:
    server = FakeBatchServer()

    def empty_response(request: httpx.Request) -> httpx.Response:
        response = server(request)
        if request.url.path.endswith("/results"):
            payload = response.json()
            payload["data"][0]["response"]["body"]["choices"][0]["message"]["content"] = ""
            return httpx.Response(200, json=payload)
        return response

    first_budget = InvocationBudget(1)
    first = make_batch(tmp_path, server, first_budget)
    first.client.client = httpx.AsyncClient(transport=httpx.MockTransport(empty_response))
    result = await first.run([planned()])
    reply = result[planned().key]
    assert isinstance(reply, CallReply)
    assert reply.reply.text == ""
    assert first_budget.committed_usd() == pytest.approx(0.02)
    second_budget = InvocationBudget(0.01)
    second = make_batch(tmp_path, server, second_budget)
    second.client.client = httpx.AsyncClient(transport=httpx.MockTransport(empty_response))
    result = await second.run([planned()])
    reply = result[planned().key]
    assert isinstance(reply, CallReply)
    assert reply.reply.charged_usd == pytest.approx(0.02)
    assert second_budget.committed_usd() == 0
    assert len([request for request in server.requests if request.method == "POST"]) == 1


async def test_batch_rejects_incorrect_prompt_digest_before_journaling(tmp_path: Path) -> None:
    server = FakeBatchServer()
    call = replace(planned(), prompt_sha256="wrong")
    with pytest.raises(ValueError, match="digest"):
        await make_batch(tmp_path, server, InvocationBudget(1)).run([call])
    assert not (tmp_path / "batches.jsonl").exists()
    assert not server.requests
