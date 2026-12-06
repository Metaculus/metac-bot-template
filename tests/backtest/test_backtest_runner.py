from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest

from metaculus_bot.backtest import batch_call, runner
from metaculus_bot.backtest.batch_call import BatchCoordinator
from metaculus_bot.backtest.experiment import Arm, ArmRequest, ArmSkip, Experiment
from metaculus_bot.backtest.manifest import build_manifest, write_manifest
from metaculus_bot.backtest.model_call import BacktestKeys, CallReply, ModelReply, first_messages
from metaculus_bot.backtest.models import CHEAP_MODELS
from metaculus_bot.backtest.run_dir import CallRow, append_row, load_rows, read_run_meta, row_key
from metaculus_bot.backtest.runner import arm_rounds
from metaculus_bot.credit_telemetry import TokenCounts
from tests.backtest.backtest_fakes import FakeBatchServer, first_reply, write_fake_round


def request(context, model, draw, parents):
    return ArmRequest([], {})


def test_arm_rounds_orders_by_dependency() -> None:
    first = Arm("first_answer", 2, request)
    second = Arm("second_answer", 2, request, depends_on=("first_answer",))
    assert arm_rounds([second, first]) == [[first], [second]]


def test_arm_rounds_rejects_cycle() -> None:
    first = Arm("first_answer", 2, request, depends_on=("second_answer",))
    second = Arm("second_answer", 2, request, depends_on=("first_answer",))
    with pytest.raises(ValueError, match="cycle"):
        arm_rounds([first, second])


def test_arm_rounds_rejects_parent_with_fewer_draws() -> None:
    first = Arm("first_answer", 1, request)
    second = Arm("second_answer", 2, request, depends_on=("first_answer",))
    with pytest.raises(ValueError, match="draw"):
        arm_rounds([first, second])


@pytest.fixture
def setup_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    fake = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake.perf_path,
        fake.archive_dir,
        leak_cutoff=date(2026, 9, 17),
        newest_model_release=date(2026, 10, 17),
        fetch=fake.fetch,
    )
    manifest.questions = [entry for entry in manifest.questions if entry.qtype == "binary"]
    run_dir = tmp_path / "run"
    write_manifest(manifest, run_dir / "manifest.json")
    calls = []
    behavior = {"empty": False, "charge": 0.001}
    parents_seen = []
    text = {"first": "first prompt"}

    def first(context, model, draw, parents):
        return ArmRequest(first_messages(text["first"]))

    def second(context, model, draw, parents):
        parents_seen.append((context.entry.question_id, draw, dict(parents)))
        return ArmRequest(first_messages("second " + ",".join(row.reply_text or "" for row in parents.values())))

    first_arm = Arm("first_answer", 2, first)
    second_arm = Arm("second_answer", 2, second, depends_on=("first_answer",))
    experiment = Experiment("toy", (first_arm, second_arm), ("haiku", "deepseek"), "mean", (), lambda _inputs: None)
    options = runner.RunOptions(experiment, ("first_answer", "second_answer"), CHEAP_MODELS[:2], None, False, 10, 10, 1)
    monkeypatch.setattr(runner, "load_keys", lambda models: BacktestKeys("fake", "fake"))

    async def sync(model, keys, call):
        calls.append(call)
        tokens = TokenCounts(prompt=10, completion=10, cached=0, reasoning=0)
        reply = ModelReply("" if behavior["empty"] else first_reply("binary", "test"), tokens, behavior["charge"])
        return CallReply(reply, {}, 0, model.upstream_provider, None, "start", "finish")

    async def execute(opts=None):
        return await runner.run_experiment(run_dir, opts or options, sync_call=sync, parser_factory=lambda _: None)

    return locals()


async def test_sync_run_writes_scored_rows_for_every_key(setup_run) -> None:
    assert await setup_run["execute"]() == 0
    rows = load_rows(setup_run["run_dir"] / "calls.jsonl")
    assert len(rows) == len(setup_run["manifest"].questions) * 2 * 2 * 2
    assert all(row.status == "scored" for row in rows)
    meta = read_run_meta(setup_run["run_dir"])
    assert meta["format_version"] == 2
    assert len(meta["invocations"]) == 1
    assert set(meta["arms"]) == {"first_answer", "second_answer"}


async def test_max_draw_then_resume_sends_only_remaining_draws(setup_run) -> None:
    limited = replace(setup_run["options"], max_draw=1)
    assert await setup_run["execute"](limited) == 0
    calls = setup_run["calls"]
    assert {call.key.draw for call in calls} == {1}
    assert {call.key.arm for call in calls} == {"first_answer", "second_answer"}
    first_count = len(calls)
    assert await setup_run["execute"]() == 0
    assert {call.key.draw for call in calls[first_count:]} == {2}
    assert {call.key.arm for call in calls[first_count:]} == {"first_answer", "second_answer"}
    assert len(calls[first_count:]) == first_count


async def test_second_round_reads_parent_rows(setup_run) -> None:
    await setup_run["execute"]()
    for question_id, draw, parents in setup_run["parents_seen"]:
        assert len(parents) == 2
        assert all(
            row.question_id == question_id and row.draw == draw and row.status == "scored" for row in parents.values()
        )


async def test_resume_reuses_replies_and_sends_only_missing(setup_run) -> None:
    await setup_run["execute"]()
    path = setup_run["run_dir"] / "calls.jsonl"
    rows = load_rows(path)
    last = rows.pop()
    path.unlink()
    for row in rows:
        append_row(path, row)
    setup_run["calls"].clear()
    await setup_run["execute"]()
    assert [call.key for call in setup_run["calls"]] == [row_key(last)]


async def test_resume_raises_when_prompt_changed(setup_run) -> None:
    await setup_run["execute"]()
    setup_run["text"]["first"] = "edited prompt"
    setup_run["calls"].clear()
    with pytest.raises(ValueError, match="prompt changed"):
        await setup_run["execute"]()
    assert not setup_run["calls"]


async def test_resume_raises_when_model_metadata_changed(setup_run) -> None:
    await setup_run["execute"]()
    options = replace(setup_run["options"], batch_api=True)
    with pytest.raises(ValueError, match="metadata"):
        await setup_run["execute"](options)


async def test_rejected_batch_leaves_models_free_to_run_sync(setup_run) -> None:
    def rejecting_factory(model, **kwargs):
        transport = httpx.MockTransport(lambda request: httpx.Response(404, json={"error": {"message": "no batch"}}))
        return BatchCoordinator(model, **kwargs, client=httpx.AsyncClient(transport=transport), poll_interval=0)

    batch_options = replace(setup_run["options"], batch_api=True, arm_names=("first_answer",))
    with pytest.raises(batch_call.BatchRejected):
        await runner.run_experiment(
            setup_run["run_dir"], batch_options, batch_client_factory=rejecting_factory, parser_factory=lambda _: None
        )
    assert await setup_run["execute"](replace(setup_run["options"], arm_names=("first_answer",))) == 0
    assert all(row.status == "scored" for row in load_rows(setup_run["run_dir"] / "calls.jsonl"))


class TestBatchTransportSwitch:
    async def test_unknown_submission_blocks_sync(self, setup_run) -> None:
        server = FakeBatchServer()
        server.fail_submit = True

        def factory(model, **kwargs):
            return BatchCoordinator(
                model, **kwargs, client=httpx.AsyncClient(transport=httpx.MockTransport(server)), poll_interval=0
            )

        options = replace(setup_run["options"], batch_api=True, arm_names=("first_answer",))
        with pytest.raises(httpx.ReadError):
            await runner.run_experiment(setup_run["run_dir"], options, batch_client_factory=factory)
        with pytest.raises(batch_call.BatchError, match="unknown outcome"):
            await setup_run["execute"](replace(options, batch_api=False))
        assert not setup_run["calls"]

    async def test_accepted_uncollected_batch_blocks_sync(self, setup_run, monkeypatch) -> None:
        monkeypatch.setattr(batch_call, "LOOKUP_RETRY_BACKOFF_SECONDS", 0.0)
        server = FakeBatchServer()
        server.fail_get = True

        def factory(model, **kwargs):
            return BatchCoordinator(
                model, **kwargs, client=httpx.AsyncClient(transport=httpx.MockTransport(server)), poll_interval=0
            )

        options = replace(setup_run["options"], batch_api=True, arm_names=("first_answer",))
        with pytest.raises(httpx.ReadError):
            await runner.run_experiment(setup_run["run_dir"], options, batch_client_factory=factory)
        with pytest.raises(batch_call.BatchError, match="batch-api"):
            await setup_run["execute"](replace(options, batch_api=False))
        assert not setup_run["calls"]


async def test_reply_received_row_is_rescored_without_a_call(setup_run) -> None:
    await setup_run["execute"]()
    path = setup_run["run_dir"] / "calls.jsonl"
    row = load_rows(path)[0]
    row.status = "reply_received"
    append_row(path, row)
    setup_run["calls"].clear()
    await setup_run["execute"]()
    assert not setup_run["calls"]
    assert next(item for item in load_rows(path) if row_key(item) == row_key(row)).status == "scored"


async def test_run_raises_when_parent_arm_absent(setup_run) -> None:
    options = replace(setup_run["options"], arm_names=("second_answer",))
    with pytest.raises(ValueError, match="parent"):
        await setup_run["execute"](options)
    assert not setup_run["calls"]


async def test_run_raises_when_reference_rows_use_a_different_prompt(setup_run) -> None:
    await setup_run["execute"](replace(setup_run["options"], arm_names=("first_answer",)))
    experiment = replace(setup_run["experiment"], default_comparisons=(("second_answer", "first_answer"),))
    options = replace(setup_run["options"], experiment=experiment, arm_names=("second_answer",))
    setup_run["text"]["first"] = "changed reference"
    setup_run["calls"].clear()
    with pytest.raises(ValueError, match="prompt changed"):
        await setup_run["execute"](options)
    assert not setup_run["calls"]


async def test_saved_reply_cannot_be_replaced_by_skip(setup_run) -> None:
    options = replace(setup_run["options"], arm_names=("first_answer",))
    await setup_run["execute"](options)
    skip_arm = replace(setup_run["first_arm"], build_request=lambda *args: ArmSkip("skipped_not_applicable"))
    experiment = replace(setup_run["experiment"], arms=(skip_arm, setup_run["second_arm"]))
    setup_run["calls"].clear()
    with pytest.raises(ValueError, match="prompt changed"):
        await setup_run["execute"](replace(options, experiment=experiment))
    assert not setup_run["calls"]


async def test_extend_arm_draws_reuses_first_draw(setup_run) -> None:
    first = replace(setup_run["first_arm"], draws=1)
    experiment = replace(setup_run["experiment"], arms=(first,))
    options = replace(setup_run["options"], experiment=experiment, arm_names=("first_answer",))
    await setup_run["execute"](options)
    setup_run["calls"].clear()
    experiment = replace(experiment, arms=(setup_run["first_arm"],))
    assert await setup_run["execute"](replace(options, experiment=experiment)) == 0
    assert setup_run["calls"]
    assert all(call.key.draw == 2 for call in setup_run["calls"])


async def test_run_reports_missing_reference_draws_without_blocking(setup_run, caplog) -> None:
    await setup_run["execute"]()
    path = setup_run["run_dir"] / "calls.jsonl"
    rows = load_rows(path)
    reference = next(row for row in rows if row.arm == "first_answer")
    path.unlink()
    for row in rows:
        missing_reference = row_key(row) == row_key(reference)
        dependent = (
            row.arm == "second_answer" and row.question_id == reference.question_id and row.draw == reference.draw
        )
        if not missing_reference and not dependent:
            append_row(path, row)
    experiment = replace(setup_run["experiment"], default_comparisons=(("second_answer", "first_answer"),))
    options = replace(setup_run["options"], experiment=experiment, arm_names=("second_answer",))
    assert await setup_run["execute"](options) == 0
    assert "missing reference" in caplog.text.lower()


async def test_run_aborts_before_first_call_when_estimate_exceeds_budget(setup_run) -> None:
    options = replace(setup_run["options"], budget_usd=0.000000001)
    assert await setup_run["execute"](options) == 1
    assert not setup_run["calls"]


async def test_empty_reply_is_failed_call_and_retried(setup_run) -> None:
    options = replace(setup_run["options"], arm_names=("first_answer",))
    setup_run["behavior"]["empty"] = True
    await setup_run["execute"](options)
    assert all(row.status == "api_error" for row in load_rows(setup_run["run_dir"] / "calls.jsonl"))
    setup_run["behavior"]["empty"] = False
    setup_run["calls"].clear()
    await setup_run["execute"](options)
    assert setup_run["calls"]
    assert all(row.status == "scored" for row in load_rows(setup_run["run_dir"] / "calls.jsonl"))


async def test_sync_run_stops_at_budget(setup_run) -> None:
    setup_run["behavior"]["charge"] = 1.0
    options = replace(setup_run["options"], budget_usd=0.1, arm_names=("first_answer",))
    assert await setup_run["execute"](options) == 1
    rows = load_rows(setup_run["run_dir"] / "calls.jsonl")
    assert len(setup_run["calls"]) == 1
    assert any(row.status == "skipped_spend_cap" for row in rows)


async def test_dependent_arm_skips_when_own_parent_unscored(setup_run) -> None:
    setup_run["behavior"]["empty"] = True
    await setup_run["execute"]()
    rows = load_rows(setup_run["run_dir"] / "calls.jsonl")
    assert all(row.status == "skipped_parent_unscored" for row in rows if row.arm == "second_answer")
    assert all(call.key.arm == "first_answer" for call in setup_run["calls"])


async def test_resume_retries_api_error_parent_unless_frozen(setup_run) -> None:
    options = replace(setup_run["options"], arm_names=("first_answer",))
    setup_run["behavior"]["empty"] = True
    await setup_run["execute"](options)
    setup_run["behavior"]["empty"] = False
    setup_run["calls"].clear()
    await setup_run["execute"](options)
    assert setup_run["calls"]


async def test_resume_keeps_frozen_parent_when_dependent_was_sent(setup_run) -> None:
    first_only = replace(setup_run["options"], arm_names=("first_answer",))
    await setup_run["execute"](first_only)
    path = setup_run["run_dir"] / "calls.jsonl"
    row = next(row for row in load_rows(path) if row.arm == "first_answer")
    row.status, row.reply_text = "api_error", None
    append_row(path, row)
    second_only = replace(setup_run["options"], arm_names=("second_answer",))
    await setup_run["execute"](second_only)
    setup_run["calls"].clear()
    await setup_run["execute"]()
    assert row_key(row) not in [call.key for call in setup_run["calls"]]


async def test_annotate_reply_lands_in_row_extra(setup_run) -> None:
    first = replace(setup_run["first_arm"], annotate_reply=lambda text: {"label": "annotated"})
    experiment = replace(setup_run["experiment"], arms=(first, setup_run["second_arm"]))
    options = replace(setup_run["options"], experiment=experiment, arm_names=("first_answer",))
    await setup_run["execute"](options)
    assert all(row.extra["label"] == "annotated" for row in load_rows(setup_run["run_dir"] / "calls.jsonl"))


async def test_dependent_arm_participants_are_frozen(setup_run) -> None:
    await setup_run["execute"]()
    options = replace(setup_run["options"], models=CHEAP_MODELS, arm_names=("first_answer",))
    await setup_run["execute"](options)
    setup_run["calls"].clear()
    options = replace(setup_run["options"], arm_names=("second_answer",))
    await setup_run["execute"](options)
    assert not setup_run["calls"]
    options = replace(options, models=CHEAP_MODELS)
    with pytest.raises(ValueError, match="participants"):
        await setup_run["execute"](options)


async def test_batch_run_groups_one_batch_per_model_per_round(setup_run) -> None:

    servers = {model.label: FakeBatchServer() for model in setup_run["options"].models}

    def factory(model, **kwargs):
        server = servers[model.label]

        def handle(request):
            response = server(request)
            if request.url.path.endswith("/results"):
                payload = response.json()
                for row in payload["data"]:
                    row["response"]["body"]["choices"][0]["message"]["content"] = first_reply("binary", "batch")
                return httpx.Response(200, json=payload)
            return response

        return BatchCoordinator(
            model, **kwargs, client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), poll_interval=0
        )

    options = replace(setup_run["options"], batch_api=True)
    result = await runner.run_experiment(
        setup_run["run_dir"], options, batch_client_factory=factory, parser_factory=lambda _: None
    )
    assert result == 0
    assert all(len(server.batches) == 2 for server in servers.values())
    assert all(row.status == "scored" for row in load_rows(setup_run["run_dir"] / "calls.jsonl"))


async def test_account_refusal_stops_all_models(setup_run) -> None:

    requests = []

    async def refused(model, keys, call):
        requests.append(call)
        response = httpx.Response(401, request=httpx.Request("POST", "https://example.test"))
        raise openai.AuthenticationError("denied", response=response, body=None)

    options = replace(setup_run["options"], arm_names=("first_answer",))
    result = await runner.run_experiment(
        setup_run["run_dir"], options, sync_call=refused, parser_factory=lambda _: None
    )
    assert result == 1
    assert len(requests) == 1
    assert any(row.status == "skipped_spend_cap" for row in load_rows(setup_run["run_dir"] / "calls.jsonl"))


@pytest.mark.parametrize("failure", ["empty", "http_error"])
async def test_batch_empty_reply_is_failed_and_retried(setup_run, failure) -> None:
    server = FakeBatchServer()

    def factory(model, **kwargs):
        def handle(request):
            response = server(request)
            if request.url.path.endswith("/results"):
                payload = response.json()
                batch_id = request.url.path.split("/")[-2]
                content = "" if batch_id == "0" and failure == "empty" else first_reply("binary", "retried")
                for row in payload["data"]:
                    if (
                        batch_id == "0"
                        and failure == "http_error"
                        and row["custom_id"] == server.batches["0"]["requests"][0]["custom_id"]
                    ):
                        row["response"] = {"status_code": 500, "body": {"error": "failed"}}
                    else:
                        row["response"]["body"]["choices"][0]["message"]["content"] = content
                return httpx.Response(200, json=payload)
            return response

        return BatchCoordinator(
            model, **kwargs, client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), poll_interval=0
        )

    options = replace(setup_run["options"], batch_api=True, arm_names=("first_answer",), models=CHEAP_MODELS[:1])
    run = setup_run["run_dir"]
    await runner.run_experiment(run, options, batch_client_factory=factory, parser_factory=lambda _: None)
    assert any(row.status == "api_error" for row in load_rows(run / "calls.jsonl"))
    await runner.run_experiment(run, options, batch_client_factory=factory, parser_factory=lambda _: None)
    assert len(server.batches) == 2
    assert all(row.status == "scored" for row in load_rows(run / "calls.jsonl"))
    await runner.run_experiment(run, options, batch_client_factory=factory, parser_factory=lambda _: None)
    assert len(server.batches) == 2


async def test_retry_submitted_after_empty_reply_is_recovered_after_crash(setup_run, monkeypatch) -> None:
    monkeypatch.setattr(batch_call, "LOOKUP_RETRY_BACKOFF_SECONDS", 0.0)
    server = FakeBatchServer()

    def factory(model, **kwargs):
        def handle(request):
            response = server(request)
            if request.url.path.endswith("/results"):
                payload = response.json()
                batch_id = request.url.path.split("/")[-2]
                content = "" if batch_id == "0" else first_reply("binary", "recovered")
                for row in payload["data"]:
                    row["response"]["body"]["choices"][0]["message"]["content"] = content
                return httpx.Response(200, json=payload)
            return response

        return BatchCoordinator(
            model, **kwargs, client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), poll_interval=0
        )

    options = replace(setup_run["options"], batch_api=True, arm_names=("first_answer",), models=CHEAP_MODELS[:1])
    run_dir = setup_run["run_dir"]
    await runner.run_experiment(run_dir, options, batch_client_factory=factory, parser_factory=lambda _: None)
    server.fail_get = True
    with pytest.raises(httpx.ReadError):
        await runner.run_experiment(run_dir, options, batch_client_factory=factory, parser_factory=lambda _: None)
    assert len(server.batches) == 2
    server.fail_get = False
    await runner.run_experiment(run_dir, options, batch_client_factory=factory, parser_factory=lambda _: None)
    assert len(server.batches) == 2
    assert all(row.status == "scored" for row in load_rows(run_dir / "calls.jsonl"))


async def test_saved_scored_empty_reply_is_retried(setup_run) -> None:
    options = replace(setup_run["options"], arm_names=("first_answer",))
    await setup_run["execute"](options)
    path = setup_run["run_dir"] / "calls.jsonl"
    row = load_rows(path)[0]
    row.reply_text = ""
    append_row(path, row)
    setup_run["calls"].clear()
    await setup_run["execute"](options)
    assert [call.key for call in setup_run["calls"]] == [row_key(row)]


async def test_run_metadata_reports_cumulative_spend_and_counts(setup_run) -> None:
    await setup_run["execute"]()
    run_dir = setup_run["run_dir"]
    rows = load_rows(run_dir / "calls.jsonl")
    metadata = read_run_meta(run_dir)
    assert metadata["spend"]["forecaster_usd"]["haiku"] == pytest.approx(
        sum(row.cost_usd or 0 for row in rows if row.model == "haiku")
    )
    assert metadata["status_counts"]["haiku"]["scored"] == len([row for row in rows if row.model == "haiku"])
    assert metadata["rung_counts"]["haiku"]["block"] == len([row for row in rows if row.model == "haiku"])
    await setup_run["execute"]()
    assert len(read_run_meta(run_dir)["invocations"]) == 2


async def test_selected_questions_leave_other_saved_replies_alone(setup_run) -> None:
    await setup_run["execute"]()
    path = setup_run["run_dir"] / "calls.jsonl"
    rows = load_rows(path)
    excluded = rows[-1]
    excluded.status = "reply_received"
    append_row(path, excluded)
    included_id = next(row.question_id for row in rows if row.question_id != excluded.question_id)
    options = replace(setup_run["options"], question_ids=(included_id,))
    setup_run["calls"].clear()
    await setup_run["execute"](options)
    assert not setup_run["calls"]
    latest = next(row for row in load_rows(path) if row_key(row) == row_key(excluded))
    assert latest.status == "reply_received"


async def test_unresolved_other_model_intent_stops_before_any_batch(setup_run) -> None:
    run_dir = setup_run["run_dir"]
    journal = {
        "event": "intent",
        "intent_id": "unresolved",
        "model_label": "haiku",
        "custom_ids": ["old"],
        "calls": [
            {
                "key": {"question_id": 1, "arm": "first_answer", "model": "haiku", "draw": 1},
                "prompt_sha256": "digest",
                "custom_id": "old",
            }
        ],
        "estimate": 1,
    }
    (run_dir / "batches.jsonl").write_text(json.dumps(journal) + "\n")
    options = replace(setup_run["options"], batch_api=True, arm_names=("first_answer",), models=CHEAP_MODELS[1:2])
    with pytest.raises(batch_call.BatchError, match="unknown outcome"):
        await setup_run["execute"](options)
    assert not setup_run["calls"]


async def test_rendered_prompt_is_saved(setup_run) -> None:
    options = replace(setup_run["options"], arm_names=("first_answer",))
    await setup_run["execute"](options)
    question_id = setup_run["manifest"].questions[0].question_id
    prompt = setup_run["run_dir"] / "prompts" / "first_answer" / f"{question_id}.txt"
    assert prompt.is_file()
    assert prompt.read_text().strip()
    first_saved_row = next(
        row
        for row in load_rows(setup_run["run_dir"] / "calls.jsonl")
        if row.question_id == question_id and row.arm == "first_answer"
    )
    prompt.unlink()
    setup_run["calls"].clear()
    await setup_run["execute"](options)
    assert prompt.is_file()
    assert prompt.read_text().strip()
    resumed_row = next(
        row
        for row in load_rows(setup_run["run_dir"] / "calls.jsonl")
        if row.question_id == question_id and row.arm == "first_answer"
    )
    assert first_saved_row.prompt_sha256
    assert resumed_row.prompt_sha256
    assert not setup_run["calls"]


async def test_reference_skip_rejects_saved_reply_before_treatment(setup_run) -> None:
    await setup_run["execute"](replace(setup_run["options"], arm_names=("first_answer",)))
    first = replace(setup_run["first_arm"], build_request=lambda *args: ArmSkip("skipped_not_applicable"))
    experiment = replace(
        setup_run["experiment"],
        arms=(first, setup_run["second_arm"]),
        default_comparisons=(("second_answer", "first_answer"),),
    )
    setup_run["calls"].clear()
    with pytest.raises(ValueError, match="reference prompt changed"):
        await setup_run["execute"](replace(setup_run["options"], experiment=experiment, arm_names=("second_answer",)))
    assert not setup_run["calls"]


async def test_inflight_sync_estimates_are_reserved(setup_run, monkeypatch) -> None:
    entered = 0
    release = asyncio.Event()
    started = asyncio.Event()

    async def slow(model, keys, call):
        nonlocal entered
        entered += 1
        started.set()
        await release.wait()
        tokens = TokenCounts(prompt=10, completion=10, cached=0, reasoning=0)
        return CallReply(ModelReply(first_reply("binary", "test"), tokens, 0.001), {}, 0, None, "id", "start", "end")

    options = replace(setup_run["options"], arm_names=("first_answer",), question_concurrency=20)
    monkeypatch.setattr(
        runner.estimate, "estimate_plan", lambda *args, **kwargs: type("Estimate", (), {"uncached_usd": 0})()
    )
    monkeypatch.setattr(runner, "count_tokens", lambda *args: 100000)
    task = asyncio.create_task(
        runner.run_experiment(
            setup_run["run_dir"], replace(options, budget_usd=0.035), sync_call=slow, parser_factory=lambda _: None
        )
    )
    await started.wait()
    await asyncio.sleep(0)
    release.set()
    await task
    assert entered < len(setup_run["manifest"].questions) * 4


async def test_unpriced_reply_is_kept_and_stops_new_calls(setup_run) -> None:
    sent = []

    async def unpriced(model, keys, call):
        sent.append(call)
        tokens = TokenCounts(prompt=10, completion=10, cached=0, reasoning=0)
        return CallReply(
            ModelReply(first_reply("binary", "test"), tokens, None),
            {"is_byok": True},
            0,
            None,
            "paid-id",
            "start",
            "end",
            pricing_error="missing upstream cost",
        )

    options = replace(
        setup_run["options"],
        arm_names=("first_answer",),
        models=CHEAP_MODELS[:1],
        question_ids=(setup_run["manifest"].questions[0].question_id,),
    )
    run_dir = setup_run["run_dir"]
    assert await runner.run_experiment(run_dir, options, sync_call=unpriced, parser_factory=lambda _: None) == 1
    row = load_rows(run_dir / "calls.jsonl")[0]
    assert row.status == "pricing_error"
    assert row.response_id == "paid-id"
    assert row.reply_text
    assert row.usage == {"is_byok": True}
    sent.clear()
    await runner.run_experiment(run_dir, options, sync_call=unpriced, parser_factory=lambda _: None)
    assert not any(call.key == row_key(row) for call in sent)


async def test_failed_parent_frozen_by_other_model_dependent_across_experiments(setup_run) -> None:
    await setup_run["execute"]()
    path = setup_run["run_dir"] / "calls.jsonl"
    parent = next(row for row in load_rows(path) if row.arm == "first_answer" and row.model == "haiku")
    parent.status, parent.reply_text = "api_error", None
    append_row(path, parent)
    experiment = replace(setup_run["experiment"], arms=(setup_run["first_arm"],))
    options = replace(setup_run["options"], experiment=experiment, arm_names=("first_answer",))
    setup_run["calls"].clear()
    await setup_run["execute"](options)
    assert row_key(parent) not in [call.key for call in setup_run["calls"]]


async def test_recovered_batch_is_durable_before_new_budget_refusal(setup_run, monkeypatch) -> None:
    server = FakeBatchServer()
    monkeypatch.setattr(batch_call, "LOOKUP_RETRY_BACKOFF_SECONDS", 0.0)

    def factory(model, **kwargs):
        def handle(request):
            response = server(request)
            if request.url.path.endswith("/results"):
                payload = response.json()
                for row in payload["data"]:
                    row["response"]["body"]["choices"][0]["message"]["content"] = first_reply("binary", "batch")
                return httpx.Response(200, json=payload)
            return response

        return BatchCoordinator(
            model, **kwargs, client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), poll_interval=0
        )

    first = replace(setup_run["first_arm"], draws=1)
    experiment = replace(setup_run["experiment"], arms=(first,))
    question_id = setup_run["manifest"].questions[0].question_id
    options = replace(
        setup_run["options"],
        experiment=experiment,
        arm_names=("first_answer",),
        models=CHEAP_MODELS[:1],
        batch_api=True,
        question_ids=(question_id,),
    )
    server.fail_get = True
    with pytest.raises(httpx.ReadError):
        await runner.run_experiment(
            setup_run["run_dir"], options, batch_client_factory=factory, parser_factory=lambda _: None
        )
    server.fail_get = False
    result = await runner.run_experiment(
        setup_run["run_dir"],
        replace(options, question_ids=None, budget_usd=0),
        batch_client_factory=factory,
        parser_factory=lambda _: None,
    )
    assert result == 1
    rows = load_rows(setup_run["run_dir"] / "calls.jsonl")
    recovered = next(row for row in rows if row.question_id == question_id)
    assert recovered.status == "scored"
    assert recovered.cost_usd == pytest.approx(0.02)
    assert all(row.status == "skipped_spend_cap" for row in rows if row.question_id != question_id)
    meta = read_run_meta(setup_run["run_dir"])
    assert meta["spend"]["forecaster_usd"]["haiku"] == pytest.approx(0.02)
    assert meta["invocations"][-1]["spent_usd"] == 0
    assert len([request for request in server.requests if request.method == "POST"]) == 1


async def test_journaled_dependent_freezes_failed_peer_parent(setup_run) -> None:
    options = replace(setup_run["options"], arm_names=("first_answer",))
    await setup_run["execute"](options)
    run_dir = setup_run["run_dir"]
    meta = read_run_meta(run_dir)
    meta["arms"]["second_answer"] = {"depends_on": ["first_answer"], "models": {}}
    (run_dir / "run.json").write_text(json.dumps(meta))
    path = run_dir / "calls.jsonl"
    parent = next(row for row in load_rows(path) if row.model == "haiku")
    parent.status, parent.reply_text = "api_error", None
    append_row(path, parent)
    record = {
        "event": "accepted",
        "intent_id": "test",
        "batch_id": "test-batch",
        "model_label": "deepseek",
        "custom_ids": ["id"],
        "calls": [
            {
                "key": {
                    "question_id": parent.question_id,
                    "arm": "second_answer",
                    "model": "deepseek",
                    "draw": parent.draw,
                },
                "prompt_sha256": "digest",
                "custom_id": "id",
            }
        ],
        "estimate": 0.1,
    }
    (run_dir / "batches.jsonl").write_text(json.dumps(record) + "\n")
    experiment = replace(setup_run["experiment"], arms=(setup_run["first_arm"],))
    setup_run["calls"].clear()
    await setup_run["execute"](replace(options, experiment=experiment))
    assert row_key(parent) not in [call.key for call in setup_run["calls"]]


async def test_edited_recovered_prompt_stops_before_any_other_model_posts(setup_run, monkeypatch) -> None:
    server = FakeBatchServer()
    monkeypatch.setattr(batch_call, "LOOKUP_RETRY_BACKOFF_SECONDS", 0.0)

    def factory(model, **kwargs):
        return BatchCoordinator(
            model, **kwargs, client=httpx.AsyncClient(transport=httpx.MockTransport(server)), poll_interval=0
        )

    first = replace(setup_run["first_arm"], draws=1)
    experiment = replace(setup_run["experiment"], arms=(first,))
    options = replace(
        setup_run["options"],
        experiment=experiment,
        arm_names=("first_answer",),
        models=CHEAP_MODELS[1:2],
        batch_api=True,
    )
    server.fail_get = True
    with pytest.raises(httpx.ReadError):
        await runner.run_experiment(
            setup_run["run_dir"], options, batch_client_factory=factory, parser_factory=lambda _: None
        )
    server.fail_get = False
    setup_run["text"]["first"] = "edited"
    with pytest.raises(ValueError, match="prompt changed"):
        await runner.run_experiment(
            setup_run["run_dir"],
            replace(options, models=CHEAP_MODELS[:2]),
            batch_client_factory=factory,
            parser_factory=lambda _: None,
        )
    assert len([request for request in server.requests if request.method == "POST"]) == 1


async def test_missing_parent_is_frozen_after_peer_dependent_call(setup_run) -> None:
    await setup_run["execute"]()
    path = setup_run["run_dir"] / "calls.jsonl"
    rows = load_rows(path)
    parent = next(row for row in rows if row.arm == "first_answer" and row.model == "haiku")
    path.unlink()
    for row in rows:
        if row_key(row) != row_key(parent):
            append_row(path, row)
    experiment = replace(setup_run["experiment"], arms=(setup_run["first_arm"],))
    setup_run["calls"].clear()
    await setup_run["execute"](replace(setup_run["options"], experiment=experiment, arm_names=("first_answer",)))
    assert row_key(parent) not in [call.key for call in setup_run["calls"]]


async def test_frozen_missing_parent_recovers_paid_batch_without_changing_inputs(setup_run, monkeypatch) -> None:
    server = FakeBatchServer()
    monkeypatch.setattr(batch_call, "LOOKUP_RETRY_BACKOFF_SECONDS", 0.0)

    def factory(model, **kwargs):
        return BatchCoordinator(
            model, **kwargs, client=httpx.AsyncClient(transport=httpx.MockTransport(server)), poll_interval=0
        )

    first = replace(setup_run["first_arm"], draws=1)
    experiment = replace(setup_run["experiment"], arms=(first,))
    question_id = setup_run["manifest"].questions[0].question_id
    options = replace(
        setup_run["options"],
        experiment=experiment,
        arm_names=("first_answer",),
        models=CHEAP_MODELS[:1],
        batch_api=True,
        question_ids=(question_id,),
    )
    run_dir = setup_run["run_dir"]
    server.fail_get = True
    with pytest.raises(httpx.ReadError):
        await runner.run_experiment(run_dir, options, batch_client_factory=factory, parser_factory=lambda _: None)
    meta = read_run_meta(run_dir)
    meta["arms"]["second_answer"] = {"depends_on": ["first_answer"], "models": {}}
    (run_dir / "run.json").write_text(json.dumps(meta))
    append_row(
        run_dir / "calls.jsonl", CallRow(question_id, "binary", "second_answer", "deepseek", 1, "api_error", "digest")
    )
    server.fail_get = False
    result = await runner.run_experiment(
        run_dir, replace(options, budget_usd=0), batch_client_factory=factory, parser_factory=lambda _: None
    )
    assert result == 1
    parent = next(row for row in load_rows(run_dir / "calls.jsonl") if row.arm == "first_answer")
    assert parent.status == "frozen_parent_reply"
    assert parent.reply_text == "xpoll-101-haiku"
    assert parent.cost_usd == pytest.approx(0.02)
    meta = read_run_meta(run_dir)
    assert meta["spend"]["forecaster_usd"]["haiku"] == pytest.approx(0.02)
    assert meta["invocations"][-1]["spent_usd"] == 0
    assert len([request for request in server.requests if request.method == "POST"]) == 1
