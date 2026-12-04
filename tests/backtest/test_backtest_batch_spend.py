from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from metaculus_bot.backtest.batch_call import BatchBudget, BatchCoordinator
from metaculus_bot.backtest.manifest import QuestionContext, build_contexts, build_manifest
from metaculus_bot.backtest.model_call import SpendMeter
from metaculus_bot.backtest.models import BenchModel, model_by_label
from scripts.probes.cross_pollination_bench.rows import (
    BenchCallRow,
    CallKey,
    append_row,
    load_rows,
    saved_replies,
)
from scripts.probes.cross_pollination_bench.schedule import RunConfig, run_question
from tests.cross_pollination_bench_fakes import write_fake_round


class EmptyBilledBatchServer:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.batch_requests: dict[str, dict[str, Any]] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "POST":
            batch_id = "billed-empty-reply"
            self.batch_requests[batch_id] = json.loads(request.content)
            return httpx.Response(202, json={"id": batch_id, "status": "validating"})

        if request.url.path.endswith("/results"):
            batch_id = request.url.path.split("/")[-2]
            rows = [
                {
                    "custom_id": item["custom_id"],
                    "error": None,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "id": item["custom_id"],
                            "choices": [{"message": {"content": ""}}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 0, "cost": 0.06},
                        },
                    },
                }
                for item in self.batch_requests[batch_id]["requests"]
            ]
            return httpx.Response(200, json={"data": rows, "has_more": False, "next_cursor": None})

        batch_id = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(
            200,
            json={
                "id": batch_id,
                "status": "completed",
                "created_at": 1,
                "finalized_at": 2,
                "usage": {"cost": 0.06},
            },
        )


def make_coordinator(
    run_dir: Path, model: BenchModel, meter: SpendMeter, server: EmptyBilledBatchServer
) -> BatchCoordinator:
    return BatchCoordinator(
        model,
        api_key="fake",
        meter=meter,
        run_dir=run_dir,
        output_tokens=100,
        budget=BatchBudget(meter),
        client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
        poll_interval=0,
        quiet_period=0,
    )


async def run_empty_reply(
    *,
    context: QuestionContext,
    model: BenchModel,
    coordinator: BatchCoordinator,
    meter: SpendMeter,
    calls_path: Path,
    saved_rows: Mapping[CallKey, BenchCallRow],
) -> list[BenchCallRow]:
    return await run_question(
        context,
        models=[model],
        calls={model.label: coordinator.call},
        parsers={},
        saved=saved_rows,
        meter=meter,
        config=RunConfig(draws=1, variants=(), peer_order_seed=0, full_answers_first=False, batch_api=True),
        on_row=lambda row: append_row(calls_path, row),
    )


async def test_resuming_a_saved_billed_empty_batch_reply_does_not_charge_it_twice(tmp_path: Path) -> None:
    fake_round = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake_round.perf_path,
        fake_round.archive_dir,
        leak_cutoff=date.fromisoformat("2026-09-17"),
        newest_model_release=date.fromisoformat("2026-10-17"),
        event_map=None,
        fetch=fake_round.fetch,
    )
    context = next(
        context for context in build_contexts(manifest, fake_round.archive_dir) if context.entry.question_id == 101
    )
    model = model_by_label("haiku")
    run_dir = tmp_path / "run"
    calls_path = run_dir / "calls.jsonl"
    server = EmptyBilledBatchServer()

    first_meter = SpendMeter(cap_usd=0.10)
    first_coordinator = make_coordinator(run_dir, model, first_meter, server)
    first_rows = await run_empty_reply(
        context=context,
        model=model,
        coordinator=first_coordinator,
        meter=first_meter,
        calls_path=calls_path,
        saved_rows={},
    )

    assert len(first_rows) == 1
    assert (first_rows[0].status, first_rows[0].reply_text, first_rows[0].cost_usd) == ("api_error", "", 0.06)
    assert first_meter.forecaster_usd == pytest.approx(0.06)
    saved_row = load_rows(calls_path)[0]
    assert (saved_row.status, saved_row.reply_text, saved_row.cost_usd) == ("api_error", "", 0.06)

    prior_cost = sum(row.cost_usd or 0.0 for row in load_rows(calls_path))
    assert prior_cost == pytest.approx(0.06)
    resumed_meter = SpendMeter(cap_usd=0.10, prior_usd=prior_cost)
    measured_before_replay = resumed_meter.measured_usd
    resumed_coordinator = make_coordinator(run_dir, model, resumed_meter, server)
    resumed_rows = await run_empty_reply(
        context=context,
        model=model,
        coordinator=resumed_coordinator,
        meter=resumed_meter,
        calls_path=calls_path,
        saved_rows=saved_replies(load_rows(calls_path)),
    )

    assert len(resumed_rows) == 1
    assert (resumed_rows[0].status, resumed_rows[0].reply_text, resumed_rows[0].cost_usd) == (
        "api_error",
        "",
        0.06,
    )
    assert resumed_meter.forecaster_usd == 0
    assert resumed_meter.measured_usd == pytest.approx(measured_before_replay)
    assert len([request for request in server.requests if request.method == "POST"]) == 1
    journal = [json.loads(line) for line in (run_dir / "batches.jsonl").read_text().splitlines()]
    assert len([record for record in journal if "estimate" in record and "batch_id" in record]) == 1
