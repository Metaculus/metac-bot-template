"""Production replay through the offline command line."""

import json
from pathlib import Path

import httpx
import pytest

from metaculus_bot.backtest import batch_call, cli, runner
from metaculus_bot.backtest.batch_call import BatchCoordinator
from metaculus_bot.backtest.experiments.production import PRODUCTION
from metaculus_bot.backtest.manifest import build_manifest, load_manifest, write_manifest
from metaculus_bot.backtest.model_call import BacktestKeys, CallReply, ModelReply
from metaculus_bot.backtest.run_dir import load_rows, row_key
from metaculus_bot.credit_telemetry import TokenCounts
from metaculus_bot.scoring_common import baseline_to_peer_factor, binary_log_score
from tests.backtest.backtest_fakes import FakeBatchServer, first_reply, write_fake_round


def test_production_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    fake = write_fake_round(tmp_path)

    def build_fake_manifest(*args, **kwargs):
        return build_manifest(*args, **kwargs, fetch=fake.fetch)

    monkeypatch.setattr(cli, "build_manifest", build_fake_manifest)
    root = tmp_path / "manifests"
    assert (
        cli.main(
            [
                "manifest",
                "--perf-json",
                str(fake.perf_path),
                "--archive-dir",
                str(fake.archive_dir),
                "--leak-cutoff-date",
                "2026-09-17",
                "--newest-model-release-date",
                "2026-09-01",
                "--out-root",
                str(root),
            ]
        )
        == 0
    )
    manifest = load_manifest(next(root.iterdir()) / "manifest.json")
    manifest.questions = [entry for entry in manifest.questions if entry.qtype == "binary"]
    run = tmp_path / "run"
    write_manifest(manifest, run / "manifest.json")
    monkeypatch.setattr(runner, "load_keys", lambda _: BacktestKeys("fake", "fake"))
    calls = []
    interrupted = True

    async def sync(model, keys, call):
        nonlocal interrupted
        calls.append(call)
        if interrupted and len(calls) == 2:
            interrupted = False
            raise RuntimeError("simulated interruption")
        return CallReply(
            ModelReply(first_reply("binary", "fake"), TokenCounts(10, 10, 0, 0), 0.001),
            {},
            0,
            model.upstream_provider,
            None,
            "start",
            "finish",
        )

    async def execute(path, options):
        return await runner.run_experiment(path, options, sync_call=sync, parser_factory=lambda _: None)

    monkeypatch.setattr(cli, "run_experiment", execute)
    common = ["--run-dir", str(run), "--experiment", "production"]
    assert cli.main(["plan", *common]) == 0
    assert not calls
    capsys.readouterr()
    with pytest.raises(RuntimeError, match="simulated interruption"):
        cli.main(["run", *common, "--budget-usd", "10", "--i-accept-spend"])
    saved = {row_key(row) for row in load_rows(run / "calls.jsonl") if row.status == "scored"}
    assert saved
    first_attempt_count = len(calls)
    assert cli.main(["run", *common, "--budget-usd", "10", "--i-accept-spend"]) == 0
    assert not saved.intersection(call.key for call in calls[first_attempt_count:])
    assert all(row.status == "scored" for row in load_rows(run / "calls.jsonl"))
    assert cli.main(["report", *common]) == 0
    results = json.loads((run / "results.json").read_text())
    ensemble = results["by_model"]["production ensemble"]
    assert ensemble["n"] == len(manifest.questions)
    entry = manifest.questions[0]
    level = next(item for item in ensemble["questions"] if item["question_id"] == entry.question_id)
    assert isinstance(entry.resolution_parsed, bool)
    assert entry.production_spot_peer_score is not None
    published = binary_log_score(entry.production_forecast["prob_yes"], entry.resolution_parsed)
    replayed = binary_log_score(0.4, entry.resolution_parsed)
    assert level["peer_points"] == pytest.approx(
        entry.production_spot_peer_score + baseline_to_peer_factor("binary") * (replayed - published)
    )
    summary = (run / "SUMMARY.md").read_text()
    assert "published forecast" in summary
    assert "Fidelity limits" in summary
    assert "After-release sensitivity" in summary

    batch_dir = tmp_path / "batch"
    write_manifest(manifest, batch_dir / "manifest.json")
    servers = {label: FakeBatchServer() for label in PRODUCTION.default_models}
    for server in servers.values():
        server.byok = True
        server.not_found_lookups = 1
    not_ready = set(servers)
    monkeypatch.setattr(batch_call, "NOT_FOUND_BACKOFF_SECONDS", 0.0)

    def batch_factory(model, **kwargs):
        server = servers[model.label]

        def handle(request):
            if request.url.path.endswith("/results") and model.label in not_ready:
                not_ready.remove(model.label)
                return httpx.Response(409)
            response = server(request)
            if request.url.path.endswith("/results") and response.status_code == 200:
                payload = response.json()
                for row in payload["data"]:
                    row["response"]["body"]["choices"][0]["message"]["content"] = first_reply("binary", "batch")
                return httpx.Response(200, json=payload)
            return response

        return BatchCoordinator(
            model, **kwargs, client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), poll_interval=0
        )

    async def batch_execute(path, options):
        return await runner.run_experiment(
            path, options, batch_client_factory=batch_factory, parser_factory=lambda _: None
        )

    monkeypatch.setattr(cli, "run_experiment", batch_execute)
    assert (
        cli.main(
            [
                "run",
                "--run-dir",
                str(batch_dir),
                "--experiment",
                "production",
                "--batch-api",
                "--budget-usd",
                "10",
                "--i-accept-spend",
            ]
        )
        == 0
    )
    rows = load_rows(batch_dir / "calls.jsonl")
    assert len(rows) == len(manifest.questions) * len(PRODUCTION.default_models)
    assert all(row.status == "scored" for row in rows)
    assert not not_ready
    assert all(len(server.batches) == 1 for server in servers.values())
