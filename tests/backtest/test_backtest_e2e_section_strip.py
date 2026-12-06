"""Exercise section-strip through the offline command line and batch transport."""

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from metaculus_bot.backtest import batch_call, cli, report, runner
from metaculus_bot.backtest.batch_call import BatchCoordinator
from metaculus_bot.backtest.experiments.section_strip import SECTION_SEPARATOR, V1_SECTION_HEADER, V2_SECTION_HEADER
from metaculus_bot.backtest.manifest import build_manifest, write_manifest
from metaculus_bot.backtest.model_call import BacktestKeys, CallReply, ModelReply
from metaculus_bot.backtest.run_dir import load_rows
from metaculus_bot.credit_telemetry import TokenCounts
from tests.backtest.backtest_fakes import FakeBatchServer, first_reply, write_fake_round


def test_section_strip_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(batch_call, "NOT_FOUND_BACKOFF_SECONDS", 0)
    fake = write_fake_round(tmp_path)
    for path in fake.archive_dir.glob("*.json"):
        archive = json.loads(path.read_text())
        archive["research_text"] += f"{SECTION_SEPARATOR}{V1_SECTION_HEADER}\nv1 evidence"
        if path.stem != "105":
            archive["research_text"] += f"{SECTION_SEPARATOR}{V2_SECTION_HEADER}\nv2 evidence"
        path.write_text(json.dumps(archive))

    def build_fake_manifest(*args, **kwargs):
        return build_manifest(*args, **kwargs, fetch=fake.fetch)

    monkeypatch.setattr(cli, "build_manifest", build_fake_manifest)
    root = tmp_path / "manifest_runs"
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
    manifest = cli.load_manifest(next(root.iterdir()) / "manifest.json")
    capsys.readouterr()
    run = tmp_path / "sync"
    write_manifest(manifest, run / "manifest.json")
    monkeypatch.setattr(runner, "load_keys", lambda _: BacktestKeys("fake", "fake"))
    entries = {entry.question_id: entry for entry in manifest.questions}
    calls = []
    interrupted = True

    async def sync(model, keys, call):
        nonlocal interrupted
        calls.append(call)
        if interrupted:
            interrupted = False
            raise RuntimeError("simulated interruption")
        reply = first_reply(entries[call.key.question_id].qtype, "sync")
        return CallReply(
            ModelReply(reply, TokenCounts(10, 10, 0, 0), 0.001), {}, 0, model.upstream_provider, None, "start", "finish"
        )

    async def execute(path, options):
        return await runner.run_experiment(path, options, sync_call=sync, parser_factory=lambda _: None)

    monkeypatch.setattr(cli, "run_experiment", execute)
    common = ["--run-dir", str(run), "--experiment", "section_strip", "--models", "haiku"]
    assert cli.main(["plan", *common]) == 0
    assert not calls
    with pytest.raises(RuntimeError, match="simulated interruption"):
        cli.main(["run", *common, "--budget-usd", "10", "--i-accept-spend"])
    assert cli.main(["run", *common, "--budget-usd", "10", "--i-accept-spend"]) == 0
    rows = load_rows(run / "calls.jsonl")
    assert {row.status for row in rows} == {"scored", "skipped_not_applicable"}
    assert {row.arm for row in rows if row.question_id == 105 and row.status == "skipped_not_applicable"} == {
        "minus_gap_fill_v2",
        "minus_both_gap_fills",
    }
    assert len(rows) == len(manifest.questions) * 12
    before = len(calls)
    assert cli.main(["run", *common, "--budget-usd", "10", "--i-accept-spend"]) == 0
    assert len(calls) == before

    def fake_fit(rows, **kwargs):
        effect = {
            "mean": 0.0,
            "interval_90": [0.0, 0.0],
            "p_above_zero": 0.5,
            "p_gain_above": {"2.0": 0.0},
            "p_loss_above": {"2.0": 0.0},
        }
        fit = {
            "effect": effect,
            "members": {},
            "groups": {},
            "tau_cluster_squared": 0.0,
            "tau_unit_squared": 0.0,
            "variance_within": 0.0,
            "diagnostics": {"divergences": 0, "max_r_hat": 1.0, "min_ess_bulk": 100.0},
        }
        return {
            "normal": fit,
            "student_t": fit,
            "bootstrap": fit,
            "n_units": len(rows),
            "n_clusters": len(rows),
            "group_weights": {},
            "leave_one_cluster_out": [],
            "sample_size": {"required_units": 0, "mean_units_per_cluster": 1.0},
            "fits_disagree": False,
            "influential_units": [],
        }

    monkeypatch.setattr(report, "compare_paired", fake_fit)
    for arm in ("minus_gap_fill_v1", "minus_gap_fill_v2", "minus_both_gap_fills"):
        output = tmp_path / arm
        assert cli.main(["report", *common, "--compare", f"{arm}:full_research", "--report-dir", str(output)]) == 0
        assert (output / "results.json").exists()
        assert (output / "analysis.json").exists()

    batch_dir = tmp_path / "batch"
    write_manifest(replace(manifest, questions=[entries[101]]), batch_dir / "manifest.json")
    server = FakeBatchServer()
    server.byok = True
    server.not_found_lookups = 1
    not_ready = True

    def factory(model, **kwargs):
        def handle(request):
            nonlocal not_ready
            if request.url.path.endswith("/results") and not_ready:
                not_ready = False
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
        return await runner.run_experiment(path, options, batch_client_factory=factory, parser_factory=lambda _: None)

    monkeypatch.setattr(cli, "run_experiment", batch_execute)
    assert (
        cli.main(
            [
                "run",
                "--run-dir",
                str(batch_dir),
                "--experiment",
                "section_strip",
                "--models",
                "haiku",
                "--budget-usd",
                "10",
                "--i-accept-spend",
                "--batch-api",
            ]
        )
        == 0
    )
    assert len(load_rows(batch_dir / "calls.jsonl")) == 12
    assert all(row.status == "scored" for row in load_rows(batch_dir / "calls.jsonl"))
    assert server.batches
    assert not not_ready
