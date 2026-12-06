"""Exercise both experiments through the command line with local model and batch fakes."""

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from metaculus_bot.backtest import batch_call, cli, report, runner
from metaculus_bot.backtest.batch_call import BatchCoordinator
from metaculus_bot.backtest.experiments import cross_pollination_analysis
from metaculus_bot.backtest.legacy import convert_legacy_run
from metaculus_bot.backtest.manifest import build_manifest, load_manifest, rebuild_question, write_manifest
from metaculus_bot.backtest.model_call import BacktestKeys, CallReply, ModelReply
from metaculus_bot.backtest.run_dir import load_rows, row_key
from metaculus_bot.credit_telemetry import TokenCounts
from tests.backtest.backtest_fakes import FakeBatchServer, first_reply, write_fake_round


@pytest.mark.parametrize(
    ("experiment", "real_fit"),
    [
        ("prompt_trim", False),
        ("cross_pollination", False),
        pytest.param("prompt_trim", True, marks=pytest.mark.backtest_parity),
    ],
)
def test_experiment_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, experiment: str, real_fit: bool
) -> None:
    monkeypatch.setattr(batch_call, "NOT_FOUND_BACKOFF_SECONDS", 0)
    if not real_fit:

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
        monkeypatch.setattr(cross_pollination_analysis, "compare_paired", fake_fit)
    fake = write_fake_round(tmp_path)
    fixture = Path("tests/fixtures/backtest_legacy")
    fixture_manifest = load_manifest(fixture / "cross_pollination_main" / "manifest.json")
    multiple_choice = next(entry for entry in fixture_manifest.questions if entry.question_id == 105)
    performance_rows = json.loads(fake.perf_path.read_text())
    for row in performance_rows:
        if row["question_id"] == 105:
            row.update(
                type=multiple_choice.qtype,
                resolution_raw=multiple_choice.resolution_raw,
                resolution_parsed=multiple_choice.resolution_parsed,
            )
    fake.perf_path.write_text(json.dumps(performance_rows))

    def fetch(post_id, question_id):
        return rebuild_question(multiple_choice) if question_id == 105 else fake.fetch(post_id, question_id)

    def build_fake_manifest(*args, **kwargs):
        return build_manifest(*args, **kwargs, fetch=fetch)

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
    fixture_run = tmp_path / "fixture"
    convert_legacy_run(fixture / "cross_pollination_main", fixture / "prompt_trim_trimmed", fixture_run)
    fixture_rows = {row_key(row): row for row in load_rows(fixture_run / "calls.jsonl")}
    fixture_rows.update(
        {
            replace(key, arm="trimmed_plus_incident_rules_prompt"): row
            for key, row in fixture_rows.items()
            if key.arm == "trimmed_prompt"
        }
    )
    models = ["haiku", "deepseek", "glm"] if experiment == "cross_pollination" else ["haiku"]
    run = tmp_path / "sync"
    write_manifest(manifest, run / "manifest.json")
    monkeypatch.setattr(runner, "load_keys", lambda _: BacktestKeys("fake", "fake"))
    calls = []
    interrupted = True

    async def sync(model, keys, call):
        nonlocal interrupted
        calls.append(call)
        if interrupted:
            interrupted = False
            raise RuntimeError("simulated interruption")
        reply_text = fixture_rows[call.key].reply_text
        assert reply_text is not None
        return CallReply(
            ModelReply(reply_text, TokenCounts(10, 10, 0, 0), 0.001),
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
    common = ["--run-dir", str(run), "--experiment", experiment, "--models", *models]
    assert cli.main(["plan", *common, "--max-draw", "1"]) == 0
    output = json.loads(capsys.readouterr().out)
    if experiment == "prompt_trim":
        assert output["missing_reference_draws"]["production_prompt"] == {"haiku": 2 * len(manifest.questions)}
    assert not calls
    with pytest.raises(RuntimeError, match="simulated interruption"):
        cli.main(["run", *common, "--budget-usd", "10", "--i-accept-spend", "--max-draw", "1"])
    assert calls
    assert {c.key.draw for c in calls} == {1}
    assert cli.main(["run", *common, "--budget-usd", "10", "--i-accept-spend", "--max-draw", "1"]) == 0
    assert all(row.status == "scored" for row in load_rows(run / "calls.jsonl"))
    first = len(calls)
    assert cli.main(["run", *common, "--budget-usd", "10", "--i-accept-spend"]) == 0
    assert all(c.key.draw == 2 for c in calls[first:])
    assert all(row.status == "scored" for row in load_rows(run / "calls.jsonl"))
    assert cli.main(["report", *common]) == 0
    assert (run / "results.json").exists()
    assert (run / "analysis.json").exists()

    batch_dir = tmp_path / "batch"
    batch_manifest = replace(manifest, questions=[entry for entry in manifest.questions if entry.question_id == 101])
    write_manifest(batch_manifest, batch_dir / "manifest.json")
    servers = {label: FakeBatchServer() for label in models}
    for server in servers.values():
        server.byok = True
        server.not_found_lookups = 1
    not_ready = set(models)

    def factory(model, **kwargs):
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
        return await runner.run_experiment(path, options, batch_client_factory=factory, parser_factory=lambda _: None)

    monkeypatch.setattr(cli, "run_experiment", batch_execute)
    assert (
        cli.main(
            [
                "run",
                "--run-dir",
                str(batch_dir),
                "--experiment",
                experiment,
                "--models",
                *models,
                "--budget-usd",
                "10",
                "--i-accept-spend",
                "--batch-api",
            ]
        )
        == 0
    )
    assert all(row.status == "scored" for row in load_rows(batch_dir / "calls.jsonl"))
    assert all(server.batches for server in servers.values())
    assert not not_ready
