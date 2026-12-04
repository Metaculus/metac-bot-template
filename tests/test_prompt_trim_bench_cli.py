from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from metaculus_bot.backtest.batch_call import BatchCoordinator
from metaculus_bot.backtest.manifest import (
    build_contexts,
    build_manifest,
    load_manifest,
    write_manifest,
)
from metaculus_bot.backtest.model_call import first_messages, message_sha256
from metaculus_bot.backtest.models import BENCH_MODELS
from scripts.probes.cross_pollination_bench import cli as cross_pollination_cli
from scripts.probes.cross_pollination_bench import estimate
from scripts.probes.cross_pollination_bench.rows import BenchCallRow, load_rows
from scripts.probes.prompt_trim_bench import cli, report
from tests.backtest.test_backtest_batch_call import FakeBatchServer
from tests.cross_pollination_bench_fakes import FakeBenchModel, first_reply, write_fake_round


def _current_rows(contexts, *, draws=(1, 2), corrupt: int | None = None) -> list[BenchCallRow]:
    rows = []
    for context in contexts:
        digest = message_sha256(first_messages(context.prompt))
        for draw in draws:
            sha = "changed" if context.entry.question_id == corrupt else digest
            qid, qtype = context.entry.question_id, context.entry.qtype
            rows.append(BenchCallRow(qid, qtype, "deepseek", draw, "first", "scored", sha))
            rows.append(BenchCallRow(qid, qtype, "glm", draw, "first", "scored", sha))
            rows.append(BenchCallRow(qid, qtype, "haiku", draw, "first", "scored", "stale-prompt"))
    return rows


def _cross_pollination_dir(tmp_path: Path, **row_options) -> tuple[Path, list[int]]:
    fake = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake.perf_path,
        fake.archive_dir,
        leak_cutoff=date.fromisoformat("2026-09-17"),
        newest_model_release=date.fromisoformat("2026-10-17"),
        event_map=None,
        fetch=fake.fetch,
    )
    run_dir = tmp_path / "cross_pollination"
    run_dir.mkdir()
    write_manifest(manifest, run_dir / "manifest.json")
    contexts = build_contexts(manifest, fake.archive_dir)
    with (run_dir / "calls.jsonl").open("w", encoding="utf-8") as handle:
        for row in _current_rows(contexts, **row_options):
            handle.write(json.dumps(asdict(row)) + "\n")
    return run_dir, [context.entry.question_id for context in contexts]


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> dict[str, FakeBenchModel]:
    models = {label: FakeBenchModel(label) for label in ("deepseek", "glm", "haiku")}
    monkeypatch.setattr(cli, "personal_key_only_environment", lambda: "personal-key")
    monkeypatch.setattr(cli, "split_key_environment", lambda: pytest.fail("no shared-key model was selected"))
    monkeypatch.setattr(cli, "install_role_spend_tracker", lambda: None)

    async def drain() -> None:
        return None

    monkeypatch.setattr(cli, "drain_litellm_callbacks", drain)
    monkeypatch.setattr(cli, "build_parser_llm", lambda slug: MagicMock(model=slug))
    monkeypatch.setattr(cli, "build_bench_model_call", lambda model_spec, keys: models[model_spec.label])
    monkeypatch.setattr(estimate, "count_tokens", lambda model_slug, prompt: 100)
    return models


@pytest.fixture
def fake_model(fake_models: dict[str, FakeBenchModel]) -> FakeBenchModel:
    return fake_models["deepseek"]


class TestCurrentArmCheck:
    def test_a_changed_production_prompt_is_refused(self, tmp_path: Path, fake_model: FakeBenchModel) -> None:
        run_dir, question_ids = _cross_pollination_dir(tmp_path)
        (tmp_path / "corrupt").mkdir()
        corrupt_dir, _ = _cross_pollination_dir(tmp_path / "corrupt", corrupt=question_ids[0])
        assert cli.main(["--cross-pollination-run-dir", str(run_dir), "--dry-run"]) == 0
        with pytest.raises(ValueError, match="prompt changed"):
            cli.main(["--cross-pollination-run-dir", str(corrupt_dir), "--dry-run"])

    def test_a_missing_current_draw_is_refused(self, tmp_path: Path, fake_model: FakeBenchModel) -> None:
        run_dir, _ = _cross_pollination_dir(tmp_path, draws=(1,))
        with pytest.raises(ValueError, match="draw 2"):
            cli.main(["--cross-pollination-run-dir", str(run_dir), "--dry-run"])


def test_current_arm_check_requires_scored_current_calls(tmp_path: Path) -> None:
    cross_dir, question_ids = _cross_pollination_dir(tmp_path)
    manifest = load_manifest(cross_dir / "manifest.json")
    contexts = build_contexts(manifest, Path(manifest.archive_dir))
    rows = [
        replace(row, status="skipped_spend_cap") if row.question_id == question_ids[0] and row.draw == 2 else row
        for row in _current_rows(contexts)
    ]
    with pytest.raises(ValueError, match=f"question {question_ids[0]}: deepseek draw 2 is skipped_spend_cap"):
        cli.verify_current_arm(contexts, rows, ["deepseek"])


class TestSpendGate:
    def test_dry_run_and_bare_invocation_call_nothing(self, tmp_path: Path, fake_model: FakeBenchModel, capsys) -> None:
        run_dir, question_ids = _cross_pollination_dir(tmp_path)
        assert cli.main(["--cross-pollination-run-dir", str(run_dir), "--dry-run"]) == 0
        assert f"{len(question_ids)} calls" in capsys.readouterr().out
        assert cli.main(["--cross-pollination-run-dir", str(run_dir)]) == 2
        assert "Refusing" in capsys.readouterr().out
        assert fake_model.counter == 0

    def test_an_estimate_over_the_cap_aborts(self, tmp_path: Path, fake_model: FakeBenchModel) -> None:
        run_dir, _ = _cross_pollination_dir(tmp_path)
        arguments = ["--cross-pollination-run-dir", str(run_dir), "--i-accept-spend", "--max-spend-usd", "0.000001"]
        assert cli.main(arguments) == 2
        assert fake_model.counter == 0


class TestRun:
    def test_current_arm_writes_two_production_draws_and_resumes_then_trimmed_runs(
        self, tmp_path: Path, fake_model: FakeBenchModel
    ) -> None:
        cross_dir, question_ids = _cross_pollination_dir(tmp_path)
        (cross_dir / "calls.jsonl").unlink()
        base = ["--cross-pollination-run-dir", str(cross_dir), "--current-arm"]
        assert cli.main([*base, "--dry-run"]) == 0
        assert fake_model.counter == 0
        args = [*base, "--i-accept-spend"]
        assert cli.main(args) == 0
        cross_pollination_cli._validate_resume_models(cross_dir, BENCH_MODELS)
        current_manifest = load_manifest(cross_dir / "manifest.json")
        production_context = build_contexts(current_manifest, Path(current_manifest.archive_dir))[0]
        rows = load_rows(cross_dir / "calls.jsonl")
        rows = [row for row in rows if row.question_id == question_ids[0]]
        assert [(row.draw, row.stage, row.prompt_sha256) for row in rows] == [
            (draw, "first", message_sha256(first_messages(production_context.prompt))) for draw in (1, 2)
        ]
        calls_after_first_run = fake_model.counter
        assert cli.main(args) == 0
        assert fake_model.counter == calls_after_first_run
        trimmed_dir = tmp_path / "trimmed"
        assert (
            cli.main(
                [
                    "--cross-pollination-run-dir",
                    str(cross_dir),
                    "--run-dir",
                    str(trimmed_dir),
                    "--i-accept-spend",
                ]
            )
            == 0
        )
        assert len(load_rows(trimmed_dir / "calls.jsonl")) == len(question_ids)

    def test_a_question_subset_needs_current_draws_only_for_those_questions(
        self, tmp_path: Path, fake_model: FakeBenchModel
    ) -> None:
        cross_dir, question_ids = _cross_pollination_dir(tmp_path)
        rows = load_rows(cross_dir / "calls.jsonl")
        (cross_dir / "calls.jsonl").write_text(
            "".join(json.dumps(asdict(row)) + "\n" for row in rows if row.question_id == question_ids[0])
        )
        base = ["--cross-pollination-run-dir", str(cross_dir), "--run-dir", str(tmp_path / "trim_run")]
        assert cli.main([*base, "--questions", str(question_ids[0]), "--i-accept-spend"]) == 0
        with pytest.raises(ValueError, match="no saved deepseek first call"):
            cli.main([*base, "--dry-run"])

    def test_one_question_then_the_rest_resumes(self, tmp_path: Path, fake_model: FakeBenchModel) -> None:
        cross_dir, question_ids = _cross_pollination_dir(tmp_path)
        out_dir = tmp_path / "trim_run"
        base = ["--cross-pollination-run-dir", str(cross_dir), "--run-dir", str(out_dir), "--i-accept-spend"]
        assert cli.main([*base, "--questions", str(question_ids[2])]) == 0
        rows = load_rows(out_dir / "calls.jsonl")
        assert [(row.question_id, row.model, row.draw, row.stage, row.status) for row in rows] == [
            (question_ids[2], "deepseek", 1, "first", "scored")
        ]
        assert (out_dir / "prompts" / f"{question_ids[2]}.txt").read_text().startswith("You will be judged")
        assert cli.main(base) == 0
        rows = load_rows(out_dir / "calls.jsonl")
        assert sorted(row.question_id for row in rows) == sorted(question_ids)
        assert all(row.status == "scored" and row.rung == "block" for row in rows)
        assert fake_model.counter == len(question_ids)
        run_meta = json.loads((out_dir / "run.json").read_text())
        assert run_meta["models"]["deepseek"]["slug"] == "deepseek/deepseek-v4.1-flash-1017"
        assert run_meta["status_counts"] == {"deepseek": {"scored": len(question_ids)}}

    def test_resume_refuses_a_changed_model_configuration(self, tmp_path: Path, fake_model: FakeBenchModel) -> None:
        cross_dir, _ = _cross_pollination_dir(tmp_path)
        out_dir = tmp_path / "trim_run"
        out_dir.mkdir()
        (out_dir / "run.json").write_text(json.dumps({"models": {"deepseek": {"slug": "other/model"}}}))
        with pytest.raises(ValueError, match="model configuration"):
            cli.main(["--cross-pollination-run-dir", str(cross_dir), "--run-dir", str(out_dir), "--i-accept-spend"])


def test_report_mode_scores_both_arms_offline(
    tmp_path: Path, fake_model: FakeBenchModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    cross_dir, question_ids = _cross_pollination_dir(tmp_path)
    out_dir = tmp_path / "trim_run"
    base = ["--cross-pollination-run-dir", str(cross_dir), "--run-dir", str(out_dir)]
    assert cli.main([*base, "--i-accept-spend"]) == 0
    scored_current = [
        asdict(row) | {"score": -0.1, "forecast": row.forecast, "rung": "block"}
        for row in load_rows(out_dir / "calls.jsonl")
    ]
    with (cross_dir / "calls.jsonl").open("w", encoding="utf-8") as handle:
        for draw in (1, 2):
            for row in scored_current:
                handle.write(json.dumps(row | {"draw": draw}) + "\n")
    monkeypatch.setattr(report, "run_analysis", lambda results, **options: None)
    fake_model.counter = 0
    assert cli.main([*base, "--report"]) == 0
    assert fake_model.counter == 0
    results = json.loads((out_dir / "results.json").read_text())
    assert len(results["by_model"]["deepseek"]["paired_rows"]) == len(question_ids)
    assert (out_dir / "SUMMARY.md").exists()


class TestSecondModel:
    def test_adding_a_model_reuses_saved_rows_and_checks_its_current_draws(
        self, tmp_path: Path, fake_models: dict[str, FakeBenchModel]
    ) -> None:
        cross_dir, question_ids = _cross_pollination_dir(tmp_path)
        out_dir = tmp_path / "trim_run"
        base = ["--cross-pollination-run-dir", str(cross_dir), "--run-dir", str(out_dir), "--i-accept-spend"]
        assert cli.main(base) == 0
        assert cli.main([*base, "--models", "deepseek", "glm"]) == 0
        rows = load_rows(out_dir / "calls.jsonl")
        assert sorted({row.model for row in rows}) == ["deepseek", "glm"]
        assert fake_models["deepseek"].counter == len(question_ids)
        assert fake_models["glm"].counter == len(question_ids)
        assert sorted(json.loads((out_dir / "run.json").read_text())["models"]) == ["deepseek", "glm"]
        with pytest.raises(ValueError, match="haiku draw 1"):
            cli.main([*base, "--models", "haiku"])

    def test_current_arm_adds_a_model_to_a_saved_run_and_keeps_earlier_models(
        self, tmp_path: Path, fake_models: dict[str, FakeBenchModel]
    ) -> None:
        cross_dir, question_ids = _cross_pollination_dir(tmp_path)
        (cross_dir / "calls.jsonl").unlink()
        base = ["--cross-pollination-run-dir", str(cross_dir), "--current-arm", "--i-accept-spend"]
        assert cli.main([*base, "--models", "deepseek"]) == 0
        assert cli.main([*base, "--models", "glm"]) == 0
        rows = load_rows(cross_dir / "calls.jsonl")
        assert sorted({(row.model, row.draw) for row in rows}) == [
            ("deepseek", 1),
            ("deepseek", 2),
            ("glm", 1),
            ("glm", 2),
        ]
        assert fake_models["glm"].counter == 2 * len(question_ids)
        assert sorted(json.loads((cross_dir / "run.json").read_text())["prompt_trim_models"]) == ["deepseek", "glm"]

    def test_current_arm_refuses_a_changed_configuration_for_a_saved_model(
        self, tmp_path: Path, fake_models: dict[str, FakeBenchModel]
    ) -> None:
        cross_dir, _ = _cross_pollination_dir(tmp_path)
        (cross_dir / "calls.jsonl").unlink()
        base = ["--cross-pollination-run-dir", str(cross_dir), "--current-arm", "--i-accept-spend"]
        assert cli.main([*base, "--models", "deepseek"]) == 0
        run_meta = json.loads((cross_dir / "run.json").read_text())
        run_meta["prompt_trim_models"]["deepseek"]["slug"] = "other/model"
        (cross_dir / "run.json").write_text(json.dumps(run_meta))
        with pytest.raises(ValueError, match="prompt-trim model configuration"):
            cli.main([*base, "--models", "deepseek", "glm"])

    def test_haiku_routes_through_the_shared_key_split(
        self, tmp_path: Path, fake_models: dict[str, FakeBenchModel], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        keys_built: list[str] = []
        monkeypatch.setattr(cli, "split_key_environment", lambda: keys_built.append("split") or object())
        monkeypatch.setattr(cli, "verify_current_arm", lambda production, rows, labels: None)
        cross_dir, _ = _cross_pollination_dir(tmp_path)
        arguments = [
            "--cross-pollination-run-dir",
            str(cross_dir),
            "--run-dir",
            str(tmp_path / "run"),
            "--i-accept-spend",
        ]
        assert cli.main([*arguments, "--models", "haiku", "--questions", "101"]) == 0
        assert keys_built == ["split"]
        assert fake_models["haiku"].counter == 1


def test_type_weights_flag_parses_supported_positive_weights() -> None:
    args = cli.parse_args(
        [
            "--report",
            "--run-dir",
            "trimmed",
            "--cross-pollination-run-dir",
            "current",
            "--type-weights",
            "binary=2",
            "numeric=1",
        ]
    )
    assert args.type_weights == {"binary": 2.0, "numeric": 1.0}


def test_type_weights_flag_rejects_unknown_and_nonpositive_weights() -> None:
    with pytest.raises(ValueError, match="invalid --type-weights"):
        cli.parse_args(
            ["--report", "--run-dir", "trimmed", "--cross-pollination-run-dir", "current", "--type-weights", "other=1"]
        )


def test_batch_dry_run_reports_discount_and_batch_count(tmp_path: Path, fake_model: FakeBenchModel, capsys) -> None:
    cross_dir, _ = _cross_pollination_dir(tmp_path)
    arguments = ["--cross-pollination-run-dir", str(cross_dir), "--current-arm", "--dry-run"]
    assert cli.main(arguments) == 0
    sync_output = capsys.readouterr().out
    assert cli.main([*arguments, "--batch-api"]) == 0
    batch_output = capsys.readouterr().out
    assert "batches" in batch_output
    assert batch_output != sync_output
    assert fake_model.counter == 0


def test_prompt_trim_refuses_mixing_batch_mode_for_same_model(tmp_path: Path, fake_model: FakeBenchModel) -> None:
    cross_dir, _ = _cross_pollination_dir(tmp_path)
    out_dir = tmp_path / "trim_run"
    arguments = ["--cross-pollination-run-dir", str(cross_dir), "--run-dir", str(out_dir), "--i-accept-spend"]
    assert cli.main(arguments) == 0
    with pytest.raises(ValueError, match="model configuration"):
        cli.main([*arguments, "--batch-api"])


def test_batch_current_and_trimmed_arms_use_real_coordinator_and_score_rows(
    tmp_path: Path, fake_model: FakeBenchModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ScoringBatchServer(FakeBatchServer):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            response = super().__call__(request)
            if request.url.path.endswith("/results") and response.status_code == 200:
                payload = response.json()
                for item in payload["data"]:
                    item["response"]["body"]["choices"][0]["message"]["content"] = first_reply("binary", "fake")
                return httpx.Response(200, json=payload)
            return response

    server = ScoringBatchServer()

    def create_coordinator(*args, **kwargs):
        return BatchCoordinator(
            *args,
            **kwargs,
            client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
            poll_interval=0,
            quiet_period=0.01,
        )

    monkeypatch.setattr(cli, "BatchCoordinator", create_coordinator)
    cross_dir, question_ids = _cross_pollination_dir(tmp_path)
    (cross_dir / "calls.jsonl").unlink()
    base = [
        "--cross-pollination-run-dir",
        str(cross_dir),
        "--questions",
        str(question_ids[0]),
        "--batch-api",
        "--i-accept-spend",
    ]
    assert cli.main([*base, "--current-arm"]) == 0
    current_rows = load_rows(cross_dir / "calls.jsonl")
    assert len(current_rows) == 2
    assert all(row.status == "scored" for row in current_rows)
    assert len(server.batches) == 1
    assert len(next(iter(server.batches.values()))["requests"]) == 2
    cross_pollination_cli._validate_resume_models(cross_dir, BENCH_MODELS, batch_api=True)
    with pytest.raises(ValueError, match="model configuration"):
        cross_pollination_cli._validate_resume_models(cross_dir, BENCH_MODELS, batch_api=False)
    trimmed_dir = tmp_path / "trimmed"
    assert cli.main([*base, "--run-dir", str(trimmed_dir)]) == 0
    trimmed_rows = load_rows(trimmed_dir / "calls.jsonl")
    assert len(trimmed_rows) == 1
    assert trimmed_rows[0].status == "scored"
    assert set(asdict(current_rows[0])) == set(asdict(trimmed_rows[0]))
    assert len(server.batches) == 2


def test_sonnet_can_be_added_to_existing_current_and_trimmed_runs(
    tmp_path: Path, fake_models: dict[str, FakeBenchModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_models["sonnet"] = FakeBenchModel("sonnet")
    monkeypatch.setattr(cli, "split_key_environment", object)
    cross_dir, question_ids = _cross_pollination_dir(tmp_path)
    (cross_dir / "calls.jsonl").unlink()
    current = ["--cross-pollination-run-dir", str(cross_dir), "--current-arm", "--i-accept-spend"]
    assert cli.main(current) == 0
    assert cli.main([*current, "--models", "sonnet"]) == 0
    trimmed = [
        "--cross-pollination-run-dir",
        str(cross_dir),
        "--run-dir",
        str(tmp_path / "trimmed"),
        "--i-accept-spend",
    ]
    assert cli.main(trimmed) == 0
    assert cli.main([*trimmed, "--models", "sonnet"]) == 0
    assert fake_models["sonnet"].counter == 3 * len(question_ids)


def _strip_batch_api_metadata(run_dir: Path) -> None:
    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    for metadata in run["prompt_trim_models"].values():
        del metadata["batch_api"]
    run_path.write_text(json.dumps(run), encoding="utf-8")


def test_a_model_can_be_added_to_runs_saved_before_batch_support(
    tmp_path: Path, fake_models: dict[str, FakeBenchModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_models["sonnet"] = FakeBenchModel("sonnet")
    monkeypatch.setattr(cli, "split_key_environment", object)
    cross_dir, question_ids = _cross_pollination_dir(tmp_path)
    (cross_dir / "calls.jsonl").unlink()
    trimmed_dir = tmp_path / "trimmed"
    current = ["--cross-pollination-run-dir", str(cross_dir), "--current-arm", "--i-accept-spend"]
    trimmed = ["--cross-pollination-run-dir", str(cross_dir), "--run-dir", str(trimmed_dir), "--i-accept-spend"]
    assert cli.main(current) == 0
    assert cli.main(trimmed) == 0
    _strip_batch_api_metadata(cross_dir)
    _strip_batch_api_metadata(trimmed_dir)
    assert cli.main([*current, "--models", "sonnet"]) == 0
    assert cli.main([*trimmed, "--models", "sonnet"]) == 0
    saved = json.loads((trimmed_dir / "run.json").read_text(encoding="utf-8"))["prompt_trim_models"]
    assert {label: metadata["batch_api"] for label, metadata in saved.items()} == dict.fromkeys(saved, False)
    assert fake_models["sonnet"].counter == 3 * len(question_ids)


def test_duplicate_models_are_rejected() -> None:
    with pytest.raises(SystemExit):
        cli.parse_args(["--cross-pollination-run-dir", "run", "--models", "deepseek", "deepseek"])


def test_batch_resume_can_recover_submitted_calls_above_new_cap(
    tmp_path: Path, fake_model: FakeBenchModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    cross_dir, _ = _cross_pollination_dir(tmp_path)
    (cross_dir / "calls.jsonl").unlink()
    (cross_dir / "batches.jsonl").write_text("{}\n")
    invoked = []

    async def fake_run(*args, **kwargs):
        invoked.append(True)
        return 0

    monkeypatch.setattr(cli, "_run", fake_run)
    assert (
        cli.main(
            [
                "--cross-pollination-run-dir",
                str(cross_dir),
                "--current-arm",
                "--batch-api",
                "--i-accept-spend",
                "--max-spend-usd",
                "0.000001",
            ]
        )
        == 0
    )
    assert invoked == [True]
