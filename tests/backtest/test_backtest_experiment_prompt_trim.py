import json
from pathlib import Path

from metaculus_bot.backtest import cli, runner
from metaculus_bot.backtest.experiment import ArmRequest
from metaculus_bot.backtest.experiments.prompt_trim import PROMPT_TRIM
from metaculus_bot.backtest.legacy import convert_legacy_run
from metaculus_bot.backtest.manifest import build_contexts, load_manifest
from metaculus_bot.backtest.model_call import BacktestKeys, message_sha256
from metaculus_bot.backtest.models import model_by_label

FIXTURE = Path("tests/fixtures/backtest_legacy")


def test_prompt_requests_match_legacy_digests() -> None:
    source = FIXTURE / "cross_pollination_main"
    manifest = load_manifest(source / "manifest.json")
    contexts = build_contexts(manifest, Path(manifest.archive_dir))
    for arm, directory in zip(PROMPT_TRIM.arms, (source, FIXTURE / "prompt_trim_trimmed"), strict=True):
        rows = [json.loads(line) for line in (directory / "calls.jsonl").read_text().splitlines()]
        for context in contexts:
            request = runner._request(context, arm, model_by_label("haiku"), 1, parents={})
            assert isinstance(request, ArmRequest)
            saved = next(
                row for row in rows if row["question_id"] == context.entry.question_id and row["stage"] == "first"
            )
            assert message_sha256(request.messages) == saved["prompt_sha256"]


def test_resume_into_converted_directory_sends_only_new_arm(tmp_path, monkeypatch) -> None:
    out = tmp_path / "converted"
    convert_legacy_run(FIXTURE / "cross_pollination_main", FIXTURE / "prompt_trim_trimmed", out)
    monkeypatch.setattr(runner, "load_keys", lambda _: BacktestKeys("unused", "unused"))
    calls = []

    async def call(*args):
        calls.append(args)
        raise AssertionError("a saved draw must not be sent again")

    async def execute(path, options):
        return await runner.run_experiment(path, options, sync_call=call, parser_factory=lambda _: None)

    monkeypatch.setattr(cli, "run_experiment", execute)
    assert (
        cli.main(
            [
                "run",
                "--run-dir",
                str(out),
                "--experiment",
                "prompt_trim",
                "--arms",
                "trimmed_prompt",
                "--models",
                "haiku",
                "--budget-usd",
                "1",
                "--i-accept-spend",
            ]
        )
        == 0
    )
    assert calls == []
