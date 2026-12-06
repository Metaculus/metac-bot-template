from pathlib import Path

from metaculus_bot.backtest import cli, runner
from metaculus_bot.backtest.legacy import convert_legacy_run
from metaculus_bot.backtest.model_call import BacktestKeys

FIXTURE = Path("tests/fixtures/backtest_legacy")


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
