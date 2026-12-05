import json
from dataclasses import replace
from pathlib import Path

import pytest

from metaculus_bot.backtest import cli
from metaculus_bot.backtest.experiments import cross_pollination_analysis, cross_pollination_report
from metaculus_bot.backtest.experiments.cross_pollination import CROSS_POLLINATION
from metaculus_bot.backtest.legacy import convert_legacy_run
from metaculus_bot.backtest.manifest import load_manifest
from metaculus_bot.backtest.report import ReportInputs, RunData
from metaculus_bot.backtest.run_dir import load_rows, read_run_meta
from metaculus_bot.constants import BACKTEST_REPORT_CROSS_POLLINATION_SEED, BACKTEST_REPORT_PROMPT_TRIM_SEED


@pytest.mark.parametrize("command", ["plan", "run"])
def test_max_draw_is_positive(command: str) -> None:
    extra = ["--budget-usd", "1", "--i-accept-spend"] if command == "run" else []
    base = [command, "--run-dir", "unused", "--experiment", "cross_pollination", *extra]
    assert cli.parse_args([*base, "--max-draw", "1"]).max_draw == 1
    with pytest.raises(SystemExit):
        cli.parse_args([*base, "--max-draw", "0"])


def test_cli_run_refuses_without_accept_spend() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--run-dir", "unused", "--experiment", "prompt_trim", "--budget-usd", "1"])
    assert exc.value.code == 2


def test_cli_run_requires_budget() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--run-dir", "unused", "--experiment", "prompt_trim", "--i-accept-spend"])
    assert exc.value.code == 2


def test_manifest_defaults_to_latest_research_archive() -> None:
    args = cli.parse_args(
        [
            "manifest",
            "--perf-json",
            "unused.json",
            "--leak-cutoff-date",
            "2026-09-17",
            "--newest-model-release-date",
            "2026-10-17",
        ]
    )
    assert args.archive_dir == Path("backtests/research_archive/latest")


@pytest.mark.parametrize(
    ("experiment_name", "seed"),
    [
        ("cross_pollination", BACKTEST_REPORT_CROSS_POLLINATION_SEED),
        ("prompt_trim", BACKTEST_REPORT_PROMPT_TRIM_SEED),
        ("section_strip", BACKTEST_REPORT_PROMPT_TRIM_SEED),
        ("production", BACKTEST_REPORT_PROMPT_TRIM_SEED),
    ],
)
def test_report_uses_experiment_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, experiment_name: str, seed: int
) -> None:
    fixture = Path("tests/fixtures/backtest_legacy")
    run = tmp_path / "converted"
    convert_legacy_run(fixture / "cross_pollination_main", fixture / "prompt_trim_trimmed", run)
    experiment = cli.EXPERIMENTS[experiment_name]
    seen: list[ReportInputs] = []
    monkeypatch.setitem(cli.EXPERIMENTS, experiment_name, replace(experiment, write_report=seen.append))
    assert cli.main(["report", "--run-dir", str(run), "--experiment", experiment_name]) == 0
    assert seen[0].mcmc_seed == seed


def test_cross_pollination_fixture_parity_through_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Path("tests/fixtures/backtest_legacy")
    out = tmp_path / "converted"
    report = tmp_path / "report"
    convert_legacy_run(fixture / "cross_pollination_main", None, out)
    monkeypatch.setattr(cross_pollination_analysis, "run_analysis", lambda *args, **kwargs: {})
    monkeypatch.setattr(cross_pollination_report, "write_analysis_outputs", lambda *args: None)
    assert (
        cli.main(["report", "--run-dir", str(out), "--experiment", "cross_pollination", "--report-dir", str(report)])
        == 0
    )
    actual = json.loads((report / "results.json").read_text())
    expected = json.loads((fixture / "cross_pollination_main" / "results.json").read_text())
    assert actual == expected
    actual_rows = [json.loads(line) for line in (report / "paired_rows.jsonl").read_text().splitlines()]
    expected_rows = [
        json.loads(line) for line in (fixture / "cross_pollination_main" / "paired_rows.jsonl").read_text().splitlines()
    ]
    assert actual_rows == expected_rows


def test_cross_pollination_experiment_uses_shared_report_interface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Path("tests/fixtures/backtest_legacy/cross_pollination_main")
    run = tmp_path / "converted"
    convert_legacy_run(fixture, None, run)
    monkeypatch.setattr(cross_pollination_analysis, "run_analysis", lambda *args, **kwargs: {})
    monkeypatch.setattr(cross_pollination_report, "write_analysis_outputs", lambda *args: None)
    data = RunData("fixture", load_manifest(run / "manifest.json"), load_rows(run / "calls.jsonl"), read_run_meta(run))
    output = tmp_path / "report"
    inputs = ReportInputs(
        [data], None, "production_prompt", ("haiku", "deepseek", "glm"), None, "median", None, 10, 10, 1, 0, output
    )
    CROSS_POLLINATION.write_report(inputs)
    assert json.loads((output / "results.json").read_text()) == json.loads((fixture / "results.json").read_text())
