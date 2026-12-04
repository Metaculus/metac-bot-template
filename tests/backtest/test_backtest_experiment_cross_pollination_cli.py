import json
from dataclasses import asdict, replace
from pathlib import Path

from metaculus_bot.backtest import cli
from metaculus_bot.backtest.experiments import cross_pollination_analysis
from metaculus_bot.backtest.experiments import cross_pollination_report as report
from metaculus_bot.backtest.legacy import convert_legacy_run
from metaculus_bot.backtest.models import BENCH_MODELS
from metaculus_bot.backtest.run_dir import CallRow, load_rows


def test_cache_summary_with_no_cached_tokens_and_error_rows() -> None:
    first = CallRow(101, "binary", "production_prompt", "haiku", 1, "scored", "x", prompt_tokens=100)
    update = CallRow(
        101, "binary", "peers_full", "haiku", 1, "scored", "x", prompt_tokens=100, cached_tokens=0, cost_usd=0.1
    )
    error = replace(update, question_id=102, status="api_error", cost_usd=None)
    result = report.cache_summary([first, update, error], BENCH_MODELS[:1])
    assert result["haiku"]["cached_share"] == 0.0
    assert result["haiku"]["updates"]["cached_share"] == 0.0


def test_smoke_fails_on_a_repaired_block() -> None:
    first = CallRow(
        101,
        "binary",
        "production_prompt",
        "haiku",
        1,
        "scored",
        "x",
        prompt_tokens=100,
        rung="block",
        upstream_provider="Anthropic",
        reply_text="ok",
    )
    update = CallRow(
        101,
        "binary",
        "peers_full",
        "haiku",
        1,
        "scored",
        "x",
        prompt_tokens=100,
        cached_tokens=90,
        cost_usd=0.0001,
        completion_tokens=1,
        rung="repair",
        upstream_provider="Anthropic",
        reply_text="ok",
    )
    checks = report.smoke_checks([first, update], BENCH_MODELS[:1])
    assert any(not check["passed"] and "rung" in check["check"] for check in checks)


def test_smoke_report_runs_checks(tmp_path: Path, monkeypatch) -> None:
    fixture = Path(__file__).parents[1] / "fixtures/backtest_legacy/cross_pollination_main"
    run_dir = tmp_path / "run"
    convert_legacy_run(fixture, None, run_dir)
    rows = [
        row
        for row in load_rows(run_dir / "calls.jsonl")
        if row.draw == 1 and row.arm in {"production_prompt", "peers_full"}
    ]
    (run_dir / "calls.jsonl").write_text("".join(json.dumps(asdict(row)) + "\n" for row in rows))

    def unexpected_fit(*args, **kwargs):
        raise AssertionError("smoke reports do not fit underpowered comparisons")

    monkeypatch.setattr(cross_pollination_analysis, "run_analysis", unexpected_fit)
    assert cli.main(["report", "--run-dir", str(run_dir), "--experiment", "cross_pollination", "--smoke-checks"]) == 0
    assert "smoke_checks" in json.loads((run_dir / "results.json").read_text())
    assert "lacks some comparisons" in (run_dir / "SUMMARY.md").read_text()


def test_smoke_report_with_no_updates_still_writes_checks(tmp_path: Path) -> None:
    fixture = Path(__file__).parents[1] / "fixtures/backtest_legacy/cross_pollination_main"
    run_dir = tmp_path / "run"
    convert_legacy_run(fixture, None, run_dir)
    rows = [row for row in load_rows(run_dir / "calls.jsonl") if row.draw == 1 and row.arm == "production_prompt"]
    (run_dir / "calls.jsonl").write_text("".join(json.dumps(asdict(row)) + "\n" for row in rows))
    (run_dir / "analysis.json").write_text("{}")
    assert cli.main(["report", "--run-dir", str(run_dir), "--experiment", "cross_pollination", "--smoke-checks"]) == 0
    assert "lacks some comparisons" in (run_dir / "SUMMARY.md").read_text()
