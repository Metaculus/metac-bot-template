import shutil
from dataclasses import replace
from pathlib import Path

from metaculus_bot.backtest.models import BENCH_MODELS
from scripts.probes.cross_pollination_bench import cli, report
from scripts.probes.cross_pollination_bench.rows import BenchCallRow


def test_cache_summary_with_no_cached_tokens_and_error_rows() -> None:
    first = BenchCallRow(101, "binary", "haiku", 1, "first", "scored", "x", prompt_tokens=100)
    update = BenchCallRow(
        101, "binary", "haiku", 1, "peers_full", "scored", "x", prompt_tokens=100, cached_tokens=0, cost_usd=0.1
    )
    error = replace(update, question_id=102, status="api_error", cost_usd=None)
    result = report.cache_summary([first, update, error], BENCH_MODELS[:1])
    assert result["haiku"]["cached_share"] == 0.0
    assert result["haiku"]["updates"]["cached_share"] == 0.0


def test_smoke_fails_on_a_repaired_block() -> None:
    first = BenchCallRow(
        101,
        "binary",
        "haiku",
        1,
        "first",
        "scored",
        "x",
        prompt_tokens=100,
        rung="block",
        upstream_provider="Anthropic",
        reply_text="ok",
    )
    update = BenchCallRow(
        101,
        "binary",
        "haiku",
        1,
        "peers_full",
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


def test_smoke_rescore_reads_the_smoke_directory(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures/backtest_legacy/cross_pollination_main"
    run_dir = tmp_path / "run"
    shutil.copytree(fixture, run_dir / "smoke")
    assert cli.main(["--run-dir", str(run_dir), "--smoke", "--rescore"]) == 0
    assert (run_dir / "smoke/results.json").exists()
    assert not (run_dir / "results.json").exists()
