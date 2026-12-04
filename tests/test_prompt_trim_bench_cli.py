import json
import shutil
from pathlib import Path

import pytest

from scripts.probes.prompt_trim_bench import cli, report


def test_report_mode_scores_both_arms_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixtures = Path(__file__).parent / "fixtures/backtest_legacy"
    current = tmp_path / "current"
    trimmed = tmp_path / "trimmed"
    shutil.copytree(fixtures / "cross_pollination_main", current)
    shutil.copytree(fixtures / "prompt_trim_trimmed", trimmed)
    monkeypatch.setattr(report, "run_analysis", lambda results, **options: None)
    assert cli.main(["--report", "--cross-pollination-run-dir", str(current), "--run-dir", str(trimmed)]) == 0
    results = json.loads((trimmed / "results.json").read_text())
    assert results["by_model"]["deepseek"]["paired_rows"]
    assert (trimmed / "SUMMARY.md").exists()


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


def test_duplicate_models_are_rejected() -> None:
    with pytest.raises(SystemExit):
        cli.parse_args(
            ["--report", "--cross-pollination-run-dir", "run", "--run-dir", "trim", "--models", "deepseek", "deepseek"]
        )
