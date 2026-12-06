import json
from pathlib import Path

import pytest

from metaculus_bot.backtest import cli, report
from metaculus_bot.backtest.legacy import convert_legacy_run


def test_report_mode_scores_both_arms_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixtures = Path(__file__).parents[1] / "fixtures/backtest_legacy"
    run = tmp_path / "run"
    convert_legacy_run(fixtures / "cross_pollination_main", fixtures / "prompt_trim_trimmed", run)
    monkeypatch.setattr(report, "run_analysis", lambda *args, **kwargs: None)
    assert cli.main(["report", "--experiment", "prompt_trim", "--run-dir", str(run)]) == 0
    results = json.loads((run / "results.json").read_text())
    assert results["by_model"]["deepseek"]["paired_rows"]
    assert (run / "SUMMARY.md").exists()


def test_type_weights_accept_supported_positive_weights() -> None:
    assert cli._mapping(["binary=2", "numeric=1"], float) == {"binary": 2.0, "numeric": 1.0}


def test_type_weights_reject_unknown_and_nonpositive_weights() -> None:
    with pytest.raises(ValueError, match="invalid"):
        cli._mapping(["other=1"], float)
    with pytest.raises(ValueError, match="invalid"):
        cli._mapping(["binary=0"], float)


def test_duplicate_models_are_rejected() -> None:
    with pytest.raises(SystemExit):
        cli.parse_args(
            ["report", "--run-dir", "run", "--experiment", "prompt_trim", "--models", "deepseek", "deepseek"]
        )
