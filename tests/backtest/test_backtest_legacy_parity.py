"""Run real-directory parity with uv run pytest -m backtest_parity tests/backtest/test_backtest_legacy_parity.py -x."""

import json
from pathlib import Path
from typing import Any

import pytest

from metaculus_bot.backtest.legacy import LEGACY_REPORT_KEY_RENAMES, convert_legacy_run
from metaculus_bot.backtest.manifest import load_manifest
from metaculus_bot.backtest.report import ReportInputs, RunData, build_results, write_report
from metaculus_bot.backtest.run_dir import load_rows, read_run_meta
from metaculus_bot.performance_analysis.posterior_summary import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TUNE

FIXTURES = Path(__file__).parents[1] / "fixtures" / "backtest_legacy"
BASELINE = Path("scratch/backtest_unification_baseline_2026-12-03")
REAL_PAIRS = (
    ("cross_pollination_bench_20261126T044017Z", "prompt_trim_bench_20261202T035925Z"),
    ("cross_pollination_bench_20261202T073202Z", "prompt_trim_bench_20261202T073603Z"),
    ("cross_pollination_bench_20261202T185046Z", "prompt_trim_bench_20261202T203500Z"),
)


def rename_legacy(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            renamed = key
            renamed_item = item
            for old, new in LEGACY_REPORT_KEY_RENAMES.items():
                renamed = renamed.replace(old, new)
                if key == "reason" and isinstance(renamed_item, str):
                    renamed_item = renamed_item.replace(old, new)
            result[renamed] = rename_legacy(renamed_item)
        return result
    if isinstance(value, list):
        return [rename_legacy(item) for item in value]
    return value


def load_run(path: Path) -> RunData:
    return RunData(read_run_meta(path)["label"], load_manifest(path / "manifest.json"), load_rows(path / "calls.jsonl"))


def test_legacy_parity_on_committed_fixtures(tmp_path: Path) -> None:
    out = tmp_path / "converted"
    convert_legacy_run(FIXTURES / "cross_pollination_main", FIXTURES / "prompt_trim_trimmed", out)
    inputs = ReportInputs(
        [load_run(out)],
        "trimmed_prompt",
        "production_prompt",
        ("haiku", "deepseek", "glm"),
        None,
        "mean",
        None,
        10,
        10,
        1,
        20261201,
        out,
    )
    actual = json.loads(json.dumps(build_results(inputs)))
    expected = rename_legacy(json.loads((FIXTURES / "prompt_trim_trimmed" / "results.json").read_text()))
    assert actual == expected


@pytest.mark.backtest_parity
@pytest.mark.parametrize(
    ("report", "models", "weights", "count"),
    [
        (
            "prompt_trim_combined_20261202_bonus_3models_fresh",
            ("deepseek", "haiku", "glm"),
            {"binary": 0.497, "numeric": 0.214, "multiple_choice": 0.169, "discrete": 0.12},
            3,
        ),
        (
            "prompt_trim_sonnet_20261203_prodweights_fresh",
            ("sonnet",),
            {"binary": 0.497, "numeric": 0.214, "multiple_choice": 0.169},
            2,
        ),
    ],
)
def test_legacy_parity_on_real_run_directories(
    tmp_path: Path, report: str, models: tuple[str, ...], weights: dict[str, float], count: int
) -> None:
    if not BASELINE.is_dir():
        pytest.skip("baseline directory not on this machine")
    runs = []
    for index, (cross, trimmed) in enumerate(REAL_PAIRS[:count]):
        out = tmp_path / f"converted_{index}"
        convert_legacy_run(BASELINE / cross, BASELINE / trimmed, out)
        runs.append(load_run(out))
    output = tmp_path / "report"
    inputs = ReportInputs(
        runs,
        "trimmed_prompt",
        "production_prompt",
        models,
        None,
        "mean",
        weights,
        DEFAULT_DRAWS,
        DEFAULT_TUNE,
        DEFAULT_CHAINS,
        20261201,
        output,
    )
    baseline = BASELINE / "reports" / report
    expected_results = rename_legacy(json.loads((baseline / "results.json").read_text()))
    assert json.loads(json.dumps(build_results(inputs))) == expected_results
    write_report(inputs)
    for filename in ("results.json", "analysis.json"):
        expected = rename_legacy(json.loads((baseline / filename).read_text()))
        actual = json.loads((output / filename).read_text())
        assert actual == expected, f"{report}: {filename} differs from legacy"
