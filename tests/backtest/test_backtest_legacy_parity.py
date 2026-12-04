"""Check legacy conversion against committed fixtures."""

import json
from pathlib import Path
from typing import Any

import pytest

from metaculus_bot.backtest.legacy import LEGACY_REPORT_KEY_RENAMES, convert_legacy_run
from metaculus_bot.backtest.manifest import load_manifest
from metaculus_bot.backtest.report import ReportInputs, RunData, build_results
from metaculus_bot.backtest.run_dir import load_rows, read_run_meta

FIXTURES = Path(__file__).parents[1] / "fixtures" / "backtest_legacy"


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


def assert_report_equal(actual: Any, expected: Any, path: str = "report") -> None:
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            assert_report_equal(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (item, value) in enumerate(zip(actual, expected, strict=True)):
            assert_report_equal(item, value, f"{path}[{index}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12), path
    else:
        assert actual == expected, path


@pytest.mark.parametrize("actual", [{"values": [0.2, "other"]}, {"values": [0.3, "ok"]}, {"missing": []}])
def test_report_comparison_rejects_changes(actual: dict[str, Any]) -> None:
    with pytest.raises(AssertionError):
        assert_report_equal(actual, {"values": [0.2, "ok"]})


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
    assert_report_equal(actual, expected)
