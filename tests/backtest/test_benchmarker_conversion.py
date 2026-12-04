"""Historical forecasts remain available without resolution scores."""

import json
from pathlib import Path

import pytest

from metaculus_bot.backtest.analysis.correlations import correlations
from metaculus_bot.backtest.legacy import convert_benchmarker
from metaculus_bot.backtest.manifest import load_manifest, rebuild_question
from metaculus_bot.backtest.run_dir import load_rows


class TestBenchmarkerConversion:
    def test_forecast_only_rows_support_correlation(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entries = [entry for entry in load_manifest(fixture).questions if entry.qtype == "binary"]
        source = tmp_path / "benchmark.jsonl"
        records = []
        for model, forecasts in [("first", [0.2, 0.8]), ("second", [0.3, 0.7])]:
            reports = [
                {"question": rebuild_question(entry).to_json(), "prediction": forecast}
                for entry, forecast in zip(entries, forecasts, strict=True)
            ]
            records.append({"explicit_name": model, "forecast_bot_config": {}, "forecast_reports": reports})
        source.write_text("".join(json.dumps(record) + "\n" for record in records))
        output = tmp_path / "output"
        result = convert_benchmarker(source, output)
        assert result["files"]["benchmark.jsonl"]["questions"] == 2
        rows = load_rows(output / "benchmark" / "calls.jsonl")
        assert all(item.status == "forecast_only" and item.score is None for item in rows)
        pair = correlations(rows)[(("benchmarker", "first"), ("benchmarker", "second"))]
        assert pair["pearson"] == pytest.approx(1)
        assert pair["binary_questions"] == 2
