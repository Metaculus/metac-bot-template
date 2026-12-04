"""Historical forecasts remain available without resolution scores."""

import json
from pathlib import Path

import pytest
from forecasting_tools import MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.numeric_report import NumericDistribution

from metaculus_bot.backtest.analysis.correlations import correlations
from metaculus_bot.backtest.legacy import benchmarker_forecast, benchmarker_model_name, convert_benchmarker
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

    def test_concentrated_numeric_and_multiple_choice_validation(self) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entries = load_manifest(fixture).questions
        question = rebuild_question(next(e for e in entries if e.qtype == "numeric"))
        assert isinstance(question, NumericQuestion)
        low, high = question.lower_bound, question.upper_bound
        prediction = {
            "declared_percentiles": [
                {"percentile": 0.01, "value": low},
                {"percentile": 0.49, "value": (low + high) / 2},
                {"percentile": 0.51, "value": (low + high) / 2 + (high - low) * 0.00001},
                {"percentile": 0.99, "value": high},
            ],
            "lower_bound": low,
            "upper_bound": high,
            "open_lower_bound": question.open_lower_bound,
            "open_upper_bound": question.open_upper_bound,
            "zero_point": question.zero_point,
            "cdf_size": 201,
        }
        converted = benchmarker_forecast(question, prediction)
        assert isinstance(converted, list)
        assert len(converted) == 201
        mc = rebuild_question(next(e for e in entries if e.qtype == "multiple_choice"))
        assert isinstance(mc, MultipleChoiceQuestion)
        value = benchmarker_forecast(mc, {"predicted_options": [{"option_name": mc.options[0], "probability": 1.0}]})
        assert value == [1.0] + [0.0] * (len(mc.options) - 1)
        with pytest.raises(ValueError, match="unknown forecast options"):
            benchmarker_forecast(mc, {"predicted_options": [{"option_name": "unknown", "probability": 1.0}]})
        with pytest.raises(ValueError, match="do not sum"):
            benchmarker_forecast(mc, {"predicted_options": [{"option_name": mc.options[0], "probability": 0.4}]})

    def test_bad_option_is_reported_without_dropping_valid_report(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entries = load_manifest(fixture).questions
        mc = rebuild_question(next(entry for entry in entries if entry.qtype == "multiple_choice"))
        binary = rebuild_question(next(entry for entry in entries if entry.qtype == "binary"))
        source = tmp_path / "benchmark.jsonl"
        record = {
            "explicit_name": "model",
            "forecast_bot_config": {},
            "forecast_reports": [
                {
                    "question": mc.to_json(),
                    "prediction": {"predicted_options": [{"option_name": "unknown", "probability": 1.0}]},
                },
                {"question": binary.to_json(), "prediction": 0.3},
            ],
        }
        source.write_text(json.dumps(record) + "\n")
        result = convert_benchmarker(source, tmp_path / "out")["files"][source.name]
        assert result["forecast_rows"] == 1
        assert len(result["errors"]) == 1
        assert "unknown forecast options" in result["errors"][0]["reason"]
        assert len(load_rows(tmp_path / "out" / "benchmark" / "calls.jsonl")) == 1

    def test_historical_model_identity(self) -> None:
        assert (
            benchmarker_model_name("Template | 1 x 2 | model", {"llms": {"default": {"model": "vendor/model:free"}}})
            == "model"
        )
        config = {
            "llms": {"forecasters": [{"model": "vendor/glm-4"}, {"model": "vendor/qwen3-235b"}]},
            "aggregation_strategy": "mean",
        }
        assert benchmarker_model_name("Template | 1 x 2 | model", config) == "glm_qwen3_mean"

    def test_saved_concentrated_distribution_is_read_without_publish_validation(self) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entry = next(e for e in load_manifest(fixture).questions if e.qtype == "numeric")
        question = rebuild_question(entry)
        assert isinstance(question, NumericQuestion)
        question = question.model_copy(
            update={
                "lower_bound": 0.0,
                "upper_bound": 200.0,
                "zero_point": None,
                "open_lower_bound": False,
                "open_upper_bound": False,
                "cdf_size": 201,
            }
        )
        prediction = {
            "declared_percentiles": [
                {"value": float(i), "percentile": i * 0.001 if i < 100 else 0.6 + (i - 100) * 0.004} for i in range(201)
            ],
            "lower_bound": 0.0,
            "upper_bound": 200.0,
            "open_lower_bound": False,
            "open_upper_bound": False,
            "zero_point": None,
            "cdf_size": 201,
        }
        with pytest.raises(ValueError, match="Distribution is too concentrated"):
            NumericDistribution.model_validate(prediction)
        result = benchmarker_forecast(question, prediction)
        assert isinstance(result, list)
        assert len(result) == 201
        assert result[100] - result[99] > 0.2

    def test_stacking_run_is_its_own_member_with_its_own_draw_count(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entries = [entry for entry in load_manifest(fixture).questions if entry.qtype == "binary"]
        reports = [{"question": rebuild_question(entry).to_json(), "prediction": 0.4} for entry in entries]
        single = {
            "llms": {"default": {"model": "openrouter/qwen/qwen3"}},
            "aggregation_strategy": "AggregationStrategy.MEAN",
        }
        stacking = {**single, "aggregation_strategy": "AggregationStrategy.STACKING"}
        records = [{"explicit_name": None, "forecast_bot_config": single, "forecast_reports": reports}]
        records += [{"explicit_name": None, "forecast_bot_config": stacking, "forecast_reports": reports}] * 2
        source = tmp_path / "benchmark.jsonl"
        source.write_text("".join(json.dumps(record) + "\n" for record in records))
        convert_benchmarker(source, tmp_path / "output")
        run = json.loads((tmp_path / "output" / "benchmark" / "run.json").read_text())
        assert run["arms"]["benchmarker"]["models"] == {"qwen3": {"draws": 1}, "qwen3_stacking": {"draws": 2}}
