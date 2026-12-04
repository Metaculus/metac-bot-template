"""Benchmarker conversion caches Metaculus question reads."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from forecasting_tools import MultipleChoiceQuestion, NumericQuestion

from metaculus_bot.backtest.analysis.data import load_runs
from metaculus_bot.backtest.analysis.report import analyze
from metaculus_bot.backtest.ensemble import distribution_from_cdf, score_forecast
from metaculus_bot.backtest.legacy import (
    benchmarker_forecast,
    benchmarker_manifest_entry,
    benchmarker_model_name,
    benchmarker_question_ids,
    benchmarker_resolution,
    cache_benchmarker_question,
    convert_benchmarker,
)
from metaculus_bot.backtest.manifest import load_manifest, rebuild_question
from metaculus_bot.backtest.run_dir import load_rows


class TestBenchmarkerCache:
    def test_fetches_once_and_reuses_saved_question(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entry = load_manifest(fixture).questions[0]
        question = rebuild_question(entry)
        with patch("metaculus_bot.backtest.legacy.fetch_question", return_value=question) as fetch:
            first = cache_benchmarker_question(tmp_path, entry.post_id, entry.question_id)
            second = cache_benchmarker_question(tmp_path, entry.post_id, entry.question_id)
        assert first == second
        fetch.assert_called_once_with(entry.post_id, entry.question_id)


class TestBenchmarkerInputs:
    def test_collects_unique_pairs_from_jsonl_files(self, tmp_path: Path) -> None:
        question = {"id_of_post": 10, "id_of_question": 20}
        (tmp_path / "bench.jsonl").write_text(
            json.dumps({"forecast_reports": [{"question": question}, {"question": question}]}) + "\n"
        )
        (tmp_path / "run.log").write_text("not JSON")
        assert benchmarker_question_ids(tmp_path) == {(10, 20)}


class TestBenchmarkerForecast:
    def test_binary_and_option_order(self) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entries = load_manifest(fixture).questions
        binary = rebuild_question(next(entry for entry in entries if entry.qtype == "binary"))
        assert benchmarker_forecast(binary, 0.2) == 0.2
        mc = rebuild_question(next(entry for entry in entries if entry.qtype == "multiple_choice"))
        assert isinstance(mc, MultipleChoiceQuestion)
        options = [
            {"option_name": option, "probability": (i + 1) / sum(range(1, len(mc.options) + 1))}
            for i, option in enumerate(mc.options)
        ]
        result = benchmarker_forecast(mc, {"predicted_options": list(reversed(options))})
        assert result == [item["probability"] for item in options]


class TestBenchmarkerIdentity:
    def test_default_model_and_ensemble_names(self) -> None:
        single = {"llms": {"default": {"model": "openrouter/vendor/model-one:free"}}}
        assert benchmarker_model_name("TemplateForecaster | 1 x 2 | model-one", single) == "model-one"
        ensemble = {
            "llms": {"forecasters": [{"model": "vendor/glm-4"}, {"model": "vendor/qwen3-235b"}]},
            "aggregation_strategy": "mean",
        }
        assert benchmarker_model_name("TemplateForecaster | 1 x 2 | unknown", ensemble) == "glm_qwen3_mean"


class TestBenchmarkerResolution:
    def test_binary_resolution_and_missing_outcome(self) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entry = next(item for item in load_manifest(fixture).questions if item.qtype == "binary")
        question = rebuild_question(entry)
        question.resolution_string = "yes"
        assert benchmarker_resolution(question) == (True, None)
        question.resolution_string = None
        assert benchmarker_resolution(question) == (None, "missing resolution")
        question.resolution_string = "annulled"
        assert benchmarker_resolution(question)[0] is None


class TestBenchmarkerManifest:
    def test_resolved_binary_produces_typed_manifest_entry(self) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entry = next(item for item in load_manifest(fixture).questions if item.qtype == "binary")
        question = rebuild_question(entry)
        question.resolution_string = "no"
        result = benchmarker_manifest_entry(question)
        assert result is not None
        assert result.question_id == entry.question_id
        assert result.resolution_parsed is False
        assert result.production_spot_peer_score is None


class TestBenchmarkerConversion:
    def test_writes_scored_rows_and_lists_unresolved_questions(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entry = next(item for item in load_manifest(fixture).questions if item.qtype == "binary")
        question = rebuild_question(entry)
        question.resolution_string = "yes"
        report = {
            "question": {"id_of_post": entry.post_id, "id_of_question": entry.question_id},
            "prediction": 0.7,
            "price_estimate": 0.1,
            "explanation": "forecast",
        }
        source = tmp_path / "benchmark.jsonl"
        source.write_text(
            json.dumps({"explicit_name": "test-model", "forecast_bot_config": {}, "forecast_reports": [report]}) + "\n"
        )
        out = tmp_path / "out"
        with patch("metaculus_bot.backtest.legacy.fetch_question", return_value=question):
            convert_benchmarker(source, out)
        rows = load_rows(out / "benchmark" / "calls.jsonl")
        assert len(rows) == 1
        assert rows[0].status == "scored"
        assert rows[0].model == "test-model"
        assert rows[0].score == pytest.approx(score_forecast(question, True, 0.7))
        assert load_manifest(out / "benchmark" / "manifest.json").questions[0].production_spot_peer_score is None

    def test_missing_resolution_is_listed_without_scored_row(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entry = next(item for item in load_manifest(fixture).questions if item.qtype == "binary")
        question = rebuild_question(entry)
        question.resolution_string = None
        source = tmp_path / "benchmark.jsonl"
        source.write_text(
            json.dumps(
                {
                    "explicit_name": "test-model",
                    "forecast_bot_config": {},
                    "forecast_reports": [
                        {
                            "question": {"id_of_post": entry.post_id, "id_of_question": entry.question_id},
                            "prediction": 0.7,
                        }
                    ],
                }
            )
            + "\n"
        )
        with patch("metaculus_bot.backtest.legacy.fetch_question", return_value=question):
            summary = convert_benchmarker(source, tmp_path / "out")
        assert summary["files"]["benchmark.jsonl"]["unscored"][0]["reason"] == "missing resolution"
        assert load_rows(tmp_path / "out" / "benchmark" / "calls.jsonl") == []

    def test_unanchored_scores_are_reported_without_a_peer_score(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entry = next(item for item in load_manifest(fixture).questions if item.qtype == "binary")
        question = rebuild_question(entry)
        question.resolution_string = "yes"
        source = tmp_path / "benchmark.jsonl"
        source.write_text(
            json.dumps(
                {
                    "explicit_name": "test-model",
                    "forecast_bot_config": {},
                    "forecast_reports": [
                        {
                            "question": {"id_of_post": entry.post_id, "id_of_question": entry.question_id},
                            "prediction": 0.7,
                        }
                    ],
                }
            )
            + "\n"
        )
        with patch("metaculus_bot.backtest.legacy.fetch_question", return_value=question):
            convert_benchmarker(source, tmp_path / "out")
        result = analyze(load_runs([tmp_path / "out" / "benchmark"]))
        member = result["members"][0]
        assert member["mean"] is None
        assert member["unanchored_resolution_log_score"]["binary"]["mean"] == pytest.approx(
            score_forecast(question, True, 0.7)
        )

    def test_invalid_file_is_listed_and_does_not_hide_other_files(self, tmp_path: Path) -> None:
        source = tmp_path / "source"
        source.mkdir()
        (source / "broken.jsonl").write_text(json.dumps({"forecast_reports": []}) + "\n")
        (source / "empty.jsonl").write_text("")
        result = convert_benchmarker(source, tmp_path / "out")
        assert result["files"]["broken.jsonl"]["error"]
        assert result["files"]["empty.jsonl"]["scored_rows"] == 0

    def test_numeric_and_discrete_forecasts_produce_ordered_cdfs(self) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        entries = load_manifest(fixture).questions
        for kind in ("numeric", "discrete"):
            question = rebuild_question(next(entry for entry in entries if entry.qtype == kind))
            assert isinstance(question, NumericQuestion)
            points = question.cdf_size or 201
            cdf = [i / (points - 1) for i in range(points)]
            saved = distribution_from_cdf(cdf, question).model_dump()
            converted = benchmarker_forecast(question, saved)
            assert isinstance(converted, list)
            assert len(converted) == points
            assert converted == sorted(converted)
            assert converted[0] == pytest.approx(0.0, abs=0.01)
            assert converted[-1] == pytest.approx(1.0, abs=0.01)
