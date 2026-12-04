"""Benchmarker conversion caches Metaculus question reads."""

import json
from pathlib import Path
from unittest.mock import patch

from metaculus_bot.backtest.legacy import benchmarker_question_ids, cache_benchmarker_question
from metaculus_bot.backtest.manifest import load_manifest, rebuild_question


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
