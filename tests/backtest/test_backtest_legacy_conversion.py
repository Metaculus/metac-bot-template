"""Conversion preserves legacy calls and refuses incomplete batch journals."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest

from metaculus_bot.backtest.legacy import convert_legacy_run
from metaculus_bot.backtest.models import model_by_label
from metaculus_bot.backtest.run_dir import load_rows, read_run_meta
from metaculus_bot.backtest.runner import _model_metadata

FIXTURES = Path(__file__).parents[1] / "fixtures" / "backtest_legacy"


class TestLegacyConversion:
    def test_metadata_matches_runner_and_preserves_legacy_blocks(self, tmp_path: Path) -> None:
        source = FIXTURES / "cross_pollination_main"
        trimmed = FIXTURES / "prompt_trim_trimmed"
        out = tmp_path / "converted"
        convert_legacy_run(source, trimmed, out)
        metadata = read_run_meta(out)
        for arm in ("production_prompt", "trimmed_prompt"):
            assert metadata["arms"][arm]["models"]["haiku"] == _model_metadata(model_by_label("haiku"), False)
        assert metadata["legacy_model_metadata"][0]["models"] == json.loads((source / "run.json").read_text())["models"]

    def test_retains_changed_legacy_reasoning(self, tmp_path: Path) -> None:
        source = tmp_path / "source"
        shutil.copytree(FIXTURES / "cross_pollination_main", source)
        metadata = json.loads((source / "run.json").read_text())
        metadata["models"][0]["reasoning"] = {"effort": "high"}
        (source / "run.json").write_text(json.dumps(metadata))
        out = tmp_path / "converted"
        convert_legacy_run(source, None, out)
        assert read_run_meta(out)["arms"]["production_prompt"]["models"]["haiku"]["reasoning"] == {"effort": "high"}

    def test_converts_calls_and_labels(self, tmp_path: Path) -> None:
        out = tmp_path / "converted"
        convert_legacy_run(FIXTURES / "cross_pollination_main", FIXTURES / "prompt_trim_trimmed", out)
        rows = load_rows(out / "calls.jsonl")
        assert {row.arm for row in rows} == {
            "production_prompt",
            "trimmed_prompt",
            "peers_full",
            "peers_forecasts",
            "second_look",
        }
        assert read_run_meta(out)["label"] == "prompt_trim_trimmed"
        assert all(row.discrete_vote is None for row in rows)

    def test_preserves_rows_and_metadata(self, tmp_path: Path) -> None:
        out = tmp_path / "converted"
        source = FIXTURES / "cross_pollination_main"
        trimmed = FIXTURES / "prompt_trim_trimmed"
        convert_legacy_run(source, trimmed, out)
        rows = load_rows(out / "calls.jsonl")
        converted = {(row.question_id, row.model, row.draw, row.arm): row for row in rows}
        for directory in (source, trimmed):
            for line in (directory / "calls.jsonl").read_text().splitlines():
                original = json.loads(line)
                stage = original.pop("stage")
                arm = (
                    "trimmed_prompt"
                    if directory == trimmed
                    else {
                        "first": "production_prompt",
                        "peers_full": "peers_full",
                        "peers_forecasts": "peers_forecasts",
                        "second_look": "second_look",
                    }[stage]
                )
                extra = {key: original.pop(key, None) for key in ("peer_order", "correction_kind")}
                row = asdict(converted[(original["question_id"], original["model"], original["draw"], arm)])
                assert row.pop("arm") == arm
                assert row.pop("extra") == extra
                assert row.pop("discrete_vote") is None
                assert all(row[key] == value for key, value in original.items())
        meta = read_run_meta(out)
        assert meta["participants"]["peers_full"] == ["haiku", "deepseek", "glm"]
        assert sum(meta["spend"]["forecaster_usd"].values()) == pytest.approx(0.162)
        assert meta["arms"]["production_prompt"]["models"]["haiku"]["batch_api"] is False

    def test_missing_batch_api_means_sync(self, tmp_path: Path) -> None:
        source = tmp_path / "source"
        shutil.copytree(FIXTURES / "cross_pollination_main", source)
        shutil.copyfile(FIXTURES / "variants" / "run_without_batch_api.json", source / "run.json")
        out = tmp_path / "converted"
        convert_legacy_run(source, None, out)
        models = read_run_meta(out)["arms"]["production_prompt"]["models"]
        assert all(model["batch_api"] is False for model in models.values())

    def test_converts_parser_spend_from_older_metadata(self, tmp_path: Path) -> None:
        source = tmp_path / "source"
        shutil.copytree(FIXTURES / "cross_pollination_main", source)
        metadata = json.loads((source / "run.json").read_text())
        metadata["parser_usd_this_process"] = 0.125
        (source / "run.json").write_text(json.dumps(metadata))
        out = tmp_path / "converted"
        convert_legacy_run(source, None, out)
        assert read_run_meta(out)["spend"]["parser_usd"] == 0.125

    @pytest.mark.parametrize(
        "event",
        [
            {"event": "intent", "intent_id": "i", "custom_ids": ["missing"]},
            {"event": "completed", "batch_id": "b", "custom_ids": ["missing"]},
            {"batch_id": "b", "intent_id": "i", "estimate": 1, "custom_ids": ["missing"]},
        ],
    )
    def test_rejects_incomplete_journal(self, tmp_path: Path, event: dict) -> None:
        source = tmp_path / "source"
        shutil.copytree(FIXTURES / "cross_pollination_main", source)
        (source / "batches.jsonl").write_text(json.dumps(event) + "\n")
        with pytest.raises(ValueError, match="batch"):
            convert_legacy_run(source, None, tmp_path / "out")

    def test_rejects_existing_destination(self, tmp_path: Path) -> None:
        with pytest.raises(FileExistsError):
            convert_legacy_run(FIXTURES / "cross_pollination_main", None, tmp_path)
