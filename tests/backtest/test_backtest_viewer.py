"""Run-directory viewer behavior without a server."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from metaculus_bot.backtest.ensemble import score_forecast
from metaculus_bot.backtest.manifest import load_manifest, manifest_resolution, rebuild_question
from metaculus_bot.backtest.run_dir import CallRow, append_row


class TestBacktestViewer:
    def test_empty_viewer_requests_run_directory(self) -> None:
        app = AppTest.from_file(Path(__file__).parents[2] / "metaculus_bot/backtest/analysis/viewer.py").run()
        assert not app.exception
        assert app.text_input

    def test_fixture_run_displays_question_and_member(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        (tmp_path / "manifest.json").write_text(fixture.read_text())
        (tmp_path / "run.json").write_text('{"arms":{"production_prompt":{"draws":1,"models":{"member":{}}}}}')
        question_id = load_manifest(tmp_path / "manifest.json").questions[0].question_id
        append_row(
            tmp_path / "calls.jsonl",
            CallRow(
                question_id,
                "binary",
                "production_prompt",
                "member",
                1,
                "api_error",
                "",
                reply_text="example reply",
                error="example error",
                cost_usd=0.2,
            ),
        )
        prompt = tmp_path / "prompts" / "production_prompt" / f"{question_id}.txt"
        prompt.parent.mkdir(parents=True)
        prompt.write_text("example prompt")
        app = AppTest.from_file(Path(__file__).parents[2] / "metaculus_bot/backtest/analysis/viewer.py").run()
        app.text_input[0].set_value(str(tmp_path)).run()
        assert not app.exception
        assert app.dataframe
        assert app.selectbox
        app.selectbox[0].select(question_id).run()
        assert not app.exception
        assert any(item.value == "example reply" for item in app.text)
        assert app.text_area[0].value == "example prompt"

    def test_score_chart_contains_member(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        (tmp_path / "manifest.json").write_text(fixture.read_text())
        (tmp_path / "run.json").write_text('{"arms":{"production_prompt":{"draws":1,"models":{"member":{}}}}}')
        entry = next(item for item in load_manifest(tmp_path / "manifest.json").questions if item.qtype == "binary")
        question = rebuild_question(entry)
        score = score_forecast(question, manifest_resolution(entry, question), 0.5)
        append_row(
            tmp_path / "calls.jsonl",
            CallRow(
                entry.question_id,
                "binary",
                "production_prompt",
                "member",
                1,
                "scored",
                "",
                score=score,
                forecast=0.5,
                cost_usd=0.2,
            ),
        )
        app = AppTest.from_file(Path(__file__).parents[2] / "metaculus_bot/backtest/analysis/viewer.py").run()
        app.text_input[0].set_value(str(tmp_path)).run()
        assert not app.exception
        assert len(app.get("vega_lite_chart")) == 1

    def test_forecast_without_score_is_visible(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).parents[1] / "fixtures" / "backtest_legacy" / "cross_pollination_main" / "manifest.json"
        )
        (tmp_path / "manifest.json").write_text(fixture.read_text())
        (tmp_path / "run.json").write_text('{"arms":{"benchmarker":{"draws":1,"models":{"member":{}}}}}')
        entry = load_manifest(tmp_path / "manifest.json").questions[0]
        append_row(
            tmp_path / "calls.jsonl",
            CallRow(entry.question_id, entry.qtype, "benchmarker", "member", 1, "forecast_only", "", forecast=0.37),
        )
        app = AppTest.from_file(Path(__file__).parents[2] / "metaculus_bot/backtest/analysis/viewer.py").run()
        app.text_input[0].set_value(str(tmp_path)).run()
        app.selectbox[0].select(entry.question_id).run()
        assert not app.exception
        assert any("No scores are available" in item.value for item in app.info)
        assert any("0.37" in item.value for item in app.json)
