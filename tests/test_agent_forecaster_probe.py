"""Offline contract tests for the paid agent forecaster probe."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from forecasting_tools import BinaryQuestion, MetaculusQuestion
from litellm.types.utils import Choices, Message, ModelResponse, Usage

from metaculus_bot.llm_configs import ASTRA_FORECASTER, OPUS_FORECASTER, SOL_FORECASTER
from metaculus_bot.research import agentic_gap_fill
from metaculus_bot.research.agentic import llm as agentic_llm
from metaculus_bot.research.agentic.types import CallUsage, ContinuationContext, LoopConfig, LoopResult, LoopTelemetry
from scripts.probes.agent_forecaster_probe import (
    PRODUCTION_RESEARCH_FLAGS,
    _CallCapture,
    apply_production_research_flags,
    build_forecaster,
    load_question_by_post_id,
    load_question_by_qid,
    parse_args,
    run_question,
    run_questions,
)


class TestAgentForecasterProbe:
    def test_production_research_flags_default_on_and_explicit_values_win(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # apply_production_research_flags writes with setdefault, which delenv on an unset name cannot undo.
        monkeypatch.setattr(os, "environ", os.environ.copy())
        for name in PRODUCTION_RESEARCH_FLAGS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("NATIVE_SEARCH_ENABLED", "false")
        apply_production_research_flags()
        assert os.environ["GAP_FILL_V2_ENABLED"] == "true"
        assert os.environ["NATIVE_SEARCH_ENABLED"] == "false"

    def test_spend_gate_requires_explicit_acceptance(self) -> None:
        with pytest.raises(SystemExit):
            parse_args(["--qid", "12"])

    def test_args_accept_question_and_post_ids_and_loop_only_mode(self) -> None:
        args = parse_args(["--qid", "12", "--post-id", "34", "--loop-only", "--i-accept-spend"])

        assert args.qids == [12]
        assert args.post_ids == [34]
        assert args.loop_only is True
        assert args.max_usd is None

    def test_forecaster_is_nonpublishing_and_uses_the_selected_roster(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[dict[str, Any]] = []

        class FakeForecaster:
            def __init__(self, **kwargs: Any) -> None:
                calls.append(kwargs)

        monkeypatch.setattr("scripts.probes.agent_forecaster_probe.TemplateForecaster", FakeForecaster)

        build_forecaster(loop_only=True)
        assert calls[-1]["publish_reports_to_metaculus"] is False
        assert calls[-1]["is_benchmarking"] is False
        assert calls[-1]["llms"]["forecasters"] == [OPUS_FORECASTER]

        build_forecaster(loop_only=False)
        assert calls[-1]["llms"]["forecasters"] == [OPUS_FORECASTER, ASTRA_FORECASTER, SOL_FORECASTER]

    def test_question_ids_resolve_through_archived_url_or_post_endpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        question = BinaryQuestion(
            question_text="Will it happen?",
            page_url="https://www.metaculus.com/questions/34/",
            id_of_question=12,
            id_of_post=34,
        )
        (tmp_path / "12.jsonl").write_text(
            json.dumps({"qid": 12, "page_url": question.page_url, "timestamp": "2026-12-01"})
        )
        monkeypatch.setattr("scripts.probes.agent_forecaster_probe.record_source", lambda _: "artifact")
        monkeypatch.setattr(
            "scripts.probes.agent_forecaster_probe.MetaculusApi.get_question_by_url", lambda url: question
        )
        monkeypatch.setattr(
            "scripts.probes.agent_forecaster_probe.MetaculusApi.get_question_by_post_id", lambda post_id: question
        )

        assert load_question_by_qid(12, tmp_path) == question
        assert load_question_by_post_id(34) == question

    async def test_question_cap_stops_before_second_question(self, tmp_path: Path) -> None:
        questions = [
            BinaryQuestion(
                question_text=f"Question {index}", page_url=f"https://example.com/{index}", id_of_question=index
            )
            for index in (1, 2)
        ]
        started: list[int] = []

        class FakeBot:
            pass

        async def fake_question_runner(bot: Any, question: MetaculusQuestion) -> dict[str, Any]:
            assert question.id_of_question is not None
            started.append(question.id_of_question)
            return {
                "question_id": question.id_of_question,
                "total_spend_usd": 0.6,
                "comment": "# Comment",
                "peer_transcript": "## Research agent transcript",
            }

        result = await run_questions(
            FakeBot(),
            questions,
            output_dir=tmp_path,
            max_usd=0.5,
            question_runner=fake_question_runner,
        )

        assert started == [1]
        assert len(result["questions"]) == 1
        assert (tmp_path / "1.comment.txt").read_text() == "# Comment"
        assert json.loads((tmp_path / "probe.json").read_text())["total_spend_usd"] == 0.6

    async def test_question_metrics_capture_loop_continuation_and_role_spend(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        question = BinaryQuestion(
            question_text="Will it happen?",
            page_url="https://example.com/1",
            id_of_question=1,
            id_of_post=1,
        )
        telemetry = LoopTelemetry(
            steps=2,
            per_call_usage=[CallUsage(1, 100, 10, 20, 30, 2)],
            tool_calls=3,
            per_tool_counts={"run_python": 1},
            cache_read_tokens=20,
            cache_write_tokens=30,
            lint_rejections=1,
            provenance_rejections=2,
            wall_s=4.5,
        )

        async def unused_call(*args: Any, **kwargs: Any) -> Any:
            return None

        loop_result = LoopResult(
            findings_markdown="findings",
            telemetry=telemetry,
            transcript=[{"role": "assistant", "content": "Research evidence"}],
            continuation_context=ContinuationContext(
                messages=[], tools_json=[], llm_call=unused_call, driver_model="opus"
            ),
        )

        async def fake_loop(*args: Any, **kwargs: Any) -> LoopResult:
            return loop_result

        async def fake_completion(**kwargs: Any) -> ModelResponse:
            assert "messages" in kwargs  # litellm.acompletion is called with keyword arguments only
            return ModelResponse(
                choices=[Choices(message=Message(role="assistant", content="forecast"), finish_reason="stop", index=0)],
                usage=Usage(
                    prompt_tokens=100,
                    completion_tokens=25,
                    total_tokens=125,
                    prompt_tokens_details={"cached_tokens": 10},
                ),
            )

        class FakeBot:
            def __init__(self) -> None:
                self._forecaster_llms = [OPUS_FORECASTER]

            async def run_research_with_loop(self, *args: Any, **kwargs: Any) -> tuple[str, None]:
                return "research", None

            async def forecast_questions(self, questions: list[BinaryQuestion]) -> list[object]:
                await agentic_gap_fill.run_agentic_loop("system", "brief", [], LoopConfig(model="test"))
                await agentic_llm.acompletion(
                    model="openrouter/anthropic/claude-opus-5.5",
                    messages=[{"role": "user", "content": "Research is over; now forecast the question."}],
                )
                return [SimpleNamespace(explanation="# Comment", to_json=lambda: {"prediction": 0.6})]

        async def no_callback_drain(factory: Any) -> Any:
            return await factory()

        monkeypatch.setattr("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", fake_loop)
        monkeypatch.setattr("metaculus_bot.research.agentic.llm.acompletion", fake_completion)
        monkeypatch.setattr("scripts.probes.agent_forecaster_probe._forecast_with_callback_drain", no_callback_drain)
        monkeypatch.setattr("scripts.probes.agent_forecaster_probe.reset_role_spend", lambda: None)
        monkeypatch.setattr("scripts.probes.agent_forecaster_probe.log_role_spend", lambda: None)
        monkeypatch.setattr(
            "scripts.probes.agent_forecaster_probe.role_spend_rows",
            lambda: [SimpleNamespace(role="agent", key_alias="donated", usd=0.4, charged_usd=0.4, calls=1)],
        )

        result = await run_question(FakeBot(), question)  # type: ignore[arg-type]

        assert result["loop_telemetry"]["per_call_usage"][0]["prompt_tokens"] == 100
        assert result["loop_telemetry"]["steps"] == 2
        assert result["loop_telemetry"]["python_calls"] == 1
        assert result["loop_telemetry"]["output_tokens_per_step"] == []
        assert result["continuation_forecast"]["cache_read_tokens"] == 10
        assert result["peer_transcript_chars"] > 0
        assert result["dollars_by_role"][0]["role"] == "agent"
        assert result["mean_prediction"] == 0.6
        assert result["comment"] == "# Comment"

        async def fixed_result(bot: Any, question: MetaculusQuestion) -> dict[str, Any]:
            return result

        await run_questions(
            FakeBot(),
            [question],
            output_dir=tmp_path,
            max_usd=None,
            question_runner=fixed_result,
        )
        saved = json.loads((tmp_path / "probe.json").read_text())["questions"][0]
        assert saved["loop_telemetry"]["per_call_usage"][0]["tool_calls"] == 2
        assert saved["loop_telemetry"]["steps"] == 2
        assert saved["continuation_forecast"]["cache_read_tokens"] == 10
        assert saved["peer_transcript_file"] == "1.peer_transcript.txt"
        assert saved["comment_file"] == "1.comment.txt"
        assert (tmp_path / "1.peer_transcript.txt").read_text() == result["peer_transcript"]


class TestCallCapture:
    @pytest.mark.asyncio
    async def test_completion_wrapper_accepts_litellm_keyword_call(self) -> None:
        async def litellm_shaped(**kwargs: Any) -> ModelResponse:
            return ModelResponse(
                choices=[Choices(message=Message(role="assistant", content="ok"), finish_reason="stop", index=0)],
                usage=Usage(prompt_tokens=10, completion_tokens=7, total_tokens=17),
            )

        async def unused(*args: Any, **kwargs: Any) -> Any:
            return None

        capture = _CallCapture(SimpleNamespace(), unused, litellm_shaped, unused, unused)  # type: ignore[arg-type]
        await capture.capture_completion(
            model="openrouter/anthropic/claude-opus-5.5", messages=[{"role": "user", "content": "q"}], tools=[]
        )
        assert capture.turn_output_tokens == [7]
