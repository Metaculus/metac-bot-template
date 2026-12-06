from unittest.mock import AsyncMock

import pytest

from metaculus_bot.research.agentic import loop, python_tool
from metaculus_bot.research.agentic.dispatch import _AdmittedCalls, _append_tool_messages
from metaculus_bot.research.agentic.loop_state import _LoopState, _ToolCall, _ToolExecutionResult
from metaculus_bot.research.agentic.tool_schemas import _INTERNAL_TOOL_NAMES
from metaculus_bot.research.agentic.tools import build_gap_fill_tools
from metaculus_bot.research.agentic.types import ToolOutcome
from tests.agentic_fakes import FakeLlm, loop_config, plan_call, response, tool_call


class TestStoredResultCap:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["ok", "error"])
    async def test_registered_and_internal_tools(self, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
        specs = {spec.name: spec for spec in build_gap_fill_tools("topic")}
        names = [*specs, *_INTERNAL_TOOL_NAMES]
        config = loop_config(max_result_chars=8000)
        state = _LoopState(messages=[], started_at_s=0, deadline_at_s=100)
        monkeypatch.setattr(
            loop, "_run_tool_handler", AsyncMock(return_value=ToolOutcome(content_markdown="x" * 20000, status=status))
        )
        calls = [_ToolCall(str(index), name, "{}") for index, name in enumerate(names)]
        results = [await loop._execute_one_tool_call(call, specs, state, config, now=lambda: 0) for call in calls]
        admitted = _AdmittedCalls(calls, set(), set(), set())
        _append_tool_messages(calls, admitted, results, state=state, config=config, budget_line="\n[budget]")
        assert len(state.messages) == len(names)
        assert all(len(message["content"]) <= config.max_result_chars for message in state.messages)
        assert all("truncated" in message["content"] for message in state.messages)

    def test_final_wrapper_caps_oversized_content(self) -> None:
        config = loop_config(max_result_chars=8000)
        state = _LoopState(messages=[], started_at_s=0, deadline_at_s=100)
        call = _ToolCall("1", "run_python", "{}")
        result = _ToolExecutionResult(tool_call_id="1", tool_name="run_python", content="x" * 20000)
        _append_tool_messages(
            [call],
            _AdmittedCalls([call], set(), set(), set()),
            [result],
            state=state,
            config=config,
            budget_line="\n[budget]",
        )
        assert len(state.messages[0]["content"]) <= config.max_result_chars

    @pytest.mark.asyncio
    async def test_real_python_output_is_capped_in_transcript(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(python_tool, "namespaces_available", lambda: False)
        llm = FakeLlm(
            [
                response(tool_calls=[plan_call()]),
                response(
                    tool_calls=[tool_call("python", "run_python", {"code": "print('x' * 20000)", "input_files": []})]
                ),
                response(tool_calls=[tool_call("done", "conclude", {})]),
            ]
        )
        config = loop_config(max_result_chars=2000, max_conclude_gate_rejections=0, wall_deadline_s=10)
        result = await loop.run_agentic_loop("system", "brief", build_gap_fill_tools("topic"), config, llm_call=llm)
        python_message = next(message for message in result.transcript if message.get("tool_call_id") == "python")
        assert len(python_message["content"]) <= config.max_result_chars
        assert "truncated" in python_message["content"]
