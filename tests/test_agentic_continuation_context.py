from __future__ import annotations

import asyncio
from typing import Any

import pytest

from metaculus_bot.research.agentic.loop import run_agentic_loop
from tests.agentic_fakes import FakeLlm, loop_config, plan_call, response, tool_call, tool_spec


class TestContinuationContext:
    @pytest.mark.asyncio
    async def test_context_is_available_after_a_completed_step_without_a_ghost(self) -> None:
        config = loop_config(max_steps=1)
        result = await run_agentic_loop(
            "system", "brief", [], config, llm_call=FakeLlm([response(tool_calls=[plan_call()])])
        )

        assert result.continuation_context is not None
        assert result.continuation_context.driver_model == config.model
        assert result.continuation_context.messages == result.transcript
        assert result.continuation_context.tools_json

    @pytest.mark.asyncio
    async def test_deadline_supplies_a_result_for_cancelled_tool_calls(self) -> None:
        async def stalled(**_: Any) -> None:
            await asyncio.Event().wait()

        config = loop_config(wall_deadline_s=0.05, conclude_threshold_s=0.001)
        fake = FakeLlm([response(tool_calls=[plan_call()]), response(tool_calls=[tool_call("fetch1", "fetch")])])
        result = await run_agentic_loop(
            "system", "brief", [tool_spec("fetch", stalled, timeout_s=5)], config, llm_call=fake
        )

        assert result.telemetry.deadline_hit
        assert result.continuation_context is not None
        assert result.continuation_context.messages[-1] == {
            "role": "tool",
            "tool_call_id": "fetch1",
            "content": "Tool call cancelled.",
        }

    @pytest.mark.asyncio
    async def test_step_limit_does_not_end_with_an_unanswered_nudge(self) -> None:
        result = await run_agentic_loop(
            "system", "brief", [], loop_config(max_steps=1), llm_call=FakeLlm([response(content="thinking")])
        )
        assert result.continuation_context is not None
        assert result.continuation_context.messages[-1] == {"role": "assistant", "content": "thinking"}
