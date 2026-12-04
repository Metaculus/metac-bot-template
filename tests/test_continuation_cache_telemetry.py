from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from metaculus_bot.forecaster import ContinuationForecaster
from metaculus_bot.member_forecast import continuation_cache_usage
from metaculus_bot.research.agentic.types import ContinuationContext, LoopTelemetry


class TestContinuationCacheTelemetry:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("usage", "expected"),
        [
            (
                {"prompt_tokens_details": {"cached_tokens": 31, "cache_write_tokens": 47}},
                {"cache_read_tokens": 31, "cache_write_tokens": 47},
            ),
            (
                {"cache_read_input_tokens": 53, "cache_creation_input_tokens": 59},
                {"cache_read_tokens": 53, "cache_write_tokens": 59},
            ),
        ],
    )
    async def test_continuation_usage_shapes_reach_member_telemetry(
        self, usage: dict[str, Any], expected: dict[str, int]
    ) -> None:
        async def llm_call(
            messages: list[dict[str, Any]],
            tools_json: list[dict[str, Any]] | None,
            /,
            *,
            tool_choice: str | None = None,
        ) -> Any:
            del messages, tools_json, tool_choice
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="forecast", tool_calls=None))],
                usage=usage,
            )

        telemetry = LoopTelemetry(steps=2)
        context = ContinuationContext(
            messages=[], tools_json=[], llm_call=llm_call, driver_model="claude-opus-5.5", telemetry=telemetry
        )
        token_usage = {"cache_read_tokens": 0, "cache_write_tokens": 0}
        token = continuation_cache_usage.set(token_usage)
        try:
            result = await ContinuationForecaster("claude-opus-5.5", context).invoke("question")
        finally:
            continuation_cache_usage.reset(token)

        assert result == "forecast"
        assert token_usage == expected
        assert telemetry.per_call_usage[0].step == 3
        assert telemetry.per_call_usage[0].cache_read_tokens == expected["cache_read_tokens"]
