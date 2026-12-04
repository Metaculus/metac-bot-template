"""Pins for the forecaster configuration."""

from metaculus_bot.credit_telemetry import ROLE_METADATA_KEY
from metaculus_bot.llm_configs import FORECASTER_LLMS


def test_three_forecasters_have_their_effort_and_spend_roles() -> None:
    assert len(FORECASTER_LLMS) == 3
    efforts = {llm.model: llm.litellm_kwargs["reasoning"]["effort"] for llm in FORECASTER_LLMS}
    assert efforts == {
        "openrouter/openai/gpt-6.1-sol": "high",
        "openrouter/anthropic/claude-opus-5.5": "medium",
        "openrouter/openai/gpt-6.2-astra": "high",
    }
    roles = [llm.litellm_kwargs["metadata"][ROLE_METADATA_KEY] for llm in FORECASTER_LLMS]
    assert roles == ["forecaster:openai", "forecaster:anthropic", "forecaster:openai"]
