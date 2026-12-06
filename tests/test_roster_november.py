"""Pins for the forecaster configuration."""

from metaculus_bot.credit_telemetry import ROLE_METADATA_KEY
from metaculus_bot.llm_configs import FORECASTER_LLMS


def test_every_forecaster_carries_an_effort_and_a_forecaster_spend_role() -> None:
    for llm in FORECASTER_LLMS:
        assert llm.litellm_kwargs["reasoning"]["effort"]
        assert llm.litellm_kwargs["metadata"][ROLE_METADATA_KEY].startswith("forecaster:")
