"""Production backtests follow the configured production roster."""

import httpx

from metaculus_bot.backtest.batch_call import BatchCoordinator
from metaculus_bot.backtest.model_call import CallKey, PlannedCall, first_messages, message_sha256
from metaculus_bot.backtest.models import production_roster_models
from metaculus_bot.backtest.spend import InvocationBudget
from metaculus_bot.llm_configs import FORECASTER_BACKTEST_ROUTES, FORECASTER_LLMS
from tests.backtest.backtest_fakes import FakeBatchServer


def test_production_roster_models_cover_llm_configs() -> None:
    models = production_roster_models()
    assert {llm.model.removeprefix("openrouter/") for llm in FORECASTER_LLMS} == set(FORECASTER_BACKTEST_ROUTES)
    assert len(models) == len(FORECASTER_LLMS)
    for model, llm in zip(models, FORECASTER_LLMS, strict=True):
        assert model.slug == llm.model.removeprefix("openrouter/")
        assert model.reasoning == llm.litellm_kwargs["reasoning"]
        assert model.max_tokens == llm.litellm_kwargs["max_tokens"]


def test_production_roster_models_have_batch_prices() -> None:
    for model in production_roster_models():
        assert model.batch_input_usd_per_m is not None
        assert model.batch_output_usd_per_m is not None
        assert model.batch_cache_read_usd_per_m is not None
        assert model.batch_cache_write_usd_per_m is not None


async def test_batch_body_uses_model_reasoning_and_max_tokens(tmp_path) -> None:
    model = production_roster_models()[0]
    messages = first_messages("Question")
    call = PlannedCall(
        CallKey(1, "production_prompt", model.label, 1), messages, message_sha256(messages), "session", {}
    )
    server = FakeBatchServer()
    coordinator = BatchCoordinator(
        model,
        api_key="fake",
        budget=InvocationBudget(10),
        run_dir=tmp_path,
        output_tokens=100,
        client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
        poll_interval=0,
    )
    await coordinator.run([call])
    body = next(iter(server.batches.values()))["requests"][0]["body"]
    assert body["reasoning"] == model.reasoning
    assert body["max_tokens"] == model.max_tokens
