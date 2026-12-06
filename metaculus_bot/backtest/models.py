"""Backtest model specifications and the production roster adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from metaculus_bot.constants import (
    CROSS_POLLINATION_BENCH_DEEPSEEK_MODEL,
    CROSS_POLLINATION_BENCH_GLM_MODEL,
    CROSS_POLLINATION_BENCH_HAIKU_MODEL,
    CROSS_POLLINATION_BENCH_SONNET_MODEL,
)
from metaculus_bot.llm_configs import FORECASTER_BACKTEST_ROUTES, FORECASTER_LLMS, forecaster_display_name

KeyRoute = Literal["shared", "personal"]


@dataclass(frozen=True)
class BacktestModel:
    label: str
    slug: str
    provider_only: str
    upstream_provider: str
    key_route: KeyRoute
    input_usd_per_m: float
    output_usd_per_m: float
    cache_read_usd_per_m: float
    cache_write_usd_per_m: float | None
    batch_input_usd_per_m: float | None
    batch_output_usd_per_m: float | None
    batch_cache_read_usd_per_m: float | None
    batch_cache_write_usd_per_m: float | None
    reasoning: dict[str, str]
    max_tokens: int


CHEAP_MODELS: tuple[BacktestModel, ...] = (
    BacktestModel(
        label="haiku",
        slug=CROSS_POLLINATION_BENCH_HAIKU_MODEL,
        provider_only="anthropic",
        upstream_provider="Anthropic",
        key_route="shared",
        input_usd_per_m=0.10,
        output_usd_per_m=0.50,
        cache_read_usd_per_m=0.01,
        cache_write_usd_per_m=0.125,
        batch_input_usd_per_m=0.05,
        batch_output_usd_per_m=0.25,
        batch_cache_read_usd_per_m=0.005,
        batch_cache_write_usd_per_m=0.0625,
        reasoning={"effort": "medium"},
        max_tokens=64_000,
    ),
    BacktestModel(
        label="deepseek",
        slug=CROSS_POLLINATION_BENCH_DEEPSEEK_MODEL,
        provider_only="deepseek",
        upstream_provider="DeepSeek",
        key_route="personal",
        input_usd_per_m=0.15,
        output_usd_per_m=0.60,
        cache_read_usd_per_m=0.003,
        cache_write_usd_per_m=None,
        batch_input_usd_per_m=0.075,
        batch_output_usd_per_m=0.30,
        batch_cache_read_usd_per_m=0.0015,
        batch_cache_write_usd_per_m=None,
        reasoning={"effort": "medium"},
        max_tokens=64_000,
    ),
    BacktestModel(
        label="glm",
        slug=CROSS_POLLINATION_BENCH_GLM_MODEL,
        provider_only="z-ai",
        upstream_provider="Z.AI",
        key_route="personal",
        input_usd_per_m=0.15,
        output_usd_per_m=0.50,
        cache_read_usd_per_m=0.03,
        cache_write_usd_per_m=None,
        batch_input_usd_per_m=0.075,
        batch_output_usd_per_m=0.25,
        batch_cache_read_usd_per_m=0.015,
        batch_cache_write_usd_per_m=None,
        reasoning={"effort": "medium"},
        max_tokens=64_000,
    ),
)

# Keep Sonnet opt-in so adding a new research model does not silently change the established cross-pollination run.
SONNET_MODEL = BacktestModel(
    label="sonnet",
    slug=CROSS_POLLINATION_BENCH_SONNET_MODEL,
    provider_only="anthropic",
    upstream_provider="Anthropic",
    key_route="shared",
    input_usd_per_m=2.0,
    output_usd_per_m=10.0,
    cache_read_usd_per_m=0.10,
    cache_write_usd_per_m=2.50,
    batch_input_usd_per_m=1.0,
    batch_output_usd_per_m=5.0,
    batch_cache_read_usd_per_m=0.05,
    batch_cache_write_usd_per_m=1.25,
    reasoning={"effort": "medium"},
    max_tokens=64_000,
)
ALL_CHEAP_AND_SONNET_MODELS: tuple[BacktestModel, ...] = (*CHEAP_MODELS, SONNET_MODEL)


def production_roster_models() -> tuple[BacktestModel, ...]:
    models = []
    for llm in FORECASTER_LLMS:
        slug = llm.model.removeprefix("openrouter/")
        models.append(
            BacktestModel(
                label=forecaster_display_name(llm),
                slug=slug,
                reasoning=llm.litellm_kwargs["reasoning"],
                max_tokens=llm.litellm_kwargs["max_tokens"],
                **FORECASTER_BACKTEST_ROUTES[slug],
            )
        )
    return tuple(models)


def model_by_label(label: str) -> BacktestModel:
    for model in (*ALL_CHEAP_AND_SONNET_MODELS, *production_roster_models()):
        if model.label == label:
            return model
    raise ValueError(f"unknown backtest model label {label!r}")
