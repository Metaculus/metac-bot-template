"""Pinned model specifications for the cross-pollination experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from metaculus_bot.constants import (
    CROSS_POLLINATION_BENCH_DEEPSEEK_MODEL,
    CROSS_POLLINATION_BENCH_GLM_MODEL,
    CROSS_POLLINATION_BENCH_HAIKU_MODEL,
    CROSS_POLLINATION_BENCH_SONNET_MODEL,
)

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


BENCH_MODELS: tuple[BacktestModel, ...] = (
    BacktestModel(
        "haiku",
        CROSS_POLLINATION_BENCH_HAIKU_MODEL,
        "anthropic",
        "Anthropic",
        "shared",
        0.10,
        0.50,
        0.01,
        0.125,
        0.05,
        0.25,
        0.005,
        0.0625,
        {"effort": "medium"},
        64_000,
    ),
    BacktestModel(
        "deepseek",
        CROSS_POLLINATION_BENCH_DEEPSEEK_MODEL,
        "deepseek",
        "DeepSeek",
        "personal",
        0.15,
        0.60,
        0.003,
        None,
        0.075,
        0.30,
        0.0015,
        None,
        {"effort": "medium"},
        64_000,
    ),
    BacktestModel(
        "glm",
        CROSS_POLLINATION_BENCH_GLM_MODEL,
        "z-ai",
        "Z.AI",
        "personal",
        0.15,
        0.50,
        0.03,
        None,
        0.075,
        0.25,
        0.015,
        None,
        {"effort": "medium"},
        64_000,
    ),
)

# Keep Sonnet opt-in so adding a new research model does not silently change the established cross-pollination run.
SONNET_BENCH_MODEL = BacktestModel(
    "sonnet",
    CROSS_POLLINATION_BENCH_SONNET_MODEL,
    "anthropic",
    "Anthropic",
    "shared",
    2.0,
    10.0,
    0.10,
    2.50,
    1.0,
    5.0,
    0.05,
    1.25,
    {"effort": "medium"},
    64_000,
)
ALL_BENCH_MODELS: tuple[BacktestModel, ...] = (*BENCH_MODELS, SONNET_BENCH_MODEL)

REASONING: dict[str, str] = {"effort": "medium"}


def model_by_label(label: str) -> BacktestModel:
    for model in ALL_BENCH_MODELS:
        if model.label == label:
            return model
    raise ValueError(f"unknown cross-pollination model label {label!r}")


CHEAP_MODELS = BENCH_MODELS
SONNET_MODEL = SONNET_BENCH_MODEL
BenchModel = BacktestModel
