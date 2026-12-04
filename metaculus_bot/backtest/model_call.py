from __future__ import annotations

import hashlib
import os
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

import litellm

from metaculus_bot.backtest.models import BacktestModel
from metaculus_bot.backtest.spend import (
    SpendMeter as SpendMeter,
)
from metaculus_bot.backtest.spend import (
    build_parser_llm as build_parser_llm,
)
from metaculus_bot.backtest.spend import (
    parser_ledger_usd as parser_ledger_usd,
)
from metaculus_bot.config import load_environment
from metaculus_bot.constants import (
    DONATED_OPENROUTER_KEY_ENABLED_ENV,
    OAI_ANTH_OPENROUTER_KEY_ENV,
    OPENROUTER_API_KEY_ENV,
)
from metaculus_bot.credit_telemetry import (
    DONATED_KEY_ALIAS,
    PERSONAL_KEY_ALIAS,
    TokenCounts,
    _CallUsage,
    _openrouter_call_usage,
    llm_call_metadata,
)

__all__ = ["SpendMeter", "build_parser_llm", "parser_ledger_usd"]

MAX_COMPLETION_TOKENS = 64_000
CALL_TIMEOUT_S = 480.0
CALL_RETRIES = 2
FORECASTER_ROLE = "cross_pollination_forecaster"
ERROR_TEXT_LIMIT = 500
ACCOUNT_REFUSAL_STATUSES = frozenset({401, 402, 403})
# An empty completion is a failed call: the ladder's LLM salvage rung once turned an empty GLM reply into a forecast.
EMPTY_REPLY_ERROR = "empty reply: the completion carried no text"


@dataclass(frozen=True)
class ModelReply:
    """One completion: its text, token counts, and reported charge."""

    text: str
    tokens: TokenCounts
    charged_usd: float | None


def charged_usd(usage: _CallUsage) -> float | None:
    """The money one call cost, following the production credit ledger's BYOK accounting."""
    if usage.cost_usd is None and usage.byok_upstream_usd is None:
        return None
    upstream = (usage.byok_upstream_usd or 0.0) if usage.is_byok else 0.0
    return (usage.cost_usd or 0.0) + upstream


def reply_from_response(response: Any) -> ModelReply:
    usage = _openrouter_call_usage(response)
    return ModelReply(
        text=response.choices[0].message.content or "", tokens=usage.tokens, charged_usd=charged_usd(usage)
    )


def personal_key_only_environment() -> str:
    """Load .env and remove the shared donated key before building any client."""
    load_environment()
    os.environ.pop(OAI_ANTH_OPENROUTER_KEY_ENV, None)
    os.environ[DONATED_OPENROUTER_KEY_ENABLED_ENV] = "false"
    api_key = os.getenv(OPENROUTER_API_KEY_ENV)
    if not api_key:
        raise ValueError(f"{OPENROUTER_API_KEY_ENV} must be set: this bench spends only the personal key")
    return api_key


CACHE_BREAKPOINT: dict[str, str] = {"type": "ephemeral"}


def _cached_prompt_block(prompt: str) -> dict[str, Any]:
    # In the 2026-11-25 smoke run, Haiku's one-block first call cached one token fewer than the same block inside
    # a two-block update (trailing newline trimmed on a request's last block), so every first update missed.
    return {"type": "text", "text": prompt.rstrip(), "cache_control": CACHE_BREAKPOINT}


def first_messages(prompt: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": [_cached_prompt_block(prompt)]}]


def follow_up_messages(prompt: str, update_block: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                _cached_prompt_block(prompt),
                {"type": "text", "text": update_block},
            ],
        }
    ]


def message_sha256(messages: list[dict[str, Any]]) -> str:
    block_texts = [block["text"] for message in messages for block in message["content"]]
    return hashlib.sha256("\0".join(block_texts).encode("utf-8")).hexdigest()


def session_id(question_id: int, model_label: str) -> str:
    return f"xpoll-{question_id}-{model_label}"


@dataclass(frozen=True)
class BacktestKeys:
    shared: str
    personal: str


def split_key_environment() -> BacktestKeys:
    load_environment()
    shared_key = os.getenv(OAI_ANTH_OPENROUTER_KEY_ENV)
    if not shared_key:
        raise ValueError(f"{OAI_ANTH_OPENROUTER_KEY_ENV} must be set for Haiku bench calls")
    personal_key = personal_key_only_environment()
    return BacktestKeys(shared=shared_key, personal=personal_key)


@dataclass(frozen=True)
class CallReply:
    reply: ModelReply
    usage: dict[str, Any]
    cache_write_tokens: int
    upstream_provider: str | None
    response_id: str | None
    started_utc: str
    finished_utc: str


BacktestModelCall = Callable[[list[dict[str, Any]], str], Awaitable[CallReply]]
bench_call_identity: ContextVar[tuple[int, str, int, str] | None] = ContextVar("bench_call_identity", default=None)


def key_alias(model: BacktestModel) -> str:
    return DONATED_KEY_ALIAS if model.key_route == "shared" else PERSONAL_KEY_ALIAS


def build_bench_model_call(
    model: BacktestModel, keys: BacktestKeys, *, api_base: str | None = None
) -> BacktestModelCall:
    api_key = keys.shared if model.key_route == "shared" else keys.personal
    kwargs: dict[str, Any] = {
        "model": f"openrouter/{model.slug}",
        "api_key": api_key,
        "max_tokens": model.max_tokens,
        "timeout": CALL_TIMEOUT_S,
        "num_retries": CALL_RETRIES,
        "reasoning": model.reasoning,
        "extra_body": {"provider": {"only": [model.provider_only]}},
        "metadata": llm_call_metadata(FORECASTER_ROLE, key_alias(model)),
    }
    if api_base is not None:
        kwargs["api_base"] = api_base

    async def call(messages: list[dict[str, Any]], session: str) -> CallReply:
        started_utc = datetime.now(UTC).isoformat()
        response = cast(
            Any,
            await litellm.acompletion(
                messages=messages,
                extra_body={**kwargs["extra_body"], "session_id": session},
                **{key: value for key, value in kwargs.items() if key != "extra_body"},
            ),
        )
        finished_utc = datetime.now(UTC).isoformat()
        usage = response.usage.model_dump()
        prompt_details = usage.get("prompt_tokens_details") or {}
        return CallReply(
            reply=reply_from_response(response),
            usage=usage,
            cache_write_tokens=prompt_details.get("cache_write_tokens") or 0,
            upstream_provider=getattr(response, "provider", None),
            response_id=getattr(response, "id", None),
            started_utc=started_utc,
            finished_utc=finished_utc,
        )

    return call


BenchReply = CallReply
BenchKeys = BacktestKeys
BenchModel = BacktestModel
BenchModelCall = Callable[[list[dict[str, Any]], str], Awaitable[CallReply]]
update_messages = follow_up_messages
