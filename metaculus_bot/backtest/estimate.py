"""Estimate outstanding experiment calls at uncached prices."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import ceil

import metaculus_bot.backtest.runner as runner
from metaculus_bot.backtest.batch_call import MAX_REQUESTS_PER_BATCH
from metaculus_bot.backtest.experiment import Arm, ArmSkip
from metaculus_bot.backtest.manifest import QuestionContext, render_in_question_clock
from metaculus_bot.backtest.model_call import CallKey, custom_id, message_sha256
from metaculus_bot.backtest.models import BacktestModel
from metaculus_bot.backtest.prompting import count_tokens, render_prompt
from metaculus_bot.backtest.run_dir import CallRow


@dataclass(frozen=True)
class PlanEstimate:
    n_calls: int
    n_reused: int
    usd_by_model: dict[str, float]
    uncached_usd: float
    n_batches: int


@dataclass(frozen=True)
class _Inputs:
    models: Sequence[BacktestModel]
    arms: Sequence[Arm]
    saved: Mapping[CallKey, CallRow]
    recovered_ids: frozenset[str]
    answer_tokens: int
    frozen: frozenset[tuple[int, str, int]]


def _tokens_for_call(
    context: QuestionContext, arm: Arm, model: BacktestModel, draw: int, *, inputs: _Inputs
) -> tuple[int | None, bool]:
    key = CallKey(context.entry.question_id, arm.name, model.label, draw)
    row = inputs.saved.get(key)
    if row is None and (key.question_id, key.arm, key.draw) in inputs.frozen:
        return None, True
    if row and runner._kept(key, row, inputs.saved, inputs.arms, frozen=inputs.frozen):
        return None, True
    parents = runner._parents(context, arm, draw, inputs.models, saved=inputs.saved)
    if any((parent, model.label) not in parents for parent in arm.depends_on):
        prompt = render_in_question_clock(context, render_prompt)
        return count_tokens(model.slug, prompt) + inputs.answer_tokens * len(inputs.models), False
    request = runner._request(context, arm, model, draw, parents=parents)
    if isinstance(request, ArmSkip):
        return None, False
    if custom_id(key, message_sha256(request.messages)) in inputs.recovered_ids:
        return None, True
    return count_tokens(model.slug, json.dumps(request.messages)), False


def estimate_plan(
    contexts: Sequence[QuestionContext],
    arms: Sequence[Arm],
    models: Sequence[BacktestModel],
    saved: Mapping[CallKey, CallRow],
    *,
    output_tokens: int,
    answer_tokens: int,
    batch_api: bool,
    recovered_ids: frozenset[str] = frozenset(),
    selected_names: frozenset[str] | None = None,
    frozen: frozenset[tuple[int, str, int]] = frozenset(),
    max_draw: int | None = None,
) -> PlanEstimate:
    if max_draw is not None and max_draw < 1:
        raise ValueError("max_draw must be positive")
    costs = {model.label: 0.0 for model in models}
    n_calls = reused = n_batches = 0
    inputs = _Inputs(models, arms, saved, recovered_ids, answer_tokens, frozen)
    for round_arms in runner.arm_rounds(arms):
        active = [arm for arm in round_arms if selected_names is None or arm.name in selected_names]
        for model in models:
            count = 0
            input_price = model.batch_input_usd_per_m if batch_api else model.input_usd_per_m
            output_price = model.batch_output_usd_per_m if batch_api else model.output_usd_per_m
            if input_price is None or output_price is None:
                raise ValueError(f"model {model.label} has no batch variant")
            choices = (
                (context, arm, draw)
                for context, arm in product(contexts, active)
                for draw in range(1, min(arm.draws, max_draw or arm.draws) + 1)
            )
            for context, arm, draw in choices:
                input_tokens, is_reused = _tokens_for_call(context, arm, model, draw, inputs=inputs)
                reused += int(is_reused)
                if input_tokens is None:
                    continue
                costs[model.label] += (input_tokens * input_price + output_tokens * output_price) / 1_000_000
                n_calls += 1
                count += 1
            if batch_api:
                n_batches += ceil(count / MAX_REQUESTS_PER_BATCH)
    return PlanEstimate(n_calls, reused, costs, sum(costs.values()), n_batches)
