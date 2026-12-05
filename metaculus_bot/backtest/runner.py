"""Plan and execute experiment arms in dependency order."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import openai

import metaculus_bot.backtest.estimate as estimate
from metaculus_bot.backtest.batch_call import BatchCoordinator, BatchError, outstanding_batches, recoverable_ids
from metaculus_bot.backtest.experiment import Arm, ArmRequest, ArmSkip, Experiment
from metaculus_bot.backtest.manifest import QuestionContext, build_contexts, load_manifest, render_in_question_clock
from metaculus_bot.backtest.model_call import (
    CALL_RETRIES,
    CALL_TIMEOUT_S,
    CallKey,
    CallReply,
    PlannedCall,
    key_alias,
    load_keys,
    message_sha256,
    session_id,
    sync_call,
)
from metaculus_bot.backtest.models import BacktestModel
from metaculus_bot.backtest.prompting import count_tokens
from metaculus_bot.backtest.reply_scoring import score_reply
from metaculus_bot.backtest.run_dir import (
    CallRow,
    RunLock,
    append_row,
    load_rows,
    read_run_meta,
    row_key,
    run_logging,
    write_run_meta,
)
from metaculus_bot.backtest.spend import InvocationBudget, _read_records, build_parser_llm, parser_ledger_usd
from metaculus_bot.credit_telemetry import drain_litellm_callbacks, install_role_spend_tracker
from metaculus_bot.exceptions import UnitMismatchError, ValueExtractionError


def arm_rounds(arms: Sequence[Arm]) -> list[list[Arm]]:
    by_name = {arm.name: arm for arm in arms}
    if len(by_name) != len(arms):
        raise ValueError("duplicate arm name")
    for arm in arms:
        if arm.draws < 1:
            raise ValueError(f"arm {arm.name} has no draws")
        for parent in arm.depends_on:
            if parent not in by_name:
                raise ValueError(f"unknown parent arm {parent}")
            if by_name[parent].draws < arm.draws:
                raise ValueError(f"parent arm {parent} has fewer draws than {arm.name}")
    remaining = list(arms)
    completed: set[str] = set()
    rounds: list[list[Arm]] = []
    while remaining:
        ready = [arm for arm in remaining if set(arm.depends_on) <= completed]
        if not ready:
            raise ValueError("arm dependency cycle")
        rounds.append(ready)
        completed.update(arm.name for arm in ready)
        remaining = [arm for arm in remaining if arm.name not in completed]
    return rounds


@dataclass(frozen=True)
class RunOptions:
    experiment: Experiment
    arm_names: tuple[str, ...]
    models: tuple[BacktestModel, ...]
    question_ids: tuple[int, ...] | None
    batch_api: bool
    budget_usd: float
    output_tokens: int
    question_concurrency: int
    max_draw: int | None = None


@dataclass(frozen=True)
class RoundPlan:
    calls: list[PlannedCall]
    skips: list[CallRow]
    reused: int


def _request(
    context: QuestionContext, arm: Arm, model: BacktestModel, draw: int, *, parents: Mapping[tuple[str, str], CallRow]
) -> ArmRequest | ArmSkip:
    result: list[ArmRequest | ArmSkip] = []

    def render(_question: Any, _research: str) -> str:
        result.append(arm.build_request(context, model, draw, parents))
        return ""

    render_in_question_clock(context, render)
    return result[0]


def _parents(
    context: QuestionContext, arm: Arm, draw: int, models: Sequence[BacktestModel], *, saved: Mapping[CallKey, CallRow]
) -> dict[tuple[str, str], CallRow]:
    return {
        (parent, model.label): row
        for parent in arm.depends_on
        for model in models
        if (row := saved.get(CallKey(context.entry.question_id, parent, model.label, draw))) is not None
        and row.status == "scored"
    }


def _kept(
    key: CallKey,
    row: CallRow,
    saved: Mapping[CallKey, CallRow],
    arms: Sequence[Arm],
    *,
    frozen: frozenset[tuple[int, str, int]] = frozenset(),
) -> bool:
    if row.reply_text and row.reply_text.strip():
        return True
    if (key.question_id, key.arm, key.draw) in frozen:
        return True
    if row.status in {"skipped_no_peers", "skipped_parent_unscored", "skipped_not_applicable"}:
        return False
    empty_reply = row.reply_text is not None and not row.reply_text.strip()
    if not empty_reply and row.status not in {"api_error", "skipped_spend_cap"}:
        return row.status != "reply_received"
    dependent_names = {arm.name for arm in arms if key.arm in arm.depends_on}
    return any(
        other.question_id == key.question_id
        and other.draw == key.draw
        and other.arm in dependent_names
        and item.status
        not in {"skipped_spend_cap", "skipped_no_peers", "skipped_parent_unscored", "skipped_not_applicable"}
        for other, item in saved.items()
    )


def plan_round(
    contexts: Sequence[QuestionContext],
    arms: Sequence[Arm],
    models: Sequence[BacktestModel],
    saved: Mapping[CallKey, CallRow],
    *,
    all_arms: Sequence[Arm] | None = None,
    frozen: frozenset[tuple[int, str, int]] = frozenset(),
    save_prompt: Callable[[CallKey, ArmRequest], None] | None = None,
    recovering: frozenset[CallKey] = frozenset(),
    max_draw: int | None = None,
) -> RoundPlan:
    calls: list[PlannedCall] = []
    skips: list[CallRow] = []
    reused = 0
    choices = (
        (context, arm, model, draw)
        for context, arm, model in product(contexts, arms, models)
        for draw in range(1, min(arm.draws, max_draw if max_draw is not None else arm.draws) + 1)
    )
    for context, arm, model, draw in choices:
        key = CallKey(context.entry.question_id, arm.name, model.label, draw)
        existing = saved.get(key)
        if (
            (existing is None or not (existing.reply_text and existing.reply_text.strip()))
            and (key.question_id, key.arm, key.draw) in frozen
            and key not in recovering
        ):
            reused += 1
            continue
        parents = _parents(context, arm, draw, models, saved=saved)
        if any((parent, model.label) not in parents for parent in arm.depends_on):
            old_row = saved.get(key)
            if old_row is not None and old_row.reply_text and old_row.reply_text.strip():
                reused += 1
                continue
            skips.append(
                CallRow(
                    key.question_id,
                    context.entry.qtype,
                    key.arm,
                    key.model,
                    draw,
                    "skipped_parent_unscored",
                    "",
                )
            )
            continue
        request = _request(context, arm, model, draw, parents=parents)
        if isinstance(request, ArmSkip):
            old = saved.get(key)
            if old is not None and old.reply_text and old.reply_text.strip():
                raise ValueError(f"question {key.question_id}: prompt changed for {key.arm}")
            skips.append(CallRow(key.question_id, context.entry.qtype, key.arm, key.model, draw, request.status, ""))
            continue
        if save_prompt is not None:
            save_prompt(key, request)
        digest = message_sha256(request.messages)
        old = saved.get(key)
        if old is not None and key not in recovering and _kept(key, old, saved, all_arms or arms, frozen=frozen):
            if old.prompt_sha256 != digest:
                raise ValueError(f"question {key.question_id}: prompt changed for {key.arm}")
            reused += 1
        else:
            calls.append(
                PlannedCall(key, request.messages, digest, session_id(key.question_id, key.model), request.extra)
            )
    return RoundPlan(calls, skips, reused)


def _model_metadata(model: BacktestModel, batch_api: bool) -> dict[str, Any]:
    return {
        "slug": model.slug,
        "provider_pin": model.provider_only,
        "key_route": model.key_route,
        "reasoning": model.reasoning,
        "max_tokens": model.max_tokens,
        "batch_api": batch_api,
        "timeout_s": CALL_TIMEOUT_S,
        "retries": CALL_RETRIES,
    }


logger = logging.getLogger(__name__)


class _ExperimentRunner:
    def __init__(
        self,
        run_dir: Path,
        options: RunOptions,
        *,
        model_call: Callable[..., Any],
        batch_factory: Callable[..., Any],
        parser_factory: Callable[..., Any],
    ) -> None:
        if options.question_concurrency < 1:
            raise ValueError("question_concurrency must be positive")
        if options.max_draw is not None and options.max_draw < 1:
            raise ValueError("max_draw must be positive")
        self.run_dir, self.options = run_dir, options
        self.model_call, self.batch_factory, self.parser_factory = model_call, batch_factory, parser_factory
        self.path = run_dir / "calls.jsonl"
        self.arms = {arm.name: arm for arm in options.experiment.arms}
        self.rounds = arm_rounds(options.experiment.arms)
        self.selected = set(options.arm_names)
        self.saved = {row_key(row): row for row in load_rows(self.path)}
        self.meta = read_run_meta(run_dir)
        self.budget = InvocationBudget(options.budget_usd, parser_start_usd=parser_ledger_usd())
        self.models = {model.label: model for model in options.models}
        manifest = load_manifest(run_dir / "manifest.json")
        self.contexts = build_contexts(manifest, Path(manifest.archive_dir))
        if options.question_ids is not None:
            self.contexts = [context for context in self.contexts if context.entry.question_id in options.question_ids]
            if {context.entry.question_id for context in self.contexts} != set(options.question_ids):
                raise ValueError("selected question absent from manifest")
        self.context_by_id = {context.entry.question_id: context for context in self.contexts}
        self.keys: Any = None
        self.parsers: dict[str, Any] = {}
        self.round_frozen: frozenset[tuple[int, str, int]] = frozenset()

    def validate_metadata(self) -> None:
        if self.selected - self.arms.keys():
            raise ValueError("unknown selected arm")
        self.meta.setdefault("format_version", 2)
        self.meta.setdefault("label", self.run_dir.name)
        arm_meta = self.meta.setdefault("arms", {})
        participants = self.meta.setdefault("participants", {})
        for name in self.selected:
            arm = self.arms[name]
            for parent in arm.depends_on:
                if parent not in self.selected and not any(key.arm == parent for key in self.saved):
                    raise ValueError(f"parent arm {parent} absent")
            entry = arm_meta.setdefault(name, {"draws": arm.draws, "models": {}})
            entry["draws"] = max(entry.get("draws", 0), arm.draws)
            if "depends_on" in entry and entry["depends_on"] != list(arm.depends_on):
                raise ValueError(f"arm {name} dependencies changed")
            entry["depends_on"] = list(arm.depends_on)
            for model in self.options.models:
                current = _model_metadata(model, self.options.batch_api)
                prior = entry["models"].get(model.label)
                # Settings recorded by an invocation that saved no rows (a rejected batch) bind nothing.
                has_rows = any(key.arm == name and key.model == model.label for key in self.saved)
                if prior is not None and prior != current and has_rows:
                    raise ValueError(f"arm {name} model metadata changed")
                entry["models"][model.label] = current
            if arm.depends_on:
                labels = [model.label for model in self.options.models]
                if name in participants and participants[name] != labels:
                    raise ValueError(f"arm {name} participants changed")
                participants[name] = labels

    def frozen_parents(self) -> frozenset[tuple[int, str, int]]:
        dependencies = {name: entry.get("depends_on", []) for name, entry in self.meta.get("arms", {}).items()}
        dispatched = [
            (key.question_id, key.arm, key.draw)
            for key, row in self.saved.items()
            if row.status
            not in {"skipped_spend_cap", "skipped_no_peers", "skipped_parent_unscored", "skipped_not_applicable"}
        ]
        for record in _read_records(self.run_dir / "batches.jsonl"):
            if record.get("event") == "intent" or ("batch_id" in record and "estimate" in record):
                dispatched.extend(
                    (item["key"]["question_id"], item["key"]["arm"], item["key"]["draw"])
                    for item in record.get("calls", [])
                )
        return frozenset(
            (question, parent, draw) for question, arm, draw in dispatched for parent in dependencies.get(arm, [])
        )

    def outstanding_prompts(self) -> dict[CallKey, str]:
        journal = self.run_dir / "batches.jsonl"
        recoverable = outstanding_batches(journal)
        outstanding = {}
        for record in _read_records(journal):
            for item in record.get("calls", []):
                if item["custom_id"] in recoverable:
                    key = CallKey(**item["key"])
                    if not self.options.batch_api and key.model in self.models and key.arm in self.selected:
                        batch_id = recoverable[item["custom_id"]]
                        raise BatchError(f"batch {batch_id} has uncollected results; resume with --batch-api")
                    outstanding[key] = item["prompt_sha256"]
        return outstanding

    def validate_arm_prompts(self, arm: Arm, outstanding: Mapping[CallKey, str]) -> None:
        pending = {
            row.question_id
            for row in self.saved.values()
            if row.status == "reply_received" and row.arm in arm.depends_on and row.model in self.models
        }
        contexts = [context for context in self.contexts if context.entry.question_id not in pending]
        plan = plan_round(
            contexts,
            [arm],
            self.options.models,
            self.saved,
            all_arms=self.options.experiment.arms,
            frozen=self.frozen_parents(),
            recovering=frozenset(outstanding),
            max_draw=self.options.max_draw,
        )
        for call in plan.calls:
            if call.key in outstanding and outstanding[call.key] != call.prompt_sha256:
                raise ValueError(f"question {call.key.question_id}: prompt changed for {call.key.arm}")
        for row in plan.skips:
            if row_key(row) in outstanding:
                raise ValueError(f"question {row.question_id}: prompt changed for {row.arm}")

    def validate_prompts(self) -> None:
        outstanding = self.outstanding_prompts()
        for round_arms in self.rounds:
            for arm in round_arms:
                if arm.name in self.selected:
                    self.validate_arm_prompts(arm, outstanding)
        for treatment, reference in self.options.experiment.default_comparisons:
            if treatment in self.selected:
                self.validate_reference(self.arms[reference])

    def validate_reference(self, arm: Arm) -> None:
        for model in self.options.models:
            missing = 0
            for context in self.contexts:
                for draw in range(1, arm.draws + 1):
                    key = CallKey(context.entry.question_id, arm.name, model.label, draw)
                    row = self.saved.get(key)
                    if row is None or row.status != "scored":
                        missing += 1
                    if row is None:
                        continue
                    parents = _parents(context, arm, draw, self.options.models, saved=self.saved)
                    request = _request(context, arm, model, draw, parents=parents)
                    if (
                        row.reply_text
                        and row.reply_text.strip()
                        and (isinstance(request, ArmSkip) or row.prompt_sha256 != message_sha256(request.messages))
                    ):
                        raise ValueError(f"question {key.question_id}: reference prompt changed for {arm.name}")
            logger.warning("%s: %s missing reference draws", model.label, missing)

    def prepare(self) -> bool:
        self.validate_metadata()
        self.validate_prompts()
        recovered = recoverable_ids(self.run_dir / "batches.jsonl") if self.options.batch_api else frozenset()
        projected = estimate.estimate_plan(
            self.contexts,
            self.options.experiment.arms,
            self.options.models,
            self.saved,
            output_tokens=self.options.output_tokens,
            answer_tokens=self.options.output_tokens,
            batch_api=self.options.batch_api,
            selected_names=frozenset(self.selected),
            recovered_ids=recovered,
            frozen=self.frozen_parents(),
            max_draw=self.options.max_draw,
        )
        if projected.uncached_usd > self.options.budget_usd and not recovered:
            return False
        install_role_spend_tracker()
        self.keys = load_keys(self.options.models)
        self.parsers = {model.label: self.parser_factory(model.slug) for model in self.options.models}
        write_run_meta(self.run_dir, self.meta)
        return True

    async def score(self, row: CallRow) -> None:
        context = self.context_by_id[row.question_id]
        try:
            scored = await score_reply(
                context.question,
                context.resolution,
                row.reply_text or "",
                self.parsers[row.model],
                model_name=self.models[row.model].slug,
                resolve_discrete_vote=self.options.experiment.ensemble_method == "production",
            )
        except ValueExtractionError as exc:
            row.status, row.error = "extraction_failed", str(exc)
        except UnitMismatchError as exc:
            row.status, row.error = "unit_mismatch", str(exc)
        except ValueError as exc:
            row.status, row.error = "build_failed", str(exc)
        else:
            row.discrete_vote = scored.discrete_vote
            row.status, row.score = "scored", scored.score
            row.forecast = scored.cdf if scored.cdf is not None else scored.forecast
            row.stated_percentiles, row.rung, row.block_present = (
                scored.stated_percentiles,
                scored.rung,
                scored.block_present,
            )
        await drain_litellm_callbacks()
        append_row(self.path, row)
        self.saved[row_key(row)] = row

    async def batch_results(self, calls: list[PlannedCall]) -> dict[CallKey, CallReply | BatchError]:
        results: dict[CallKey, CallReply | BatchError] = {}
        for model in self.options.models:
            model_calls = [call for call in calls if call.key.model == model.label]
            if not model_calls:
                continue
            api_key = self.keys.shared if model.key_route == "shared" else self.keys.personal
            coordinator = self.batch_factory(
                model,
                api_key=api_key,
                budget=self.budget,
                run_dir=self.run_dir,
                output_tokens=self.options.output_tokens,
            )
            calls_by_key = {call.key: call for call in model_calls}

            async def persist(
                batch_results: dict[CallKey, CallReply | BatchError],
                calls_by_key: dict[CallKey, PlannedCall] = calls_by_key,
            ) -> None:
                for key in batch_results:
                    await self.process_call(calls_by_key[key], batch_results)
                self.update_totals(0.0)
                write_run_meta(self.run_dir, self.meta)

            coordinator.on_results = persist
            try:
                results.update(await coordinator.run(model_calls))
            except BatchError as exc:
                if self.budget.refusal is None:
                    raise
                results.update({call.key: exc for call in model_calls})
        return results

    async def process_call(self, call: PlannedCall, results: Mapping[CallKey, CallReply | BatchError]) -> None:
        started = time.monotonic()
        model = self.models[call.key.model]
        context = self.context_by_id[call.key.question_id]
        row = CallRow(
            call.key.question_id,
            context.entry.qtype,
            call.key.arm,
            call.key.model,
            call.key.draw,
            "api_error",
            call.prompt_sha256,
            key_alias=key_alias(model),
            extra=call.extra,
        )
        reservation = repr(call.key)
        admitted = True
        if not self.options.batch_api:
            # output_tokens is the documented expected completion size, not the request maximum.
            expected = (
                count_tokens(model.slug, json.dumps(call.messages)) * model.input_usd_per_m
                + self.options.output_tokens * model.output_usd_per_m
            ) / 1_000_000
            async with self.budget.lock:
                admitted = self.budget.can_afford(expected)
                if admitted:
                    self.budget.pending_usd[reservation] = expected
                else:
                    row.status, row.error = (
                        "skipped_spend_cap",
                        self.budget.stop_reason or "estimated spend exceeds budget",
                    )
                    self.budget.refuse(row.error)
        if admitted:
            try:
                await self.receive(row, call, results)
            finally:
                if not self.options.batch_api:
                    async with self.budget.lock:
                        self.budget.pending_usd.pop(reservation)
        row.elapsed_s = time.monotonic() - started
        previous = self.saved.get(call.key)
        if (
            row.status == "reply_received"
            and (call.key.question_id, call.key.arm, call.key.draw) in self.round_frozen
            and (previous is None or previous.status != "scored")
        ):
            row.status = "frozen_parent_reply"
        if row.status == "reply_received":
            append_row(self.path, row)
            await self.score(row)
        else:
            append_row(self.path, row)
            self.saved[row_key(row)] = row

    def record_call_error(self, row: CallRow, exc: openai.OpenAIError) -> None:
        row.error = str(exc)
        if self.budget.refusal == str(exc):
            row.status = "skipped_spend_cap"
        if isinstance(exc, BatchError) and exc.batch_id is not None:
            row.usage = {"batch_id": exc.batch_id}
        if getattr(exc, "status_code", None) in {401, 402, 403}:
            self.budget.refuse(str(exc))

    async def receive(self, row: CallRow, call: PlannedCall, results: Mapping[CallKey, CallReply | BatchError]) -> None:
        model = self.models[row.model]
        try:
            reply = results[call.key] if self.options.batch_api else await self.model_call(model, self.keys, call)
            if isinstance(reply, BatchError):
                raise reply
        except openai.OpenAIError as exc:
            self.record_call_error(row, exc)
            return
        if not self.options.batch_api:
            self.budget.add_reply(reply.reply)
        tokens = reply.reply.tokens
        row.reply_text, row.cost_usd, row.usage = reply.reply.text, reply.reply.charged_usd, reply.usage
        row.prompt_tokens, row.completion_tokens = tokens.prompt, tokens.completion
        row.cached_tokens, row.reasoning_tokens = tokens.cached, tokens.reasoning
        row.cache_write_tokens, row.upstream_provider = reply.cache_write_tokens, reply.upstream_provider
        row.response_id, row.started_utc, row.finished_utc = reply.response_id, reply.started_utc, reply.finished_utc
        if reply.pricing_error:
            row.status, row.error = "pricing_error", reply.pricing_error
            return
        if not reply.reply.text.strip():
            row.error = "empty reply: the completion carried no text"
            return
        row.status = "reply_received"
        annotator = self.arms[row.arm].annotate_reply
        if annotator:
            row.extra.update(annotator(reply.reply.text))

    async def rescore_pending(self, round_arms: Sequence[Arm]) -> None:
        active = [arm for arm in round_arms if arm.name in self.selected]
        if not active:
            return
        for row in list(self.saved.values()):
            if row.question_id not in self.context_by_id or row.model not in self.models:
                continue
            if (
                row.arm in {arm.name for arm in active}
                and row.status == "reply_received"
                and row.reply_text
                and row.reply_text.strip()
            ):
                await self.score(row)

    def save_prompt(self, key: CallKey, request: ArmRequest) -> None:
        prompt_path = self.run_dir / "prompts" / key.arm / f"{key.question_id}.txt"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(request.messages[0]["content"][0]["text"], encoding="utf-8")

    async def run_round(self, round_arms: Sequence[Arm]) -> None:
        active = [arm for arm in round_arms if arm.name in self.selected]
        if not active:
            return
        self.round_frozen = self.frozen_parents()
        plan = plan_round(
            self.contexts,
            active,
            self.options.models,
            self.saved,
            all_arms=self.options.experiment.arms,
            frozen=self.round_frozen,
            save_prompt=self.save_prompt,
            recovering=frozenset(self.outstanding_prompts()),
            max_draw=self.options.max_draw,
        )
        for row in plan.skips:
            append_row(self.path, row)
            self.saved[row_key(row)] = row
        results = await self.batch_results(plan.calls) if self.options.batch_api else {}
        if self.options.batch_api:
            return
        semaphore = asyncio.Semaphore(self.options.question_concurrency)

        async def process(call: PlannedCall) -> None:
            async with semaphore:
                await self.process_call(call, results)

        await asyncio.gather(*(process(call) for call in plan.calls))

    def update_totals(self, parser_usd: float) -> None:
        rows = load_rows(self.path)
        spend: dict[str, float] = {}
        if self.path.exists():
            seen: set[tuple[int, str, str, int]] = set()
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    item = json.loads(line)
                    key = (item["question_id"], item["arm"], item["model"], item["draw"])
                    charge_record = (
                        item["status"] in {"reply_received", "api_error", "frozen_parent_reply", "pricing_error"}
                        or key not in seen
                    )
                    if charge_record and item.get("cost_usd") is not None:
                        label = item["model"]
                        spend[label] = spend.get(label, 0.0) + item["cost_usd"]
                    seen.add(key)
        prior_parser = self.meta.get("spend", {}).get("parser_usd", 0.0)
        self.meta["spend"] = {"forecaster_usd": spend, "parser_usd": prior_parser + parser_usd}
        labels = {row.model for row in rows}
        self.meta["status_counts"] = {
            label: dict(Counter(row.status for row in rows if row.model == label)) for label in labels
        }
        self.meta["rung_counts"] = {
            label: dict(Counter(row.rung for row in rows if row.model == label and row.rung)) for label in labels
        }

    async def run(self) -> int:
        if not self.prepare():
            return 1
        started = datetime.now(UTC).isoformat()
        for arms in self.rounds:
            await self.rescore_pending(arms)
        self.validate_prompts()
        for arms in self.rounds:
            await self.run_round(arms)
        parser_usd = parser_ledger_usd() - self.budget.parser_start_usd
        self.update_totals(parser_usd)
        self.meta.setdefault("invocations", []).append(
            {
                "started_utc": started,
                "finished_utc": datetime.now(UTC).isoformat(),
                "experiment": self.options.experiment.name,
                "batch_api": self.options.batch_api,
                "budget_usd": self.options.budget_usd,
                "spent_usd": self.budget.spent_usd,
                "parser_usd": parser_usd,
                "stop_reason": self.budget.stop_reason,
            }
        )
        write_run_meta(self.run_dir, self.meta)
        return 1 if self.budget.stop_reason else 0


async def run_experiment(
    run_dir: Path,
    options: RunOptions,
    *,
    sync_call: Callable[..., Any] = sync_call,
    batch_client_factory: Callable[..., Any] = BatchCoordinator,
    parser_factory: Callable[..., Any] = build_parser_llm,
) -> int:
    with RunLock(run_dir), run_logging(run_dir):
        return await _ExperimentRunner(
            run_dir, options, model_call=sync_call, batch_factory=batch_client_factory, parser_factory=parser_factory
        ).run()
