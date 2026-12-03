"""Run and report offline comparisons between production and trimmed forecasting prompts.

The production arm can be reused from cross-pollination rows or run directly into a manifest directory. Paid calls
need `--i-accept-spend`; `--dry-run` prints the plan and estimate. Every reply is appended to `calls.jsonl` as it lands,
so reruns resume, and `--questions` runs a subset into the same directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from metaculus_bot.credit_telemetry import drain_litellm_callbacks, install_role_spend_tracker
from metaculus_bot.performance_analysis.posterior_summary import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TUNE
from scripts.probes.bench_common.batch_api import BatchBudget, BatchCoordinator
from scripts.probes.bench_common.batch_run_lock import BatchRunLock
from scripts.probes.bench_common.cli_support import positive_finite_float, positive_int, run_logging
from scripts.probes.bench_common.paid_call import (
    CALL_RETRIES,
    CALL_TIMEOUT_S,
    MAX_COMPLETION_TOKENS,
    SpendMeter,
    build_parser_llm,
    parser_ledger_usd,
    personal_key_only_environment,
)
from scripts.probes.bench_common.records import STATUS_SCORED
from scripts.probes.cross_pollination_bench.cli import _model_metadata as cross_pollination_model_metadata
from scripts.probes.cross_pollination_bench.estimate import RunEstimate, estimate_run
from scripts.probes.cross_pollination_bench.manifest import QuestionContext, build_contexts, load_manifest
from scripts.probes.cross_pollination_bench.models import (
    ALL_BENCH_MODELS,
    BENCH_MODELS,
    REASONING,
    BenchModel,
    model_by_label,
)
from scripts.probes.cross_pollination_bench.request import (
    BenchKeys,
    build_bench_model_call,
    first_messages,
    message_sha256,
    split_key_environment,
)
from scripts.probes.cross_pollination_bench.rows import STAGE_FIRST, BenchCallRow, append_row, load_rows, saved_replies
from scripts.probes.cross_pollination_bench.schedule import RunConfig, run_questions
from scripts.probes.prompt_trim_bench import report
from scripts.probes.prompt_trim_bench.prompts import trimmed_prompt

logger: logging.Logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_ROOT = REPO_ROOT / "scratch" / "probes"
DEFAULT_MODEL_LABELS = ("deepseek",)
CURRENT_DRAWS = (1, 2)
CURRENT_RUN = RunConfig(draws=2, variants=(), peer_order_seed=0, full_answers_first=False)
TRIMMED_RUN = RunConfig(draws=1, variants=(), peer_order_seed=0, full_answers_first=False)
DEFAULT_CAP_USD = 2.0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prompt-trim bench; paid calls require --i-accept-spend.")
    parser.add_argument("--cross-pollination-run-dir", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Resume or extend this run directory.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--questions", type=positive_int, nargs="+")
    parser.add_argument(
        "--models", nargs="+", choices=[model.label for model in ALL_BENCH_MODELS], default=list(DEFAULT_MODEL_LABELS)
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-api", action="store_true", help="Submit model calls through the OpenRouter Batch API.")
    parser.add_argument("--i-accept-spend", action="store_true")
    parser.add_argument("--max-spend-usd", type=positive_finite_float, default=DEFAULT_CAP_USD)
    parser.add_argument("--output-tokens", type=positive_int, default=6000)
    parser.add_argument("--question-concurrency", type=positive_int, default=4)
    parser.add_argument("--report", action="store_true", help="Offline: score both arms and write SUMMARY.md.")
    parser.add_argument("--current-arm", action="store_true", help="Run and save the production-prompt arm.")
    parser.add_argument("--batch", action="append", nargs=2, type=Path, metavar=("CURRENT_DIR", "TRIMMED_DIR"))
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--mcmc-draws", type=positive_int, default=DEFAULT_DRAWS)
    parser.add_argument("--mcmc-tune", type=positive_int, default=DEFAULT_TUNE)
    parser.add_argument("--mcmc-chains", type=positive_int, default=DEFAULT_CHAINS)
    parser.add_argument("--mcmc-seed", type=int, default=20261201)
    parser.add_argument("--type-weights", nargs="+", metavar="TYPE=WEIGHT")
    args = parser.parse_args(argv)
    _validate_model_selection(args.models, parser)
    args.type_weights = _parse_type_weights(args.type_weights)
    if args.dry_run and args.i_accept_spend:
        parser.error("--dry-run and --i-accept-spend are mutually exclusive")
    if args.batch and (not args.report or args.report_dir is None):
        parser.error("--batch requires --report and --report-dir")
    if args.report and (args.dry_run or args.i_accept_spend or (args.run_dir is None and not args.batch)):
        parser.error("--report needs --run-dir or --batch with --report-dir and cannot be combined with run modes")
    if args.report and not args.batch and args.cross_pollination_run_dir is None:
        parser.error("single-pair --report requires --cross-pollination-run-dir")
    if args.batch and (args.cross_pollination_run_dir is not None or args.run_dir is not None):
        parser.error("--batch cannot be combined with --cross-pollination-run-dir or --run-dir")
    if args.report and args.current_arm:
        parser.error("--report cannot be combined with --current-arm")
    if not args.report and args.cross_pollination_run_dir is None:
        parser.error("run modes require --cross-pollination-run-dir")
    if args.current_arm and args.run_dir is not None:
        parser.error("--current-arm writes into --cross-pollination-run-dir; omit --run-dir")
    if args.current_arm and args.report:
        parser.error("--current-arm cannot be combined with --report")
    return args


def _validate_model_selection(models: Sequence[str], parser: argparse.ArgumentParser) -> None:
    if len(set(models)) != len(models):
        parser.error("--models must not contain duplicates")


def _parse_type_weights(values: Sequence[str] | None) -> dict[str, float] | None:
    if values is None:
        return None
    allowed = {"binary", "numeric", "multiple_choice", "discrete"}
    weights: dict[str, float] = {}
    for value in values:
        qtype, separator, weight_text = value.partition("=")
        try:
            weight = float(weight_text)
        except ValueError:
            weight = float("nan")
        if not separator or qtype not in allowed or not math.isfinite(weight) or weight <= 0:
            raise ValueError(
                f"invalid --type-weights {value!r}; use TYPE=WEIGHT with a supported type and positive weight"
            )
        if qtype in weights:
            raise ValueError(f"duplicate --type-weights type {qtype!r}")
        weights[qtype] = weight
    return weights


def _report_mode(args: argparse.Namespace) -> int:
    batches = None
    current_rows = []
    trimmed_rows = []
    if args.batch:
        batch_inputs = []
        manifests = []
        for current_dir, trimmed_dir in args.batch:
            batch_manifest = load_manifest(current_dir / "manifest.json")
            manifests.append(batch_manifest)
            batch_inputs.append(
                (
                    trimmed_dir.name,
                    batch_manifest,
                    load_rows(current_dir / "calls.jsonl"),
                    load_rows(trimmed_dir / "calls.jsonl"),
                )
            )
        manifest = manifests[0]
        analysis_manifest = replace(manifest, questions=[entry for item in manifests for entry in item.questions])
        batches = batch_inputs
        output_dir = args.report_dir
    else:
        manifest = load_manifest(args.cross_pollination_run_dir / "manifest.json")
        current_rows = load_rows(args.cross_pollination_run_dir / "calls.jsonl")
        trimmed_rows = load_rows(args.run_dir / "calls.jsonl")
        analysis_manifest = manifest
        output_dir = args.run_dir
    results = report.build_results(
        manifest=analysis_manifest,
        current_rows=current_rows if batches is None else [],
        trimmed_rows=trimmed_rows if batches is None else [],
        models=args.models,
        seed=args.mcmc_seed,
        batches=batches,
    )
    analysis = report.run_analysis(
        results,
        manifest=analysis_manifest,
        draws=args.mcmc_draws,
        tune=args.mcmc_tune,
        chains=args.mcmc_chains,
        seed=args.mcmc_seed,
        allow_diagnostics_warnings=False,
        group_weights=args.type_weights,
    )
    report.write_outputs(output_dir, results, analysis)
    print(f"Report: {output_dir / 'SUMMARY.md'}")
    return 0


def model_metadata(model: BenchModel, *, batch_api: bool = False) -> dict[str, Any]:
    return {
        "label": model.label,
        "slug": model.slug,
        "provider_pin": model.provider_only,
        "key_route": model.key_route,
        "reasoning": REASONING,
        "max_tokens": MAX_COMPLETION_TOKENS,
        "timeout_s": CALL_TIMEOUT_S,
        "retries": CALL_RETRIES,
        "batch_api": batch_api,
    }


def verify_current_arm(
    production: Sequence[QuestionContext], cross_pollination_rows: Sequence[BenchCallRow], labels: Sequence[str]
) -> None:
    """Every question needs both first draws per model scored, each sent with today's production prompt."""
    saved = {(row.question_id, row.model, row.draw): row for row in cross_pollination_rows if row.stage == STAGE_FIRST}
    for context in production:
        question_id = context.entry.question_id
        digest = message_sha256(first_messages(context.prompt))
        for label in labels:
            for draw in CURRENT_DRAWS:
                row = saved.get((question_id, label, draw))
                if row is None:
                    raise ValueError(f"question {question_id}: no saved {label} first call for draw {draw}")
                if row.prompt_sha256 != digest:
                    raise ValueError(
                        f"question {question_id}: production prompt changed since {label} draw {draw} was saved"
                    )
                if row.status != STATUS_SCORED:
                    raise ValueError(f"question {question_id}: {label} draw {draw} is {row.status}, not scored")


def _select(contexts: list[QuestionContext], question_ids: Sequence[int] | None) -> list[QuestionContext]:
    if not question_ids:
        return contexts
    selected = [context for context in contexts if context.entry.question_id in set(question_ids)]
    missing = set(question_ids) - {context.entry.question_id for context in selected}
    if missing:
        raise ValueError(f"questions are absent from the manifest: {sorted(missing)}")
    return selected


def _run_dir(args: argparse.Namespace) -> Path:
    if args.run_dir is not None:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        return args.run_dir
    path = args.out_root / f"prompt_trim_bench_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _saved_models(run_dir: Path) -> dict[str, dict[str, Any]]:
    path = run_dir / "run.json"
    if not path.exists():
        return {}
    models = json.loads(path.read_text(encoding="utf-8")).get("models", {})
    return models if isinstance(models, dict) else {}


def _check_resume(run_dir: Path, models: Sequence[BenchModel], *, batch_api: bool = False) -> None:
    saved = _saved_models(run_dir)
    for model in models:
        if model.label in saved and ({"batch_api": False} | saved[model.label]) != model_metadata(
            model, batch_api=batch_api
        ):
            raise ValueError(f"cannot resume: {model.label} model configuration changed since the existing run.json")


def _check_prompt_trim_models(run_dir: Path, models: Sequence[BenchModel], *, batch_api: bool = False) -> None:
    path = run_dir / "run.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    saved = previous.get("prompt_trim_models") or {}
    cross_models = previous.get("models")
    cross_modes = (
        {model["label"]: model.get("batch_api", False) for model in cross_models}
        if isinstance(cross_models, list)
        else {}
    )
    rows_path = run_dir / "calls.jsonl"
    row_models = {row.model for row in load_rows(rows_path)} if rows_path.exists() else set()
    for model in models:
        if model.label in saved and ({"batch_api": False} | saved[model.label]) != model_metadata(
            model, batch_api=batch_api
        ):
            raise ValueError("cannot resume: prompt-trim model configuration changed since the existing run.json")
        if model.label in row_models and model.label not in saved and cross_modes.get(model.label, False) != batch_api:
            raise ValueError("cannot resume: prompt-trim model configuration uses a different batch mode")


def _saved_prompt_trim_models(run_dir: Path) -> dict[str, dict[str, Any]]:
    path = run_dir / "run.json"
    if not path.exists():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8")).get("prompt_trim_models") or {}
    # Metadata saved before batch support has no batch_api field; those runs were sync.
    return {label: {"batch_api": False} | metadata for label, metadata in saved.items()}


def _keys(models: Sequence[BenchModel]) -> BenchKeys:
    """Shared-key models use the shared key; other forecasters and salvage parsers use the personal key."""
    if any(model.key_route == "shared" for model in models):
        return split_key_environment()
    return BenchKeys(shared="", personal=personal_key_only_environment())


async def _run(
    contexts: list[QuestionContext],
    models: Sequence[BenchModel],
    run_dir: Path,
    args: argparse.Namespace,
    *,
    config: RunConfig,
) -> int:
    keys = _keys(models)
    install_role_spend_tracker()
    calls_path = run_dir / "calls.jsonl"
    old_rows = load_rows(calls_path) if calls_path.exists() else []
    saved = saved_replies(old_rows)
    print(f"Reusing {len(saved)} saved replies.")
    run_path = run_dir / "run.json"
    previous = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
    prior_parser_usd = float(previous.get("parser_usd", previous.get("parser_usd_this_process", 0.0)))
    meter = SpendMeter(args.max_spend_usd, prior_usd=sum(row.cost_usd or 0.0 for row in old_rows) + prior_parser_usd)
    budget = BatchBudget(meter)
    calls = {
        model.label: (
            BatchCoordinator(
                model,
                api_key=keys.shared if model.key_route == "shared" else keys.personal,
                meter=meter,
                run_dir=run_dir,
                output_tokens=args.output_tokens,
                budget=budget,
            ).call
            if args.batch_api
            else build_bench_model_call(model, keys)
        )
        for model in models
    }
    with run_logging(run_dir):
        await run_questions(
            contexts,
            models=tuple(models),
            calls=calls,
            parsers={model.label: build_parser_llm(model.slug) for model in models},
            saved=saved,
            meter=meter,
            config=config,
            on_row=lambda row: append_row(calls_path, row),
            question_concurrency=len(contexts) if args.batch_api else args.question_concurrency,
        )
        await drain_litellm_callbacks()
    rows = load_rows(calls_path)
    model_metadata_by_label = _saved_prompt_trim_models(run_dir) | {
        model.label: model_metadata(model, batch_api=args.batch_api) for model in models
    }
    cross_models = cross_pollination_model_metadata(BENCH_MODELS)
    for model in cross_models:
        if model["label"] in model_metadata_by_label:
            model["batch_api"] = model_metadata_by_label[model["label"]]["batch_api"]
    run_meta = {
        "models": (cross_models if args.current_arm else _saved_models(run_dir) | model_metadata_by_label),
        "prompt_trim_models": model_metadata_by_label,
        "arm": "current" if args.current_arm else "trimmed",
        "config": {"draws": config.draws, "variants": list(config.variants), "peer_order_seed": config.peer_order_seed},
        "cross_pollination_run_dir": str(args.cross_pollination_run_dir),
        "finished_utc": datetime.now(UTC).isoformat(),
        "status_counts": {
            label: dict(Counter(row.status for row in rows if row.model == label))
            for label in sorted({r.model for r in rows})
        },
        "rung_counts": {
            label: dict(Counter(row.rung for row in rows if row.model == label and row.rung is not None))
            for label in sorted({r.model for r in rows})
        },
        "forecaster_usd": {
            label: sum(row.cost_usd or 0.0 for row in rows if row.model == label)
            for label in sorted({r.model for r in rows})
        },
        "parser_usd_this_process": parser_ledger_usd(),
        "parser_usd": prior_parser_usd + parser_ledger_usd(),
        "stop_reason": meter.stop_reason,
    }
    (run_dir / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    summary_keys = ("status_counts", "rung_counts", "forecaster_usd", "stop_reason")
    print(json.dumps({key: run_meta[key] for key in summary_keys}))
    return 0 if meter.stop_reason is None else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.report:
        return _report_mode(args)

    return _forecast_mode(args)


def _forecast_contexts(args: argparse.Namespace) -> tuple[list[QuestionContext], RunConfig]:
    cross_dir = args.cross_pollination_run_dir
    manifest = load_manifest(cross_dir / "manifest.json")
    archive_dir = Path(manifest.archive_dir)
    config = replace(CURRENT_RUN if args.current_arm else TRIMMED_RUN, batch_api=args.batch_api)
    render = None if args.current_arm else trimmed_prompt
    production_contexts = build_contexts(manifest, archive_dir)
    contexts = _select(
        production_contexts if render is None else build_contexts(manifest, archive_dir, render=render), args.questions
    )
    if not args.current_arm:
        rows_path = cross_dir / "calls.jsonl"
        verify_current_arm(
            _select(production_contexts, args.questions),
            load_rows(rows_path) if rows_path.exists() else [],
            args.models,
        )
    return contexts, config


def _print_estimate(
    contexts: Sequence[QuestionContext], models: Sequence[BenchModel], config: RunConfig, args: argparse.Namespace
) -> RunEstimate:
    estimate = estimate_run(
        list(contexts),
        tuple(models),
        config,
        output_tokens=args.output_tokens,
        answer_tokens=0,
        batch_api=args.batch_api,
    )
    by_type = Counter(context.entry.qtype for context in contexts)
    print(f"Questions: {len(contexts)} ({', '.join(f'{kind}={count}' for kind, count in sorted(by_type.items()))})")
    slugs = ", ".join(model.slug for model in models)
    print(f"{estimate.n_calls} calls to {slugs} ({REASONING}); estimated ${estimate.uncached_usd:.4f}")
    if args.batch_api:
        print(f"Batch API: estimated {estimate.n_batches} batches for a fresh run at batch prices")
    print(f"Spend cap: ${args.max_spend_usd:.2f}; salvage-parser calls are not in the estimate.")
    return estimate


def _write_prompts(contexts: Sequence[QuestionContext], run_dir: Path) -> None:
    for context in contexts:
        prompt_path = run_dir / "prompts" / f"{context.entry.question_id}.txt"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(context.prompt, encoding="utf-8")


def _forecast_mode(args: argparse.Namespace) -> int:
    contexts, config = _forecast_contexts(args)
    cross_dir = args.cross_pollination_run_dir
    models = [model_by_label(label) for label in args.models]
    estimate = _print_estimate(contexts, models, config, args)
    if args.dry_run:
        return 0
    if not args.i_accept_spend:
        print("Refusing to run: add --i-accept-spend after reviewing the estimate.")
        return 2
    existing_run_dir = cross_dir if args.current_arm else args.run_dir
    recovering_batch = args.batch_api and existing_run_dir is not None and (existing_run_dir / "batches.jsonl").exists()
    if estimate.uncached_usd > args.max_spend_usd and not recovering_batch:
        print(f"Aborting: estimate ${estimate.uncached_usd:.4f} exceeds the cap ${args.max_spend_usd:.2f}.")
        return 2
    run_dir = cross_dir if args.current_arm else _run_dir(args)
    with BatchRunLock(run_dir) if args.batch_api else nullcontext():
        return _execute_forecast(args, contexts, config, models=models, run_dir=run_dir)


def _execute_forecast(
    args: argparse.Namespace,
    contexts: list[QuestionContext],
    config: RunConfig,
    *,
    models: list[BenchModel],
    run_dir: Path,
) -> int:
    _check_resume(run_dir, models, batch_api=args.batch_api)
    _check_prompt_trim_models(run_dir, models, batch_api=args.batch_api)
    old_run_path = run_dir / "run.json"
    if old_run_path.exists():
        previous = json.loads(old_run_path.read_text(encoding="utf-8"))
        expected_arm = "current" if args.current_arm else "trimmed"
        if previous.get("arm") not in (None, expected_arm):
            raise ValueError(f"cannot resume: run directory contains the {previous['arm']} arm")
    _write_prompts(contexts, run_dir)
    previous = json.loads(old_run_path.read_text(encoding="utf-8")) if old_run_path.exists() else {}
    previous["prompt_trim_models"] = _saved_prompt_trim_models(run_dir) | {
        model.label: model_metadata(model, batch_api=args.batch_api) for model in models
    }
    if not args.current_arm:
        previous["models"] = _saved_models(run_dir) | previous["prompt_trim_models"]
    previous["arm"] = "current" if args.current_arm else "trimmed"
    old_run_path.write_text(json.dumps(previous, indent=2) + "\n", encoding="utf-8")
    print(f"Run directory: {run_dir}")
    return asyncio.run(_run(contexts, models, run_dir, args, config=config))
