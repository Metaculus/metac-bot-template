"""Command line for the prompt-trim bench: one call per question and model with the trimmed prompt.

The current-prompt arm is not rerun. It is the two first draws per model already saved by a cross-pollination bench run
on the same frozen manifest, and the bench refuses to start unless every one of those rows still matches a fresh
production render by prompt hash. Paid calls need `--i-accept-spend`; a bare invocation or `--dry-run` prints the
plan and the estimate. Every reply is appended to `calls.jsonl` as it lands, so a rerun resumes, and `--questions`
runs a subset (the one-question smoke test) into the same run directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from metaculus_bot.credit_telemetry import drain_litellm_callbacks, install_role_spend_tracker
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
from scripts.probes.cross_pollination_bench.estimate import estimate_run
from scripts.probes.cross_pollination_bench.manifest import QuestionContext, build_contexts, load_manifest
from scripts.probes.cross_pollination_bench.models import BENCH_MODELS, REASONING, BenchModel, model_by_label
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
TRIMMED_RUN = RunConfig(draws=1, variants=(), peer_order_seed=0, full_answers_first=False)
DEFAULT_CAP_USD = 2.0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prompt-trim bench; paid calls require --i-accept-spend.")
    parser.add_argument("--cross-pollination-run-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, help="Resume or extend this run directory.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--questions", type=positive_int, nargs="+")
    parser.add_argument(
        "--models", nargs="+", choices=[model.label for model in BENCH_MODELS], default=list(DEFAULT_MODEL_LABELS)
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--i-accept-spend", action="store_true")
    parser.add_argument("--max-spend-usd", type=positive_finite_float, default=DEFAULT_CAP_USD)
    parser.add_argument("--output-tokens", type=positive_int, default=6000)
    parser.add_argument("--question-concurrency", type=positive_int, default=4)
    parser.add_argument("--report", action="store_true", help="Offline: score both arms and write SUMMARY.md.")
    parser.add_argument("--mcmc-draws", type=positive_int, default=2000)
    parser.add_argument("--mcmc-tune", type=positive_int, default=2000)
    parser.add_argument("--mcmc-chains", type=positive_int, default=4)
    parser.add_argument("--mcmc-seed", type=int, default=20261201)
    parser.add_argument("--allow-diagnostics-warnings", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.i_accept_spend:
        parser.error("--dry-run and --i-accept-spend are mutually exclusive")
    if args.report and (args.dry_run or args.i_accept_spend or args.run_dir is None):
        parser.error("--report needs --run-dir and cannot be combined with run modes")
    return args


def _report_mode(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.cross_pollination_run_dir / "manifest.json")
    results = report.build_results(
        manifest=manifest,
        current_rows=load_rows(args.cross_pollination_run_dir / "calls.jsonl"),
        trimmed_rows=load_rows(args.run_dir / "calls.jsonl"),
        models=args.models,
        seed=args.mcmc_seed,
    )
    analysis = report.run_analysis(
        results,
        manifest=manifest,
        draws=args.mcmc_draws,
        tune=args.mcmc_tune,
        chains=args.mcmc_chains,
        seed=args.mcmc_seed,
        allow_diagnostics_warnings=args.allow_diagnostics_warnings,
    )
    report.write_outputs(args.run_dir, results, analysis)
    print(f"Report: {args.run_dir / 'SUMMARY.md'}")
    return 0


def model_metadata(model: BenchModel) -> dict[str, Any]:
    return {
        "label": model.label,
        "slug": model.slug,
        "provider_pin": model.provider_only,
        "key_route": model.key_route,
        "reasoning": REASONING,
        "max_tokens": MAX_COMPLETION_TOKENS,
        "timeout_s": CALL_TIMEOUT_S,
        "retries": CALL_RETRIES,
    }


def verify_current_arm(
    production: Sequence[QuestionContext], cross_pollination_rows: Sequence[BenchCallRow], labels: Sequence[str]
) -> None:
    """Every question needs both saved first draws per model, each sent with today's production prompt."""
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
    return json.loads(path.read_text(encoding="utf-8"))["models"] if path.exists() else {}


def _check_resume(run_dir: Path, models: Sequence[BenchModel]) -> None:
    saved = _saved_models(run_dir)
    for model in models:
        if model.label in saved and saved[model.label] != model_metadata(model):
            raise ValueError(f"cannot resume: {model.label} model configuration changed since the existing run.json")


def _keys(models: Sequence[BenchModel]) -> BenchKeys:
    """Haiku bills the shared key; every other forecaster and every salvage parser bills the personal key."""
    if any(model.key_route == "shared" for model in models):
        return split_key_environment()
    return BenchKeys(shared="", personal=personal_key_only_environment())


async def _run(
    contexts: list[QuestionContext], models: Sequence[BenchModel], run_dir: Path, args: argparse.Namespace
) -> int:
    keys = _keys(models)
    install_role_spend_tracker()
    calls_path = run_dir / "calls.jsonl"
    old_rows = load_rows(calls_path) if calls_path.exists() else []
    saved = saved_replies(old_rows)
    print(f"Reusing {len(saved)} saved replies.")
    meter = SpendMeter(args.max_spend_usd, prior_usd=sum(row.cost_usd or 0.0 for row in old_rows))
    with run_logging(run_dir):
        await run_questions(
            contexts,
            models=tuple(models),
            calls={model.label: build_bench_model_call(model, keys) for model in models},
            parsers={model.label: build_parser_llm(model.slug) for model in models},
            saved=saved,
            meter=meter,
            config=TRIMMED_RUN,
            on_row=lambda row: append_row(calls_path, row),
            question_concurrency=args.question_concurrency,
        )
        await drain_litellm_callbacks()
    rows = load_rows(calls_path)
    run_meta = {
        "models": _saved_models(run_dir) | {model.label: model_metadata(model) for model in models},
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
    cross_dir = args.cross_pollination_run_dir
    manifest = load_manifest(cross_dir / "manifest.json")
    archive_dir = Path(manifest.archive_dir)
    verify_current_arm(build_contexts(manifest, archive_dir), load_rows(cross_dir / "calls.jsonl"), args.models)
    contexts = _select(build_contexts(manifest, archive_dir, render=trimmed_prompt), args.questions)
    models = [model_by_label(label) for label in args.models]
    estimate = estimate_run(contexts, tuple(models), TRIMMED_RUN, output_tokens=args.output_tokens, answer_tokens=0)
    by_type = Counter(context.entry.qtype for context in contexts)
    print(f"Questions: {len(contexts)} ({', '.join(f'{kind}={count}' for kind, count in sorted(by_type.items()))})")
    slugs = ", ".join(model.slug for model in models)
    print(f"{estimate.n_calls} calls to {slugs} ({REASONING}); estimated ${estimate.uncached_usd:.4f}")
    print(f"Spend cap: ${args.max_spend_usd:.2f}; salvage-parser calls are not in the estimate.")
    if args.dry_run:
        return 0
    if not args.i_accept_spend:
        print("Refusing to run: add --i-accept-spend after reviewing the estimate.")
        return 2
    if estimate.uncached_usd > args.max_spend_usd:
        print(f"Aborting: estimate ${estimate.uncached_usd:.4f} exceeds the cap ${args.max_spend_usd:.2f}.")
        return 2
    run_dir = _run_dir(args)
    _check_resume(run_dir, models)
    for context in contexts:
        prompt_path = run_dir / "prompts" / f"{context.entry.question_id}.txt"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(context.prompt, encoding="utf-8")
    print(f"Run directory: {run_dir}")
    return asyncio.run(_run(contexts, models, run_dir, args))
