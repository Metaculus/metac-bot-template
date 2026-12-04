"""Command line entry point for the offline cross-pollination bench."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from metaculus_bot.backtest.batch_call import BatchBudget, BatchCoordinator
from metaculus_bot.backtest.manifest import (
    Manifest,
    QuestionContext,
    build_contexts,
    build_manifest,
    fetch_question,
    load_manifest,
    write_manifest,
)
from metaculus_bot.backtest.model_call import (
    CALL_RETRIES,
    CALL_TIMEOUT_S,
    MAX_COMPLETION_TOKENS,
    SpendMeter,
    build_bench_model_call,
    build_parser_llm,
    parser_ledger_usd,
    split_key_environment,
)
from metaculus_bot.backtest.models import BENCH_MODELS, REASONING
from metaculus_bot.backtest.run_dir import BatchRunLock, run_logging
from metaculus_bot.credit_telemetry import drain_litellm_callbacks, install_role_spend_tracker
from metaculus_bot.performance_analysis.posterior_summary import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TUNE
from scripts.probes.bench_common.cli_support import positive_finite_float, positive_int
from scripts.probes.cross_pollination_bench.analysis import load_paired_rows, run_analysis
from scripts.probes.cross_pollination_bench.estimate import RunEstimate, estimate_run, print_plan
from scripts.probes.cross_pollination_bench.report import write_analysis_outputs, write_outputs
from scripts.probes.cross_pollination_bench.rows import BenchCallRow, append_row, load_rows, saved_replies
from scripts.probes.cross_pollination_bench.schedule import MAIN_RUN, SMOKE_RUN, RunConfig, run_questions

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARCHIVE_DIR = REPO_ROOT / "backtests" / "research_archive" / "latest"
DEFAULT_OUT_ROOT = REPO_ROOT / "scratch" / "probes"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline cross-pollination bench; paid calls require explicit approval."
    )
    parser.add_argument("--build-manifest", action="store_true")
    parser.add_argument("--perf-json", type=Path)
    parser.add_argument("--archive-dir", type=Path, default=None)
    parser.add_argument("--event-map", type=Path, help="JSON object mapping question ids to event labels")
    parser.add_argument("--leak-cutoff-date", type=date.fromisoformat)
    parser.add_argument("--newest-model-release-date", type=date.fromisoformat)
    parser.add_argument("--type-quota", nargs="+", metavar="TYPE=N")
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-api", action="store_true", help="Submit model calls through the OpenRouter Batch API.")
    parser.add_argument("--i-accept-spend", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--mcmc-draws", type=positive_int, default=DEFAULT_DRAWS)
    parser.add_argument("--mcmc-tune", type=positive_int, default=DEFAULT_TUNE)
    parser.add_argument("--mcmc-chains", type=positive_int, default=DEFAULT_CHAINS)
    parser.add_argument("--mcmc-seed", type=int, default=20261125)
    parser.add_argument("--max-spend-usd", type=positive_finite_float)
    parser.add_argument("--output-tokens", type=positive_int, default=6000)
    parser.add_argument("--answer-tokens", type=positive_int, default=1500)
    parser.add_argument("--questions", type=positive_int, nargs="+")
    parser.add_argument("--question-concurrency", type=positive_int, default=1)
    parser.add_argument("--peer-order-seed", type=int, default=0)
    args = parser.parse_args(argv)
    _validate_args(args, parser)
    return args


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.max_spend_usd is None:
        args.max_spend_usd = 1.0 if args.smoke else 20.0
    _validate_manifest_options(args, parser)
    _validate_run_options(args, parser)


def _validate_manifest_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.build_manifest and args.perf_json is None:
        parser.error("--build-manifest requires --perf-json")
    if args.type_quota is not None:
        try:
            args.type_quota = _parse_type_quota(args.type_quota)
        except ValueError as exc:
            parser.error(str(exc))
    if not args.build_manifest and (
        args.type_quota is not None
        or args.exclude_manifest
        or args.leak_cutoff_date is not None
        or args.newest_model_release_date is not None
    ):
        parser.error("manifest selection options require --build-manifest")
    if args.build_manifest and args.leak_cutoff_date is None:
        parser.error("--build-manifest requires --leak-cutoff-date")
    if args.build_manifest and args.newest_model_release_date is None:
        parser.error("--build-manifest requires --newest-model-release-date")
    if args.build_manifest and (args.run_dir or args.rescore or args.i_accept_spend):
        parser.error("--build-manifest cannot be combined with run modes")
    if args.questions and args.build_manifest:
        parser.error("--questions is available only when running a frozen manifest")


def _validate_run_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not args.build_manifest and args.run_dir is None:
        parser.error("run modes require --run-dir")
    if args.rescore and (args.dry_run or args.i_accept_spend or args.build_manifest):
        parser.error("--rescore cannot be combined with run modes")
    incompatible_analysis_mode = any((args.rescore, args.dry_run, args.i_accept_spend, args.build_manifest, args.smoke))
    if args.analyze and incompatible_analysis_mode:
        parser.error("--analyze cannot be combined with other run modes")
    if args.dry_run and args.i_accept_spend:
        parser.error("--dry-run and --i-accept-spend are mutually exclusive")


def _parse_type_quota(values: Sequence[str]) -> dict[str, int]:
    allowed = {"binary", "numeric", "multiple_choice", "discrete"}
    quotas: dict[str, int] = {}
    for value in values:
        qtype, separator, count = value.partition("=")
        if not separator or qtype not in allowed or not count.isdecimal() or int(count) < 1:
            raise ValueError(f"invalid --type-quota {value!r}; use TYPE=N with a supported type and positive N")
        if qtype in quotas:
            raise ValueError(f"duplicate --type-quota type {qtype!r}")
        quotas[qtype] = int(count)
    return quotas


def _read_event_map(path: Path | None) -> dict[int, str] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("event map must be a JSON object")
    return {int(question_id): str(event) for question_id, event in payload.items()}


def _new_run_dir(root: Path) -> Path:
    path = root / f"cross_pollination_bench_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _select_contexts(
    contexts: list[QuestionContext], args: argparse.Namespace, config: RunConfig
) -> list[QuestionContext]:
    if args.questions:
        requested = set(args.questions)
        selected = [context for context in contexts if context.entry.question_id in requested]
        missing = requested - {context.entry.question_id for context in selected}
        if missing:
            raise ValueError(f"questions are absent from manifest: {sorted(missing)}")
        return selected
    if args.smoke:
        first_by_type: dict[str, QuestionContext] = {}
        for context in sorted(contexts, key=lambda item: item.entry.question_id):
            first_by_type.setdefault(context.entry.qtype, context)
        return list(first_by_type.values())
    return contexts


def _manifest_mode(args: argparse.Namespace) -> int:
    archive_dir = args.archive_dir or DEFAULT_ARCHIVE_DIR
    excluded_ids = {
        question.question_id for path in args.exclude_manifest for question in load_manifest(path).questions
    }
    manifest = build_manifest(
        args.perf_json,
        archive_dir,
        event_map=_read_event_map(args.event_map),
        fetch=fetch_question,
        leak_cutoff=args.leak_cutoff_date,
        newest_model_release=args.newest_model_release_date,
        type_quota=args.type_quota,
        exclude_question_ids=excluded_ids,
    )
    run_dir = _new_run_dir(args.out_root)
    write_manifest(manifest, run_dir / "manifest.json")
    print(
        f"Selected {len(manifest.questions)} questions; after release: {sum(q.after_release for q in manifest.questions)}"
    )
    print(f"By type: {dict(Counter(question.qtype for question in manifest.questions))}")
    event_questions: dict[str, list[int]] = {}
    for question in manifest.questions:
        event_questions.setdefault(question.event_key, []).append(question.question_id)
    for event, question_ids in sorted(event_questions.items()):
        if len(question_ids) > 1:
            print(f"Shared event {event}, questions {sorted(question_ids)}")
    print(f"Manifest: {run_dir / 'manifest.json'}")
    print(f"Run directory: {run_dir}")
    return 0


def _run_meta(
    estimate: RunEstimate, models: tuple[Any, ...], config: RunConfig, args: argparse.Namespace
) -> dict[str, Any]:
    return {
        "models": _model_metadata(models, batch_api=args.batch_api),
        "config": {"draws": config.draws, "variants": list(config.variants), "peer_order_seed": args.peer_order_seed},
        "estimate": estimate.as_dict(),
        "started_utc": datetime.now(UTC).isoformat(),
        "smoke": args.smoke,
    }


def _model_metadata(models: tuple[Any, ...], *, batch_api: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "label": model.label,
            "slug": model.slug,
            "provider_pin": model.provider_only,
            "upstream_provider": model.upstream_provider,
            "key_route": model.key_route,
            "input_usd_per_m": model.input_usd_per_m,
            "output_usd_per_m": model.output_usd_per_m,
            "cache_read_usd_per_m": model.cache_read_usd_per_m,
            "cache_write_usd_per_m": model.cache_write_usd_per_m,
            "reasoning": REASONING,
            "max_tokens": MAX_COMPLETION_TOKENS,
            "timeout_s": CALL_TIMEOUT_S,
            "retries": CALL_RETRIES,
            "batch_api": batch_api,
        }
        for model in models
    ]


def _previous_run_meta(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _validate_resume_models(run_dir: Path, models: tuple[Any, ...], *, batch_api: bool = False) -> dict[str, Any]:
    previous = _previous_run_meta(run_dir)
    previous_models = previous.get("models")
    if isinstance(previous_models, list):
        previous_models = [{"batch_api": False} | model for model in previous_models]
    prompt_trim_models = previous.get("prompt_trim_models") or {}
    expected_models = _model_metadata(models, batch_api=batch_api)
    if previous_models is not None and (
        [{key: value for key, value in model.items() if key != "batch_api"} for model in previous_models]
        != [{key: value for key, value in model.items() if key != "batch_api"} for model in expected_models]
    ):
        raise ValueError("cannot resume: model configuration changed since the existing run.json")
    row_path = run_dir / "calls.jsonl"
    row_labels = {row.model for row in load_rows(row_path)} if row_path.exists() else set()
    saved_models = {model["label"]: model for model in previous_models or []}
    for model in expected_models:
        label = model["label"]
        mode_is_recorded = (
            label in prompt_trim_models or label in row_labels or (not prompt_trim_models and label in saved_models)
        )
        mode = prompt_trim_models.get(label, saved_models.get(label, {})).get("batch_api", False)
        if mode_is_recorded and mode != batch_api:
            raise ValueError("cannot resume: prompt-trim model configuration uses a different batch mode")
    return previous


@dataclass(frozen=True)
class RunInputs:
    contexts: list[QuestionContext]
    manifest: Manifest
    estimate: RunEstimate
    run_dir: Path
    args: argparse.Namespace
    config: RunConfig
    event_map: dict[int, str] | None


def _latest_rows(previous: list[BenchCallRow], current: list[BenchCallRow]) -> list[BenchCallRow]:
    return list({(row.question_id, row.model, row.draw, row.stage): row for row in [*previous, *current]}.values())


def _run_totals(rows: list[BenchCallRow]) -> tuple[dict[str, float], dict[str, float]]:
    model_totals: dict[str, float] = {}
    key_totals: dict[str, float] = {}
    for row in rows:
        if row.cost_usd is not None:
            model_totals[row.model] = model_totals.get(row.model, 0.0) + row.cost_usd
            key_totals[row.key_alias] = key_totals.get(row.key_alias, 0.0) + row.cost_usd
    return model_totals, key_totals


def _saved_parser_usd(run_dir: Path) -> float:
    path = run_dir / "run.json"
    return float(json.loads(path.read_text(encoding="utf-8")).get("parser_usd", 0.0)) if path.exists() else 0.0


def _finalize_run(run: RunInputs, old_rows: list[BenchCallRow], rows: list[BenchCallRow], meter: SpendMeter) -> int:
    latest = _latest_rows(old_rows, rows)
    parser_usd = _saved_parser_usd(run.run_dir) + parser_ledger_usd()
    dollars_by_model, dollars_by_key = _run_totals(latest)
    run_meta = _previous_run_meta(run.run_dir) | _run_meta(run.estimate, BENCH_MODELS, run.config, run.args)
    run_meta.update(
        {
            "saved_replies_reused": len(saved_replies(old_rows)),
            "finished_utc": datetime.now(UTC).isoformat(),
            "dollars_by_model": dollars_by_model,
            "dollars_by_key_alias": dollars_by_key,
            "parser_usd": parser_usd,
            "measured_usd": sum(dollars_by_model.values()) + parser_usd,
            "unpriced_calls": sum(row.reply_text is not None and row.cost_usd is None for row in latest),
            "stop_reason": meter.stop_reason,
        }
    )
    (run.run_dir / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    write_outputs(run.run_dir, latest, run.manifest, run_meta, event_map=run.event_map)
    smoke_checks = json.loads((run.run_dir / "results.json").read_text()).get("smoke_checks", [])
    failed_smoke = run.args.smoke and any(not check["passed"] for check in smoke_checks)
    for check in smoke_checks:
        if not check["passed"]:
            print(f"Smoke check failed for {check['model']}: {check['check']} (question {check['question_id']}).")
    return 1 if failed_smoke else 0


async def run_bench(
    run: RunInputs,
) -> int:
    previous = _validate_resume_models(run.run_dir, BENCH_MODELS, batch_api=run.args.batch_api)
    keys = split_key_environment()
    install_role_spend_tracker()
    parsers = {model.label: build_parser_llm(model.slug) for model in BENCH_MODELS}
    calls_path = run.run_dir / "calls.jsonl"
    old_rows = load_rows(calls_path) if calls_path.exists() else []
    saved = saved_replies(old_rows)
    print(f"Reusing {len(saved)} saved replies.")
    prior_rows_usd = sum(row.cost_usd or 0.0 for row in old_rows)
    prior_parser_usd = _saved_parser_usd(run.run_dir)
    meter = SpendMeter(run.args.max_spend_usd, prior_usd=prior_rows_usd + prior_parser_usd)
    budget = BatchBudget(meter)
    calls = {
        model.label: (
            BatchCoordinator(
                model,
                api_key=keys.shared if model.key_route == "shared" else keys.personal,
                meter=meter,
                run_dir=run.run_dir,
                output_tokens=run.args.output_tokens,
                budget=budget,
            ).call
            if run.args.batch_api
            else build_bench_model_call(model, keys)
        )
        for model in BENCH_MODELS
    }
    (run.run_dir / "run.json").write_text(
        json.dumps(previous | _run_meta(run.estimate, BENCH_MODELS, run.config, run.args), indent=2) + "\n",
        encoding="utf-8",
    )
    with run_logging(run.run_dir):
        rows = await run_questions(
            run.contexts,
            models=BENCH_MODELS,
            calls=calls,
            parsers=parsers,
            saved=saved,
            meter=meter,
            config=run.config,
            on_row=lambda row: append_row(calls_path, row),
            question_concurrency=len(run.contexts) if run.args.batch_api else run.args.question_concurrency,
        )
        await drain_litellm_callbacks()
    return _finalize_run(run, old_rows, rows, meter)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.build_manifest:
        return _manifest_mode(args)
    root = args.run_dir
    manifest_path = root / "manifest.json"
    saved_run_dir = root / "smoke" if args.smoke else root
    if args.analyze:
        paired_by_contrast = load_paired_rows(saved_run_dir / "paired_rows.jsonl")
        result = run_analysis(
            paired_by_contrast,
            draws=args.mcmc_draws,
            tune=args.mcmc_tune,
            chains=args.mcmc_chains,
            seed=args.mcmc_seed,
            allow_diagnostics_warnings=False,
        )
        write_analysis_outputs(saved_run_dir, result)
        print(f"Analyzed paired rows in {saved_run_dir}")
        return 0
    if args.rescore:
        manifest = load_manifest(saved_run_dir / "manifest.json")
        rows = load_rows(saved_run_dir / "calls.jsonl")
        run_meta = json.loads((saved_run_dir / "run.json").read_text(encoding="utf-8"))
        write_outputs(saved_run_dir, rows, manifest, run_meta, event_map=_read_event_map(args.event_map))
        print(f"Rescored {len(rows)} calls in {saved_run_dir}")
        return 0
    manifest = load_manifest(manifest_path)
    contexts = build_contexts(manifest, args.archive_dir or Path(manifest.archive_dir))
    config = SMOKE_RUN if args.smoke else MAIN_RUN
    config = replace(config, peer_order_seed=args.peer_order_seed, batch_api=args.batch_api)
    contexts = _select_contexts(contexts, args, config)
    estimate = estimate_run(
        contexts,
        BENCH_MODELS,
        config,
        output_tokens=args.output_tokens,
        answer_tokens=args.answer_tokens,
        batch_api=args.batch_api,
    )
    print_plan(contexts, manifest, estimate, cap_usd=args.max_spend_usd, smoke=args.smoke)
    if args.batch_api:
        print(f"Batch API: estimated {estimate.n_batches} batches for a fresh run at batch prices")
    if args.dry_run:
        return 0
    if not args.i_accept_spend:
        print("Refusing to run: add --i-accept-spend after reviewing the estimate.")
        return 2
    recovering_batch = args.batch_api and (saved_run_dir / "batches.jsonl").exists()
    if estimate.uncached_usd > args.max_spend_usd and not recovering_batch:
        print(
            f"Aborting before the first call: uncached estimate ${estimate.uncached_usd:.2f} exceeds cap ${args.max_spend_usd:.2f}."
        )
        return 2
    run_dir = root / "smoke" if args.smoke else root
    if args.smoke:
        write_manifest(manifest, run_dir / "manifest.json")
    request = RunInputs(contexts, manifest, estimate, run_dir, args, config, _read_event_map(args.event_map))
    with BatchRunLock(run_dir) if args.batch_api else nullcontext():
        return asyncio.run(run_bench(request))
