"""Offline reporting for legacy prompt-trim runs."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from metaculus_bot.backtest.manifest import load_manifest
from metaculus_bot.backtest.models import ALL_BENCH_MODELS
from metaculus_bot.performance_analysis.posterior_summary import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TUNE
from scripts.probes.bench_common.cli_support import positive_int
from scripts.probes.cross_pollination_bench.rows import load_rows
from scripts.probes.prompt_trim_bench import report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report on legacy prompt-trim runs.")
    parser.add_argument("--report", action="store_true", required=True)
    parser.add_argument("--cross-pollination-run-dir", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--models", nargs="+", choices=[model.label for model in ALL_BENCH_MODELS], default=["deepseek"]
    )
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
    if args.batch:
        if args.report_dir is None or args.cross_pollination_run_dir is not None or args.run_dir is not None:
            parser.error("--batch requires --report-dir and cannot be combined with run directories")
    elif args.run_dir is None or args.cross_pollination_run_dir is None:
        parser.error("--report requires both run directories or --batch with --report-dir")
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


def main(argv: Sequence[str] | None = None) -> int:
    return _report_mode(parse_args(argv))
