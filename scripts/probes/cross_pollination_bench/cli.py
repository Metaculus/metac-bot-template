"""Offline reporting commands for legacy cross-pollination runs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from metaculus_bot.backtest.manifest import load_manifest
from metaculus_bot.performance_analysis.posterior_summary import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TUNE
from scripts.probes.bench_common.cli_support import positive_int
from scripts.probes.cross_pollination_bench.analysis import load_paired_rows, run_analysis
from scripts.probes.cross_pollination_bench.report import write_analysis_outputs, write_outputs
from scripts.probes.cross_pollination_bench.rows import load_rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report on legacy cross-pollination runs.")
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rescore", action="store_true")
    mode.add_argument("--analyze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--event-map", type=Path)
    parser.add_argument("--mcmc-draws", type=positive_int, default=DEFAULT_DRAWS)
    parser.add_argument("--mcmc-tune", type=positive_int, default=DEFAULT_TUNE)
    parser.add_argument("--mcmc-chains", type=positive_int, default=DEFAULT_CHAINS)
    parser.add_argument("--mcmc-seed", type=int, default=20261125)
    return parser.parse_args(argv)


def _read_event_map(path: Path | None) -> dict[int, str] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("event map must be a JSON object")
    return {int(question_id): str(event) for question_id, event in payload.items()}


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.run_dir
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
    raise ValueError("select --rescore or --analyze")
