"""Load saved runs and reject overlapping question sets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from metaculus_bot.backtest.manifest import Manifest, load_manifest
from metaculus_bot.backtest.run_dir import CallRow, load_rows, read_run_meta


@dataclass
class AnalysisRun:
    path: Path
    manifest: Manifest
    rows: list[CallRow]
    metadata: dict[str, Any]


def load_runs(paths: list[Path]) -> list[AnalysisRun]:
    if not paths:
        raise ValueError("at least one run directory is required")
    runs = []
    seen: set[int] = set()
    for path in paths:
        manifest = load_manifest(path / "manifest.json")
        ids = {entry.question_id for entry in manifest.questions}
        overlap = ids & seen
        if overlap:
            raise ValueError(f"question ids appear in more than one batch: {sorted(overlap)}")
        seen.update(ids)
        runs.append(AnalysisRun(path, manifest, load_rows(path / "calls.jsonl"), read_run_meta(path)))
    return runs
