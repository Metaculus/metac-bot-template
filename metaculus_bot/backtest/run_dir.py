"""Run directory rows, metadata, logging, and locking."""

from __future__ import annotations

import fcntl
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TextIO

from metaculus_bot.backtest.model_call import CallKey


class RunLockedError(RuntimeError):
    """Another process currently owns this run directory."""


class RunLock:
    """Hold an advisory process lock for the lifetime of a run."""

    def __init__(self, run_dir: Path) -> None:
        self.path = run_dir / ".run.lock"
        self._file: TextIO | None = None

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = self.path.open("a", encoding="utf-8")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_file.close()
            raise RunLockedError(f"run directory is already active: {self.path.parent}") from exc
        self._file = lock_file
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        assert self._file is not None
        fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        self._file.close()
        self._file = None


@contextmanager
def run_logging(run_dir: Path) -> Iterator[None]:
    """Write INFO pipeline output to run.log while leaving warnings visible in the console."""
    root = logging.getLogger()
    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    previous_level = root.level
    root.setLevel(logging.INFO)
    root.addHandler(file_handler)
    root.addHandler(console)
    try:
        yield
    finally:
        root.removeHandler(file_handler)
        root.removeHandler(console)
        file_handler.close()
        root.setLevel(previous_level)


@dataclass
class CallRow:
    question_id: int
    qtype: str
    arm: str
    model: str
    draw: int
    status: str
    prompt_sha256: str
    score: float | None = None
    forecast: float | list[float] | None = None
    stated_percentiles: list[list[float]] | None = None
    discrete_vote: bool | None = None
    rung: str | None = None
    block_present: bool | None = None
    reply_text: str | None = None
    usage: dict[str, Any] | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None
    upstream_provider: str | None = None
    response_id: str | None = None
    key_alias: str = "personal"
    started_utc: str | None = None
    finished_utc: str | None = None
    elapsed_s: float = 0.0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def row_key(row: CallRow) -> CallKey:
    return CallKey(row.question_id, row.arm, row.model, row.draw)


def append_row(path: Path, row: CallRow) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(row), ensure_ascii=False, separators=(",", ":")) + "\n")


def load_rows(path: Path) -> list[CallRow]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        rows = [CallRow(**json.loads(line)) for line in handle if line.strip()]
    return list({row_key(row): row for row in rows}.values())


def read_run_meta(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_run_meta(run_dir: Path, meta: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
