"""Exclusive lock for a batch bench run directory."""

from __future__ import annotations

import fcntl
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO


class BatchRunLockedError(RuntimeError):
    """Another process currently owns this batch run directory."""


class BatchRunLock:
    """Hold an advisory process lock for the lifetime of a batch run."""

    def __init__(self, run_dir: Path) -> None:
        self.path = run_dir / ".batch-api.lock"
        self._file: TextIO | None = None

    def __enter__(self) -> BatchRunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = self.path.open("a", encoding="utf-8")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_file.close()
            raise BatchRunLockedError(f"batch run directory is already active: {self.path.parent}") from exc
        self._file = lock_file
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        assert self._file is not None
        fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        self._file.close()
        self._file = None


@contextmanager
def run_logging(run_dir: Path) -> Iterator[None]:
    """Write INFO pipeline output to bench.log while leaving warnings visible in the console."""
    root = logging.getLogger()
    file_handler = logging.FileHandler(run_dir / "bench.log", encoding="utf-8")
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
