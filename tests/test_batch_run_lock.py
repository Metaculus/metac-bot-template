from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.probes.bench_common.batch_run_lock import BatchRunLock, BatchRunLockedError


def test_batch_run_lock_excludes_another_open_file_description(tmp_path: Path) -> None:
    with BatchRunLock(tmp_path), pytest.raises(BatchRunLockedError, match="already active"), BatchRunLock(tmp_path):
        pytest.fail("a second owner acquired the run directory")


def test_batch_run_lock_excludes_another_process(tmp_path: Path) -> None:
    child_script = """
from pathlib import Path
import sys
from scripts.probes.bench_common.batch_run_lock import BatchRunLock, BatchRunLockedError
try:
    with BatchRunLock(Path(sys.argv[1])):
        raise SystemExit(2)
except BatchRunLockedError:
    raise SystemExit(0)
"""
    with BatchRunLock(tmp_path):
        result = subprocess.run(
            [sys.executable, "-c", child_script, str(tmp_path)], capture_output=True, check=False, text=True
        )

    assert result.returncode == 0, result.stderr


def test_batch_run_lock_releases_after_context_exits(tmp_path: Path) -> None:
    with BatchRunLock(tmp_path):
        pass

    with BatchRunLock(tmp_path):
        pass
