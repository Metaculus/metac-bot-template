from pathlib import Path

import pytest

from metaculus_bot.backtest.run_dir import CallRow, RunLock, append_row, load_rows, row_key


def test_second_writer_is_locked_out(tmp_path: Path) -> None:
    with RunLock(tmp_path), pytest.raises(RuntimeError, match="already active"), RunLock(tmp_path):
        pass


def test_latest_row_is_returned(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    row = CallRow(1, "binary", "first_answer", "haiku", 1, "reply_received", "digest")
    append_row(path, row)
    row.status = "scored"
    append_row(path, row)
    rows = load_rows(path)
    assert len(rows) == 1
    assert rows[0].status == "scored"
    assert row_key(rows[0]) == row_key(row)
