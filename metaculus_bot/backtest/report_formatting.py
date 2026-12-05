"""Small formatting helpers shared by backtest report renderers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from metaculus_bot.constants import BACKTEST_REPORT_MAX_INLINE_LIST


def interval(summary: dict[str, Any]) -> str:
    interval = summary.get("interval_90", [None, None])
    return f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval[0] is not None else "n/a"


def display(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if value is None:
        return "—"
    if isinstance(value, list) and len(value) > BACKTEST_REPORT_MAX_INLINE_LIST:
        return f"({len(value)} values, in results.json)"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value).replace("|", "\\|").replace("\n", " ")


def flatten(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        rows: list[tuple[str, Any]] = []
        for key, nested in value.items():
            rows.extend(flatten(nested, f"{prefix}.{key}" if prefix else str(key)))
        return rows
    return [(prefix, value)]


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(display(value) for value in row) + " |" for row in rows),
    ]
