"""Timezone robustness for the forecasting-window helper."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import cast

import pytest
from forecasting_tools import NumericQuestion

from metaculus_bot import prompts as prompts_module

_FROZEN_NOW_UTC = datetime(2026, 3, 2, 12, 0, 0, tzinfo=UTC)
_OPEN = datetime(2026, 1, 1, 0, 0, 0)
_RESOLVE = datetime(2026, 5, 1, 0, 0, 0)


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz: object | None = None) -> datetime:  # type: ignore[override]
        if tz is None:
            return _FROZEN_NOW_UTC.replace(tzinfo=None)
        return _FROZEN_NOW_UTC.astimezone(cast(timezone, tz))


@pytest.fixture
def frozen_now(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prompts_module, "datetime", _FrozenDatetime)


def _question(open_time: datetime, scheduled_resolution_time: datetime) -> NumericQuestion:
    return cast(
        NumericQuestion,
        SimpleNamespace(open_time=open_time, scheduled_resolution_time=scheduled_resolution_time),
    )


def _expected_day_deltas(now: datetime) -> list[int]:
    opened_utc = _OPEN.replace(tzinfo=UTC)
    resolves_utc = _RESOLVE.replace(tzinfo=UTC)
    return [(now - opened_utc).days, (resolves_utc - now).days]


def _rendered_day_deltas(output: str) -> list[int]:
    return [int(value) for value in re.findall(r"\((\d+)\s", output)]


class TestForecastingWindowTzRobustness:
    def test_naive_datetimes_render_correct_day_deltas(self, frozen_now: None) -> None:
        output = prompts_module._forecasting_window_str(_question(_OPEN, _RESOLVE))

        assert _rendered_day_deltas(output) == _expected_day_deltas(_FROZEN_NOW_UTC)

    def test_aware_datetimes_render_correct_day_deltas(self, frozen_now: None) -> None:
        output = prompts_module._forecasting_window_str(
            _question(_OPEN.replace(tzinfo=UTC), _RESOLVE.replace(tzinfo=UTC))
        )

        assert _rendered_day_deltas(output) == _expected_day_deltas(_FROZEN_NOW_UTC)

    def test_mixed_awareness_uses_the_same_utc_day_deltas(self, frozen_now: None) -> None:
        output = prompts_module._forecasting_window_str(_question(_OPEN, _RESOLVE.replace(tzinfo=UTC)))

        assert _rendered_day_deltas(output) == _expected_day_deltas(_FROZEN_NOW_UTC)

    def test_shifting_the_clock_changes_both_day_deltas(self, monkeypatch: pytest.MonkeyPatch) -> None:
        shifted_now = _FROZEN_NOW_UTC.replace(day=1)

        class _OneDayEarlier(datetime):
            @classmethod
            def now(cls, tz: object | None = None) -> datetime:  # type: ignore[override]
                return shifted_now if tz is not None else shifted_now.replace(tzinfo=None)

        monkeypatch.setattr(prompts_module, "datetime", _OneDayEarlier)
        output = prompts_module._forecasting_window_str(_question(_OPEN, _RESOLVE))

        assert _rendered_day_deltas(output) == _expected_day_deltas(shifted_now)


class TestAsUtcHelper:
    def test_naive_assumed_utc(self) -> None:
        naive = datetime(2026, 1, 1, 6, 30, 0)
        result = prompts_module._as_utc(naive)
        assert result.tzinfo is UTC
        assert result == datetime(2026, 1, 1, 6, 30, 0, tzinfo=UTC)

    def test_aware_utc_unchanged(self) -> None:
        aware = datetime(2026, 1, 1, 6, 30, 0, tzinfo=UTC)
        assert prompts_module._as_utc(aware) == aware

    def test_aware_non_utc_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        aware = datetime(2026, 1, 1, 8, 30, 0, tzinfo=plus_two)
        result = prompts_module._as_utc(aware)
        assert result.tzinfo is UTC
        assert result == datetime(2026, 1, 1, 6, 30, 0, tzinfo=UTC)
