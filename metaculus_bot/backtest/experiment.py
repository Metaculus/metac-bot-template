"""Experiment arms and their dependencies."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from metaculus_bot.constants import BACKTEST_REPORT_PROMPT_TRIM_SEED

if TYPE_CHECKING:
    from metaculus_bot.backtest.manifest import QuestionContext
    from metaculus_bot.backtest.models import BacktestModel
    from metaculus_bot.backtest.report import ReportInputs
    from metaculus_bot.backtest.run_dir import CallRow


@dataclass(frozen=True)
class ArmRequest:
    messages: list[dict[str, Any]]
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArmSkip:
    status: str


ParentRows = Mapping[tuple[str, str], "CallRow"]
BuildRequest = Callable[["QuestionContext", "BacktestModel", int, ParentRows], ArmRequest | ArmSkip]


@dataclass(frozen=True)
class Arm:
    name: str
    draws: int
    build_request: BuildRequest
    depends_on: tuple[str, ...] = ()
    annotate_reply: Callable[[str], dict[str, Any]] | None = None


@dataclass(frozen=True)
class Experiment:
    name: str
    arms: tuple[Arm, ...]
    default_models: tuple[str, ...]
    ensemble_method: Literal["median", "mean", "production"]
    default_comparisons: tuple[tuple[str, str], ...]
    write_report: Callable[[ReportInputs], None]
    report_seed: int = BACKTEST_REPORT_PROMPT_TRIM_SEED
