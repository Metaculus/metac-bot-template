"""Backtest experiment definitions."""

from metaculus_bot.backtest.experiments.cross_pollination import CROSS_POLLINATION
from metaculus_bot.backtest.experiments.prompt_trim import PROMPT_TRIM

EXPERIMENTS = {experiment.name: experiment for experiment in (PROMPT_TRIM, CROSS_POLLINATION)}
