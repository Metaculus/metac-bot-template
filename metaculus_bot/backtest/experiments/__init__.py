"""Backtest experiment definitions."""

from metaculus_bot.backtest.experiments.cross_pollination import CROSS_POLLINATION
from metaculus_bot.backtest.experiments.production import PRODUCTION
from metaculus_bot.backtest.experiments.prompt_trim import PROMPT_TRIM
from metaculus_bot.backtest.experiments.section_strip import SECTION_STRIP

EXPERIMENTS = {
    experiment.name: experiment for experiment in (PROMPT_TRIM, CROSS_POLLINATION, SECTION_STRIP, PRODUCTION)
}
