"""Replay the production forecaster roster over archived research."""

from metaculus_bot.backtest.experiment import Experiment
from metaculus_bot.backtest.experiments.prompt_trim import production_prompt_arm
from metaculus_bot.backtest.models import production_roster_models
from metaculus_bot.backtest.report import write_report

PRODUCTION = Experiment(
    "production",
    (production_prompt_arm(1),),
    tuple(model.label for model in production_roster_models()),
    "production",
    (),
    write_report,
)
