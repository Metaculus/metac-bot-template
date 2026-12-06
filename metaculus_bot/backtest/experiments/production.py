"""Replay three single calls on archived research with mean aggregation.

Benchmarking excludes the research loop, so this does not evaluate the agent.
Tool-using members would leak resolved outcomes; the agent is evaluated live only.
"""

from metaculus_bot.backtest.experiment import Experiment
from metaculus_bot.backtest.experiments.prompt_trim import production_prompt_arm
from metaculus_bot.backtest.models import production_roster_models
from metaculus_bot.backtest.report import write_report
from metaculus_bot.constants import BACKTEST_REPORT_PROMPT_TRIM_SEED

PRODUCTION = Experiment(
    "production",
    (production_prompt_arm(1),),
    tuple(model.label for model in production_roster_models()),
    "production",
    (),
    write_report,
    report_seed=BACKTEST_REPORT_PROMPT_TRIM_SEED,
)
