# Review fixes for PR 89, 2026-12-04

The /review of branch prompt-cleanup-ablations-bench (base 830f7f0bbf0f2d92922be80f354d1d9a90021be6) produced 42 triaged findings. The operator approved
fixing every "fix" and "worth fixing" item (40). Full findings, each with claim, locations, verdict and proposed fix:
/home/jan/workspace/metaculus-bot/.git/review/20261204-200648/report.md. Deprioritized F7 and F38 stay as they are.

Four writers work in one checkout at once, each on disjoint files. No commits by the writers; the lead commits after all
finish and runs the full gate once.

| Writer | Model | Findings | Owns |
|---|---|---|---|
| production | gpt-6.1-terra medium | F1 F2 F3 F4 F5 F6 F8 F9 F10 F11 F12 F13 F14 F15 F16 F17 F18 F21 | metaculus_bot/*.py (forecaster, forecaster_runners, llm_configs, constants, aggregation_pipeline, drop_telemetry), metaculus_bot/research/**, scripts/probes/agent_forecaster_probe.py, scripts/telemetry/markers.py, docs/telemetry_markers.md, docs/architecture.md, docs/numeric_pipeline.md, related tests |
| backtest | gpt-6.1-terra medium | F23 F24 F25 F26 F27 F28 F29 F30 | metaculus_bot/backtest/** except ability_report.py, docs/operations.md backtest section, tests/backtest/** except ability-report tests |
| ability | gpt-6.1-terra medium | F20 F31 F32 F33 F34 F35 F36 F37 F39 F40 F41 F42 | metaculus_bot/performance_analysis/**, metaculus_bot/backtest/ability_report.py, notebooks/model_ability*.py, scripts/score_ghosts* and other ghost consumers, docs/performance_analysis.md, scratch/model_ability/**, .backlog task-63/66/67, decision-40, related tests |
| docs | gpt-6-luna xhigh | F19 F22 | docs/research.md, scratch_docs_and_planning/agent_forecaster_plan_2026-12-03.md, .backlog task-60 |

Operator clarifications given with the approval:
- Key policy: Anthropic and OpenAI spend for Metaculus tournaments and backtests goes on the shared key
  (OAI_ANTH_OPENROUTER_KEY via OpenRouter). Mantic spend goes on the operator's personal keys (PERSONAL_ANT_KEY for the
  direct Anthropic route, the personal OpenRouter key otherwise). F3 books Mantic's direct Anthropic calls under
  DIRECT_KEY_ALIAS ("direct", metaculus_bot/credit_telemetry.py:367); the production writer also confirms the direct
  route can only run on Mantic (PERSONAL_ANT_KEY is set only in run_bot_on_mantic.yaml:141) and that Metaculus runs never
  use a personal key.

Done when: every listed finding is fixed or the writer reports why its proposed fix is wrong (re-derived against the
code); targeted tests, ruff and basedpyright pass for each writer's files; the lead's full make test, lint, typecheck and
lint_imports pass; refits for F33 and F40 rerun and the model-ability exports regenerated.
