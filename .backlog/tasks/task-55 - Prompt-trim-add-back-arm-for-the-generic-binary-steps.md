---
id: TASK-55
title: 'Prompt trim: add-back arm for the generic binary steps'
status: To Do
assignee: []
created_date: '2026-12-02 23:55'
updated_date: '2026-12-04 21:46'
labels:
  - prompt
  - analysis
dependencies:
  - TASK-56.14
priority: low
ordinal: 55000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up to backlog task-52 (operator: try eventually). The trimmed prompt lost about 1 spot-peer point vs production over 234 questions x 3 cheap models, mostly on binary in the July-August batches. Test one extra arm: trimmed prompt plus the count-process rule plus the generic binary steps it dropped (resolution decomposition and conjunctive clause pricing, anchor on your math, explicit base-rate statement), one draw per model on the same 234 questions, own run directory. About 2.80 USD at sync prices, about half with the batch API. If it closes most of the gap, those steps are what earn the point.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-03, operator: the arm is the trimmed prompt plus the four incident rules the trim dropped (count-process rule, anchor on your math, conjunctive clause pricing, resolution decomposition) as standalone rules, still without the analysis template, persona and generic best-practice text; the explicit base-rate step is dropped as generic. About 2.50 USD at batch prices for DeepSeek, GLM and Haiku on 234 questions plus Sonnet on 60. Proposed decision rule: adopt if the pooled loss is under 1 point and the MC loss is gone, then confirm on December questions. Waits on task-56 (P0) and runs on the unified framework.

2026-12-03: the unified framework is planned in scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md. This run is the framework's paid acceptance test and waits on task-56.14 (the arm lands as an arm definition only, then operator sign-off on a Haiku batch smoke and the full run).

2026-12-03: the backtest framework is ready (task-56). The add-back arm is one Arm in metaculus_bot/backtest/experiments/prompt_trim.py plus its test, built in task-56.14. Price it with make backtest ARGS="plan --run-dir <dir> --experiment prompt_trim --arms <add-back arm> --models <labels> --batch-api"; the paid run is the same command with run, --budget-usd and --i-accept-spend, after the operator approves. Running it beside the existing reference rows of a converted task-52 directory is possible in principle but not checked: run re-renders each saved reference prompt and raises when it no longer matches.

2026-12-04: the full add-back comparison (762 calls, about 3.86 USD) is research only; not run and not proposed as acceptance for the harness.

2026-12-04: 30 binary, 30 MC, 30 numeric questions (seeded random from the November, July and later-summer sets; ids in /tmp/claude-1000/s/021716105863/scratchpad/addback_questions.json), add-back arm on haiku (batch), deepseek and glm (sync). About $1.05. Raw paired means against the mean of the two production draws, spot-peer points per question (not the fitted report): add-back -0.55 (SE 1.19; binary -0.79, MC -1.67, numeric +0.80; n=90 per type) vs plain trim -2.24 on the same questions (binary -3.21, MC -4.30, numeric +0.66). Completion tokens: deepseek 8685 production, 6596 add-back; glm 1605, 846; haiku 3397, 1876. Pooled trim report: scratch/backtest_runs/addback30_report_trim. Add-back report fails the strict sampler gate (1 divergence after longer tuning); Codex job task-mx9ijhn4-ufhg22 is fixing the model geometry. Operator, 2026-12-04: the template stays in production; this is research, and the measured cost saving on the current roster is about $0.08 to $0.14 per question.
<!-- SECTION:NOTES:END -->
