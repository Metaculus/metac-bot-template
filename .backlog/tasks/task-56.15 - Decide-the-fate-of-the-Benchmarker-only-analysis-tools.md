---
id: TASK-56.15
title: Decide the fate of the Benchmarker-only analysis tools
status: To Do
assignee: []
created_date: '2026-12-03 06:55'
labels:
  - backtest
  - code-quality
  - operator-decides
dependencies:
  - TASK-56.12
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: low
ordinal: 71000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After the old production backtest is deleted nothing produces benchmarks/*.jsonl. analyze_correlations.py, metaculus_bot/ensemble_analysis/, scoring_patches.py, scoring_extraction.py, scoring_diagnostics.py and the benchmark displayer only read or patch that format. The unification plan leaves them in place because the planner told the operator they were out of scope. Decide: delete, or keep for the old result files. Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, section 9.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Operator has said delete or keep
- [ ] #2 If delete: modules, tests, Makefile targets and docs references are removed
<!-- AC:END -->
