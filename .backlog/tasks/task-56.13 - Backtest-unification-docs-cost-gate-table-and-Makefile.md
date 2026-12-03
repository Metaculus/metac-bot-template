---
id: TASK-56.13
title: 'Backtest unification: docs, cost-gate table and Makefile'
status: To Do
assignee: []
created_date: '2026-12-03 06:55'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.12
  - TASK-56.10
  - TASK-56.9
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 69000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 13". Rewrite the backtesting passages of AGENTS.md, docs/operations.md, docs/architecture.md, docs/performance_analysis.md and README.md for the single framework; close the subsumed backlog items.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cost-gate table lists make backtest run as the one paid backtest entry and the free subcommands as free
- [ ] #2 A reader can build a manifest, plan, run in batch, resume, report and add an arm from the docs alone
- [ ] #3 task-54 is closed as subsumed
<!-- AC:END -->
