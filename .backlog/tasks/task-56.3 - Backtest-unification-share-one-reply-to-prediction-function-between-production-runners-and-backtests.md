---
id: TASK-56.3
title: >-
  Backtest unification: share one reply-to-prediction function between
  production runners and backtests
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 00:45'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.2
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 59000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 3". Extract the glue between a forecaster reply and the published-form prediction out of run_binary_forecast, run_mc_forecast and run_numeric_forecast into functions that production and backtest scoring both call. Behaviour-preserving; no timing, deadline or retry code changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Runner and reply function return identical predictions for the same reply text, per question type
- [x] #2 MEMBER_FORECAST marker text is unchanged
- [x] #3 Existing runner tests pass with assertions untouched; make test_e2e passes
<!-- AC:END -->
