---
id: TASK-56.9
title: >-
  Backtest unification: import contracts and structural pins for the single
  harness
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 05:10'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.8
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 65000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 9". Tests that keep the rule from regressing: the batch endpoint, the spend budget and the transports exist only inside metaculus_bot/backtest.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The three structural tests in the plan pass and fail when a second harness is introduced
- [x] #2 make lint_imports is clean
<!-- AC:END -->
