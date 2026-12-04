---
id: TASK-56.5
title: >-
  Backtest unification: per-invocation spend budget and an explicit batch entry
  point
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 01:52'
labels:
  - backtest
  - code-quality
  - cost
dependencies:
  - TASK-56.2
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 61000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 5". Replace the cumulative cap (SpendMeter, BatchBudget) with a per-invocation budget and replace the quiet-period batch queue with BatchCoordinator.run over a list of planned calls. Every batch scenario covered today stays covered.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The scenario list in the plan is covered by tests on the new entry point
- [x] #2 An unresolved intent fails shut on resume; a model without a batch variant is refused before any journal write
- [x] #3 A batch recovered from an earlier invocation is not charged to the new budget
<!-- AC:END -->
