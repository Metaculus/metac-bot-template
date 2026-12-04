---
id: TASK-56.6
title: 'Backtest unification: run directory format v2, arms and the round runner'
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 02:36'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.4
  - TASK-56.5
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 62000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 6". One row format with an explicit arm field, run.json with per-arm model metadata and frozen participants, the Arm and Experiment types, the dependency-ordered runner with the resume rules, and the pre-flight estimate.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Sync and batch runs of a two-round toy experiment pass the runner tests listed in the plan
- [x] #2 Resume reuses replies, freezes parents whose dependents were sent, and raises on a changed prompt or changed model metadata
- [x] #3 A second writer is locked out of the run directory
<!-- AC:END -->
