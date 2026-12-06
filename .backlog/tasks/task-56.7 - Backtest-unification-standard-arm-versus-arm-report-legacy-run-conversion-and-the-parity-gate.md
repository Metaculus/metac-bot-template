---
id: TASK-56.7
title: >-
  Backtest unification: standard arm-versus-arm report, legacy run conversion
  and the parity gate
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 02:58'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.6
  - TASK-56.3
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 63000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 7". Generalise the prompt-trim report to any treatment and reference arm over pooled run directories, add the single-arm level block, write the one-time converter for legacy run directories, and gate both on the Task 1 baselines.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Converted fixtures reproduce the committed legacy prompt-trim results and paired rows exactly
- [x] #2 The two cited prompt-trim report directories are reproduced from converted real directories within the recorded tolerance
- [x] #3 The converter refuses a pending batch, a completed batch without saved rows, and an existing output directory
<!-- AC:END -->
