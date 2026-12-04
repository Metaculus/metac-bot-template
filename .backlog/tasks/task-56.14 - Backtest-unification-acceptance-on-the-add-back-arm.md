---
id: TASK-56.14
title: 'Backtest unification: acceptance on the add-back arm'
status: In Progress
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 06:14'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.13
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 70000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 14". Add the task-55 arm (trimmed prompt plus the four incident rules) as an arm definition only. The diff must touch nothing but experiments/prompt_trim.py, its test and prompt pins. Then stop for operator sign-off on a Haiku batch smoke (cents) and the full run (about 2.50 USD at batch prices).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The arm lands with no change to shared harness code
- [x] #2 make backtest plan on the converted first-58 directory prints 174 calls and no production-prompt calls
- [ ] #3 No paid call is made without the operator approving that exact command and cost
<!-- AC:END -->
