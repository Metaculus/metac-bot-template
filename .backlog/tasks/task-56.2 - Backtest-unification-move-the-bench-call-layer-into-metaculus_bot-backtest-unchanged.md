---
id: TASK-56.2
title: >-
  Backtest unification: move the bench call layer into metaculus_bot/backtest
  unchanged
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 00:34'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.1
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 58000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 2". Relocate the paid-call, batch, lock, prompting and reply-scoring modules from scripts/probes into metaculus_bot/backtest with renamed types and no behaviour change; cut the batch module's imports of cross-pollination types; move their tests unchanged. Delete the section-strip bench now, keeping only its bundle-splitting text functions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Moved tests pass with import changes only
- [x] #2 The two remaining bench CLIs still reproduce the committed legacy fixtures
- [x] #3 No backtest call code is left under scripts/probes/bench_common except cli_support.py
<!-- AC:END -->
