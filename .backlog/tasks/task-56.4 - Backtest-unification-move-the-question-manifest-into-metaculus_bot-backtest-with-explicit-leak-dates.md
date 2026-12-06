---
id: TASK-56.4
title: >-
  Backtest unification: move the question manifest into metaculus_bot/backtest
  with explicit leak dates
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 01:07'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.2
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 60000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 4". Move the manifest builder, loader and question contexts; make the leak cutoff and newest-model release date required arguments instead of module constants; move the question sanitiser next to it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Old manifests (with and without type_quota) still load
- [x] #2 build_manifest refuses to run without both dates
- [x] #3 Research hash mismatch still raises
<!-- AC:END -->
