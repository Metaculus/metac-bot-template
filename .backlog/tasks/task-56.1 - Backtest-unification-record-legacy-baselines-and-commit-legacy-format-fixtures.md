---
id: TASK-56.1
title: >-
  Backtest unification: record legacy baselines and commit legacy-format
  fixtures
status: To Do
assignee: []
created_date: '2026-12-03 06:55'
labels:
  - backtest
  - code-quality
dependencies: []
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 57000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 1". With the legacy bench code as it stands, record the deterministic outputs for every run and report directory cited in task-52 and task-53, measure how reproducible the fits are, and commit small legacy-format fixture run directories with their legacy outputs. No production code changes; all free.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Baseline directory holds legacy results, paired rows and the exact commands for every cited directory, including a three-model copy of the November cross-pollination directory
- [ ] #2 Posterior tolerance for the parity gate is measured and recorded
- [ ] #3 tests/fixtures/backtest_legacy/ is committed, including the three hand-made schema variants
<!-- AC:END -->
