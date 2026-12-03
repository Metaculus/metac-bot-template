---
id: TASK-56.1
title: >-
  Backtest unification: record legacy baselines and commit legacy-format
  fixtures
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-03 20:47'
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
- [x] #1 Baseline directory holds legacy results, paired rows and the exact commands for every cited directory, including a three-model copy of the November cross-pollination directory
- [x] #2 Posterior tolerance for the parity gate is measured and recorded
- [x] #3 tests/fixtures/backtest_legacy/ is committed, including the three hand-made schema variants
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Baselines and commands: scratch/backtest_unification_baseline_2026-12-03/COMMANDS.md (local). Paired rows reproduce exactly. Recorded results differ from today's legacy code only through later deliberate commits: 1e151a04 (likelihood ratio averages draws within a question; recorded values are the squares of fresh ones), ed6d5116 (prompt-trim token means leave out missing ensemble rows), and the November analysis.json predates 730584bd and cannot be reproduced; the fresh outputs are the baseline. Posterior tolerance: exact (same-seed repeats identical). Fixtures 556 kB, above the 300 kB target.
<!-- SECTION:NOTES:END -->
