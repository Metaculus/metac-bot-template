---
id: TASK-56.10
title: 'Backtest unification: section-strip as an experiment'
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 05:36'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.8
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 66000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 10". Wire the four research-variant arms (full research, minus gap-fill v1, minus v2, minus both) on the shared runner and the standard report.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A question lacking the removed section is skipped for that arm with status skipped_not_applicable
- [x] #2 Mocked end-to-end test passes
- [x] #3 Nothing is left under scripts/probes/bench_common
<!-- AC:END -->
