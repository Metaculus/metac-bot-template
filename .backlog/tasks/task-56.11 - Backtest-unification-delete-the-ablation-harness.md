---
id: TASK-56.11
title: 'Backtest unification: delete the ablation harness'
status: To Do
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-03 07:49'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.2
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 67000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 11". Delete metaculus_bot/ablation, tests/ablation and their fakes, the ablation Makefile targets and every reference. Operator signed off on 2026-12-03. Can be done any time after the call-layer move.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No reference to the ablation package remains in code, Makefile, pyproject.toml or how-to docs
- [ ] #2 Recorded results that cite ablation runs keep their numbers in the docs
- [ ] #3 tests/test_model_name_locations.py allowlist no longer names ablation files
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-03: metaculus_bot/performance_analysis/aggregation_replay.py (make aggregation_replay, decision-40) now replays member aggregation rules (median, mean, median-mean blend) on resolved round records through the shared member_replay and paired_comparison code. ablation/offline_replay.py's aggregation configs (median and mean baselines, vincentize, log pool) overlap it: when the ablation harness goes, fold any still-wanted rule into aggregation_replay as an arm rather than keeping a second aggregation replay.
<!-- SECTION:NOTES:END -->
