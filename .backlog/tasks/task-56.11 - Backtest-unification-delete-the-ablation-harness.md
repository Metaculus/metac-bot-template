---
id: TASK-56.11
title: 'Backtest unification: delete the ablation harness'
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 00:55'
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
- [x] #1 No reference to the ablation package remains in code, Makefile, pyproject.toml or how-to docs
- [x] #2 Recorded results that cite ablation runs keep their numbers in the docs
- [x] #3 tests/test_model_name_locations.py allowlist no longer names ablation files
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-03: metaculus_bot/performance_analysis/aggregation_replay.py (make aggregation_replay, decision-40) now replays member aggregation rules (median, mean, median-mean blend) on resolved round records through the shared member_replay and paired_comparison code. ablation/offline_replay.py's aggregation configs (median and mean baselines, vincentize, log pool) overlap it: when the ablation harness goes, fold any still-wanted rule into aggregation_replay as an arm rather than keeping a second aggregation replay.

Deleted 33,607 diff lines overall; 699 test functions were removed (623 from tests/ablation and 76 from the two standalone replay files). Both standalone files tested only ablation package behavior, so no surviving-code tests moved. Preserved the n=88 stacking result and removed obsolete runner instructions. Verification: focused tests 113 passed; make lint, make typecheck (0 errors), make lint_imports (6 contracts kept), and make test (10,853 passed, 31 skipped, 5 deselected). The roughly 184 test-function estimate in the plan was low; all measured tests were harness-specific.

Correction after commit: the committed diff contains 33,628 deleted lines (git show --numstat 2be29658), not the pre-commit working estimate of 33,612. The removed test-function count remains 699.
<!-- SECTION:NOTES:END -->
