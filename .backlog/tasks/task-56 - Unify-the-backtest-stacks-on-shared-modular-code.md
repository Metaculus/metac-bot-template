---
id: TASK-56
title: Unify the backtest stacks on shared modular code
status: In Progress
assignee: []
created_date: '2026-12-03 06:06'
updated_date: '2026-12-04 06:23'
labels:
  - infra
  - analysis
dependencies: []
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
priority: high
ordinal: 56000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
P0 per operator (2026-12-03): all backtests must run on shared modular code, never one-off backtest logic. Today there are three stacks (backtest.py with metaculus_bot/backtest and benchmark; metaculus_bot/ablation; the scripts/probes benches with bench_common), each with its own question set, model-call path, resume logic and reports, so batch API support and the BYOK cost fix reached only the probe benches. Next step: a planning session (research pass, approaches for the operator, Fable design doc, staged plan); no building before the operator approves the design. Handoff: scratch_docs_and_planning/backtest_unification_handoff_2026-12-03.md. Subsumes task-54; task-55 (add-back arm) waits on it.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-03: design agreed with the operator (one staged runner under metaculus_bot/backtest; archive-only research; delete the ablation harness and the old production backtest; one reply-to-prediction function shared with production). Plan with design, fidelity limits, 14 staged tasks and the verification strategy: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md. Subtasks task-56.1 to task-56.14 follow the plan; task-56.15 is an open operator decision on the Benchmarker-only analysis tools.
<!-- SECTION:NOTES:END -->
