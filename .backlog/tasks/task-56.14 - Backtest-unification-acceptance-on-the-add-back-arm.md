---
id: TASK-56.14
title: 'Backtest unification: acceptance on the add-back arm'
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 18:14'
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
- [x] #1 The arm lands with no change to shared harness code
- [x] #2 make backtest plan on the converted first-58 directory prints 174 calls and no production-prompt calls
- [x] #3 No paid call is made without the operator approving that exact command and cost
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-04: AC1 met. The arm landed in cf9f2bdf (experiments/prompt_trim.py and its test only); d4c9d350 named the three incident rules as constants in prompts.py with the rendered prompt byte-identical, and 5487f4e5 added e2e fixture replies. No runner, call-layer or report code changed. Cost re-estimate from `make backtest plan`: full run 762 calls, about 3.86 USD at batch prices (November 0.41, July 0.32, bonus 0.84 for haiku, deepseek and glm; Sonnet 2.28 on 60 questions), up from the 2.50 in the description. Waiting on operator sign-off for the Haiku smoke and the full run.

2026-12-04 correction (operator): acceptance is a few calls on a cheap model, not the 762-call run. The 762-call add-back comparison is task-55 research, not acceptance, and is not proposed. Smoke running: 5 Haiku batch calls on the November directory, planned cost 0.0098 USD, cap 0.05 USD, log ~/logs/smoke_56_14.log.

2026-12-04: Haiku batch smoke clean. 5 calls on November questions 46139, 46291, 46333, 46424, 46525 for arm trimmed_plus_incident_rules_prompt; all 5 reached status scored with parsed forecasts and full replies (e.g. q46333 forecast 0.3); total cost 0.0107 USD against a 0.05 cap; EXITCODE=0. Log ~/logs/smoke_56_14.log.
<!-- SECTION:NOTES:END -->
