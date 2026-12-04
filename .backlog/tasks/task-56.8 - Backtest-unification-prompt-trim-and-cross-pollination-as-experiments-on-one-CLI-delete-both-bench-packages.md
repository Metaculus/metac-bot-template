---
id: TASK-56.8
title: >-
  Backtest unification: prompt-trim and cross-pollination as experiments on one
  CLI; delete both bench packages
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 04:52'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.7
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 64000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 8". Express the production-prompt, trimmed-prompt and three update arms as arm definitions, move the cross-pollination report code, add python -m metaculus_bot.backtest with manifest, plan, run, report and convert-legacy, add make backtest, and delete scripts/probes/cross_pollination_bench and prompt_trim_bench.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 New arm requests have the same prompt digests as the legacy fixture rows
- [x] #2 Mocked end-to-end tests for both experiments pass through the CLI, including resume and a batch run
- [x] #3 Cross-pollination parity holds through the CLI on fixtures and on the cited real directories
- [x] #4 Both bench packages and their Makefile targets are gone
<!-- AC:END -->
