---
id: TASK-56.12
title: >-
  Backtest unification: production experiment on the roster; delete backtest.py,
  benchmark/ and community_benchmark.py
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 05:48'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.8
  - TASK-56.3
  - TASK-56.11
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: high
ordinal: 68000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan: scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md, "Task 12". Add the production experiment (roster from llm_configs.py, production prompt, production ensemble through AggregationPipeline.base_combine, single-arm level report with the fidelity footer), then delete the old production backtest stack and its targets.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Roster models are derived from FORECASTER_LLMS and a roster change fails a test until the route table is updated
- [x] #2 The production ensemble equals what the mocked end-to-end pipeline publishes for the same member replies
- [x] #3 backtest.py, community_benchmark.py, metaculus_bot/benchmark and the old backtest modules are gone, with surviving tests retargeted
<!-- AC:END -->
