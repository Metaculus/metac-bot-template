---
id: TASK-65
title: CI test job slowed to about 14 minutes
status: To Do
assignee: []
created_date: '2026-12-04 20:33'
labels: []
dependencies: []
priority: low
ordinal: 81000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On PR 89 (2026-12-04) the CI test job took about 14 minutes; the workflow comment records a 245 s maximum before. Locally, tests/test_model_ability.py and tests/backtest alone take 153 s, led by three model-ability sampler tests at about 20 s each (simulation recovery, calibration recovery, replicate refit) and the backtest end-to-end tests (17 s, 13 s). Profile the full suite with --durations on a CI-like two-core run and cut sampler draws or chains in the recovery tests where the assertion still has power; do not drop or skip them.
<!-- SECTION:DESCRIPTION:END -->
