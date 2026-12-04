---
id: decision-43
title: Remove gap-fill v1
date: '2026-12-04 09:48'
status: accepted
---
## Context

The agent-forecaster plan removes gap-fill v1. In the 2026-12-01 `score_ghosts` run, adding v1's section moved the driver toward the outcome 30 times and away 30 times; this measures the driver, not the published panel. Two of the 12 reviewed worst fall losses anchored on small reference classes produced by v1. The pass costs about $0.18 per question. Receipt: `scratch/residual_2026-12-01/perf_fall-futureeval-2026.json`, `scratch/fall_loss_dossiers_2026-12-03/DIAGNOSIS.md`, and `scratch_docs_and_planning/agent_forecaster_plan_2026-12-03.md` section 2.

## Decision

Accept removal of gap-fill v1 as part of the one-loop agent forecaster change. The 30/30 driver tally is neutral and is not a panel-level effect estimate; the decision is also informed by the v1 reference-class failures and its cost.

## Consequences

The gap-fill v1 implementation and its v1-only configuration are removed in the same change. The fall preregistration records the resulting change in the `agent-forecaster-2026-12` era. Backlog tasks task-10 and task-17 are overtaken by decisions 43 and 41, respectively.
