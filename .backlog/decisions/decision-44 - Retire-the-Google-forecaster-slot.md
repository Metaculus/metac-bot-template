---
id: decision-44
title: Retire the Google forecaster slot
date: '2026-12-04 09:48'
status: accepted
---
## Context

The agent-forecaster roster replaces the Google forecaster slot with Astra and makes the Opus research driver a published member, alongside Sol. In the fall trace index, Gemini 4 Argon scored -0.6 spot-peer points relative to the published result over 60 questions; the leaderboard's same-model comparison was 16.9 as an agent versus -1.3 as a single prompt on about 60 questions, with a wide interval. Google announced Argon requests rerouting to Carbon on 2026-12-15, but the plan notes that OpenRouter routing was unconfirmed and Carbon at high effort hit the forecaster deadline on 3 of 3 November questions. Receipts: `scratch_docs_and_planning/ranks_metac_leaderboard_2026_12_03.txt`, `scratch/residual_2026-12-01/perf_fall-futureeval-2026.json`, `docs/roster_history.md`, and `scratch_docs_and_planning/agent_forecaster_plan_2026-12-03.md` section 2.

## Decision

Accept retirement of the Google forecaster slot as part of the agent-forecaster roster change. This closes the prior Carbon-versus-Argon investigation; it does not claim the small fall trace-index comparison alone establishes a general model ranking.

## Consequences

The published panel for this era is Opus 5.5, GPT-6.2 Astra and GPT-6.1 Sol. The Google forecaster slot is removed; first-pass Gemini grounded search remains a separate research provider. Backlog task-9 is overtaken by this decision.
