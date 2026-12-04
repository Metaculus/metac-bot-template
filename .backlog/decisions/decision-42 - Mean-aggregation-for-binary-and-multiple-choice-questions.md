---
id: decision-42
title: Mean aggregation for binary and multiple-choice questions
date: '2026-12-04 09:48'
status: accepted
---
## Context

The 2026-12-03 aggregation replay found mean and median within noise on today's exchangeable panel: binary triple era +0.57 spot-peer points [-2.40, +3.85] and multiple choice -0.32 [-3.92, +3.28]. This is not evidence of a measured gain. The new panel is structurally different because Opus researches in the loop and then forecasts from what it read, while Astra and Sol read its transcript; a three-member median can give the information-leading member no weight. Receipt: `scratch/aggregation_replay_2026-12-03/report.md` and `scratch_docs_and_planning/agent_forecaster_plan_2026-12-03.md` section 2.

## Decision

Accept the arithmetic mean for binary and multiple-choice forecasts on structural grounds for the new non-exchangeable panel. The replay is neutral and does not show a gain. This supersedes decision-9's rejection of mean-over-median and decision-11's rejection of the correct-dissenter rationale. It also supersedes the binary and multiple-choice sentence in decision-40 that says these types return only after a replay shows a gain.

## Consequences

Binary and multiple-choice aggregation follows the same mean rule as the other question types in the `agent-forecaster-2026-12` era. The change is a design decision, not a claimed replay win.
