---
id: TASK-60
title: 'Agent forecaster: pre-merge checks'
status: To Do
assignee: []
created_date: '2026-12-04 18:05'
updated_date: '2026-12-04 18:10'
labels: []
dependencies: []
priority: high
ordinal: 76000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Branch prompt-cleanup-ablations-bench carries the whole agent forecaster change (plan: scratch_docs_and_planning/agent_forecaster_plan_2026-12-03.md; build ledger: .superpowers/sdd/agent_forecaster_plan_2026-12-03/progress.md). Built, committed, full suite green (10,783 passed, 2026-12-04). Remaining before merge: (1) one Opus loop-only probe end to end (make probe_agent_forecaster ARGS="--post-id <id> --loop-only --max-usd 3 --i-accept-spend"; first faithful run started 2026-12-04 on post 45018 with Exa, Gemini and OpenRouter keys, AskNews depleted); read its per-call cache rows, tool and python calls, transcript size, refusal handling, dollars. (2) Operator-dispatched GitHub Actions smoke of the whole bot (paid; test_bot.yaml). (3) Push the branch (operator authorization) and get CI green. (4) Add the era label agent-forecaster-2026-12 to metaculus_bot/performance_analysis/eras.py at the merge-to-main committer timestamp. (5) Optional /review: WI-2 (run_python), WI-5 parts 2-3, WI-7 and the telemetry job were verified by gates, not line-read.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-04 Opus loop-only probe on post 45018 (EEA chikungunya 2026 count), output scratch/agent_probe/20261204T180901822184Z: loop 6 steps, 8 tool calls (4 fetches, 1 run_python on ECDC case_summary.csv), concluded itself in 33 s with 4 findings; every step after the first read the whole previous prompt from cache (168k read, 44k written); the continuation forecast read 43.9k of its 49.9k prompt from cache and was recorded as forecast_method=continuation; peer transcript 42k chars (about 10.6k tokens) with no dry-run or structured forecast in it; forecast median 219 cases (ECDC: 219 as of 2 Dec) against 12 from a single call without the loop. Ledger dollars $0.51 (loop $0.31, continuation $0.06, native search $0.14; Gemini first-party search is off-ledger). AskNews failed (wallet depleted, task-62). Two earlier attempts were invalid: the question closed during the run (fast path), then the probe's own litellm wrapper had the wrong signature (fixed, committed). Remaining for this task: Actions smoke, push and CI, era label at merge.
<!-- SECTION:NOTES:END -->
