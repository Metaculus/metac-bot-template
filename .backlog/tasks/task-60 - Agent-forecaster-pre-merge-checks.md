---
id: TASK-60
title: 'Agent forecaster: pre-merge checks'
status: Done
assignee: []
created_date: '2026-12-04 18:05'
updated_date: '2026-12-06 01:59'
labels: []
dependencies: []
priority: high
ordinal: 76000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Branch prompt-cleanup-ablations-bench carries the agent-forecaster change (plan: `scratch_docs_and_planning/agent_forecaster_plan_2026-12-03.md`; build ledger: `.superpowers/sdd/agent_forecaster_plan_2026-12-03/progress.md`). Built and committed; the offline suite passed (10,783 tests, 2026-12-04). Remaining before merge:

1. Done 2026-12-05, run 47547060644 (binary, multiple choice, numeric, discrete; no date question): 12/12 members, 4/4 published, Opus `forecast_method=continuation` with cache reads, $4.39 on the shared key ($1.10/question) plus about $0.41 Gemini on the personal Google key. Red only because AskNews is out of credit (task-62). Original item: the operator must dispatch the paid GitHub Actions smoke (`test_bot.yaml`) across all question types. It replaces the plan's section-9 checks 2 and 3. Read the logs for Astra service and key/model attribution; per-question all-in cost against about $3; `GAP_FILL_V2` wall time, tool calls and cache-read tokens on at least one binary and one multiple-choice question; peer-transcript size; any `RESEARCH_LOOP_FALLBACK` or continuation-fallback reasons; and `forecast_method=continuation` for the Opus member.
2. Dropped 2026-12-05: the operator declined a separate paid Mantic check of the direct Anthropic route (Mantic prizes are small; it is paid per question). The first scheduled Mantic run exercises that route.
3. Done 2026-12-05: pushed, CI green on dc762829, merged as 2f50b5b.
4. Done 2026-12-06: merge `2f50b5b` (PR #89, committer time 2026-12-06T01:56:19Z) is the `agent_forecaster` fine sub-era and the `triple_agent_forecaster` coarse bucket. Original item: add the era label to `metaculus_bot/performance_analysis/eras.py` at the merge-to-main committer timestamp.
5. Optional `/review`: WI-2 (`run_python`), WI-5 parts 2-3, WI-7 and the telemetry job were verified by gates, not line-read.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-04 Opus loop-only probe on post 45018 (EEA chikungunya 2026 count), output `scratch/agent_probe/20261204T180901822184Z`: loop 6 steps, 8 tool calls (4 fetches, 1 `run_python` on ECDC case_summary.csv), concluded in 33 s with 4 findings; every step after the first read the whole previous prompt from cache (168k read, 44k written); the continuation forecast read 43,929 of 49,939 prompt tokens from cache and was recorded as `forecast_method=continuation`; peer transcript was 42k chars (about 10.6k tokens) with no dry-run or structured forecast in it; forecast median 219 cases (ECDC: 219 as of 2 Dec) against 12 from a single call without the loop. Ledger dollars: about $0.51 (loop $0.31, continuation $0.06, native search $0.14; Gemini first-party search is off-ledger). AskNews failed (wallet depleted, task-62). Two earlier attempts were invalid: the question closed during the run (fast path), then the probe's own litellm wrapper had the wrong signature (fixed, committed). Remaining: Actions smoke, a separate operator-approved Mantic direct-route check, push and CI, era label at merge.
<!-- SECTION:NOTES:END -->
