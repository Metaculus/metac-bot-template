---
id: TASK-52
title: 'Prompt trim bench: long production prompt vs incident-rules-only prompt'
status: To Do
assignee: []
created_date: '2026-12-02 04:22'
updated_date: '2026-12-02 19:15'
labels:
  - prompt
  - analysis
dependencies: []
priority: medium
ordinal: 52000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Does the long production forecaster prompt beat a trimmed one that keeps only the incident-backed rules (status quo, window rule, soft clock, history discharged, remaining exposure and hazard, count-in-period, null-result reading, metric echo, market clause, own-knowledge labelling, MC calibration line, numeric forecastability and units) and drops the persona, the phased template and the generic checklist (also cut: Boolean decomposition and clause pricing, anchor on your math, count-process rule)? Bench: scripts/probes/prompt_trim_bench (make prompt_trim_bench), which reuses the cross-pollination run's two DeepSeek first draws as the current-prompt arm.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-02: first run, DeepSeek V4.1 Flash 1017 at medium effort, the 58 cross-pollination questions, one trimmed call each ($0.40; run dir scratch/probes/prompt_trim_bench_20261202T035925Z/, SUMMARY.md). Trimmed minus mean of the two current draws, peer points per question: Student-t -1.3 [90% -4.8, +2.0], P(trimmed better) 0.26; Bayesian bootstrap by event -3.2 [-7.7, +0.6], P 0.08; the fits disagree because four questions carry the mean (MC 46136 -84, MC 46141 -64, numeric 46143 -50, MC 46138 -32). By type, raw paired mean: binary +4.0 (n=28), discrete -1.1, MC -19.5, numeric -9.6 (n=10 each). Binary Brier 0.150 trimmed vs 0.166 current, ECE 0.04 vs 0.10 (noisy). On binary, numeric and discrete the trimmed forecasts move about as far from current draw 1 as current draw 2 does (binary 4.0 vs 4.3 points), on MC somewhat more (7.0 vs 5.5). Trimmed used 26% fewer completion tokens, 8% fewer prompt tokens, 19% less time. After-release subset (27): Student-t -1.0, bootstrap +0.3. No decision rule was set. Candidate next increments: GLM and Haiku trimmed arms on the same 58 (their current draws exist in the same cross-pollination run), and a look at whether the cut tail and scenario items matter on MC and numeric.

2026-12-02: Haiku 5.5 trimmed arm done (58/58 first-rung parses, $0.25). Haiku trimmed minus current: raw +2.0, Student-t +0.05 [-3.2, +3.8]; numeric +13.4 raw (45607 +120), binary -2.1. Pooled hierarchical fit with partial pooling by model (DeepSeek and Haiku): -0.5 [-3.8, +2.9]; model offsets both about -0.6. Two-model mean ensemble: raw +0.07, Student-t -2.2 [-4.3, -0.2] vs normal -0.15 (fits disagree; Student-t ESS 520, normal 56 divergences). Haiku completion tokens -45%. GLM 5.3 Flash blocked: every call to the pinned Z.AI endpoint returns HTTP 405 at the gateway (endpoint degraded on OpenRouter, 40-57% uptime 04:58-05:09 UTC); root cause not yet confirmed.

2026-12-02: Extended with a second batch of 50 questions forecast 2026-07-01..07-27 (summer FutureEval/Cup; quota binary 18, numeric 13, MC 12, discrete 7, earliest first; event map groups three linked pairs). Current prompt rerun with two draws per model and saved in scratch/probes/cross_pollination_bench_20261202T073202Z (cross-pollination row format, reusable); trimmed arm in scratch/probes/prompt_trim_bench_20261202T073603Z. 300 calls, all first-rung parses, about $2.30 (DeepSeek at weekday peak price). Combined 108-question report scratch/probes/prompt_trim_combined_20261202: pooled trimmed-minus-current Student-t -0.24 [-2.0, +1.6], normal -1.4 [-4.9, +2.0], bootstrap by event -1.4 [-3.7, +1.0] (P trimmed better 0.16); DeepSeek -1.2 [-4.0, +1.4], Haiku +0.8 [-2.3, +4.2]; two-model mean -1.2 [-3.1, +0.6] (both likelihoods agree). New batch alone: DeepSeek -2.3, Haiku -2.3 raw. Completion tokens -26% DeepSeek, -44% Haiku. All fits pass the strict sampler gate. GLM still blocked: Z.AI endpoint status -5, 20% uptime (2026-12-02 08:20 UTC).

2026-12-02 (evening): GLM 5.3 Flash added on all 108 questions (Z.AI back at 100% uptime; first batch rerun 58/58, new batch current x2 and trimmed; about $0.50 total). Z.AI returns an empty completion every time for 44267 (PLA aircraft in Taiwan's ADIZ), so GLM has 107 questions; the bench used to score empty replies through the LLM salvage rung (-222 and -86 peer points) and now treats them as failed calls (commit 656b31a5). Headline effect is now weighted by the production type mix (Metaculus since May: binary 0.497, numeric 0.214, MC 0.169, discrete 0.12; commit f12248d7); before, it was the intercept over a hypothetical type population. Report scratch/probes/prompt_trim_combined_20261202_prod_mix: pooled over three models, normal -0.38 [90% -2.34, +1.59], P(loss > 2) 0.09; bootstrap -0.25 [-1.95, +1.57]; Student-t -0.59 [-1.62, +0.45]. DeepSeek normal -2.1 [-4.9, +0.7], GLM +1.1 [-2.2, +4.4], Haiku 0.0 [-3.2, +3.3]. Tails: forecasts below -50 peer points 11.8% trimmed vs 10.8% current (difference +0.9 points [-1.0, +2.8]); swings beyond 30 or 50 points between trimmed and current draw 1 match the current draw 2 reference. Completion tokens -26% DeepSeek, -44% Haiku, -48% GLM. All fits pass the strict gate. The analysis.json sample-size field there predates commit a29d0b69 (it ignored the three models per question): about 107 questions for +/-2 at 90%, about 430 for +/-1. Next: Haiku on the 126 unused questions forecast since July 1 (manifest scratch/probes/cross_pollination_bench_20261202T185046Z with a 19-event map at scratch/probes/prompt_trim_bonus_event_map.json; dry-run estimate $1.18 current arm plus about $0.6 trimmed), pending operator sign-off.
<!-- SECTION:NOTES:END -->
