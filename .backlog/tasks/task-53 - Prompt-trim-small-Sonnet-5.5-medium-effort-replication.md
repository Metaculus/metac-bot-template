---
id: TASK-53
title: 'Prompt trim: small Sonnet 5.5 (medium effort) replication'
status: Done
assignee: []
created_date: '2026-12-02 21:14'
updated_date: '2026-12-03 02:06'
labels:
  - prompt
  - analysis
dependencies: []
priority: low
ordinal: 53000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Operator wants a small replication of the prompt-trim bench (backlog task-52) on Sonnet 5.5 at medium effort, to check that the cheap-model result holds on a frontier-tier model. Not before the design is agreed with the operator: question count, which batches (current-prompt draws would need to be paid for, two per question), whether one or two trimmed draws, and spend. Raised 2026-12-02.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-03: Sonnet 5.5 medium replication run through the Batch API on the shared key (60 questions: 20 binary from the first58 set, 10+10 MC and 10+10 numeric from the first58 and July sets; two current-prompt draws and one trimmed draw each, 180 calls, all scored by the block rung). Spend $4.84 at batch prices, about 64% of the $7.6 estimate. Trimmed minus current, spot-peer points, production type weights renormalized without discrete (binary 0.565, MC 0.192, numeric 0.243): normal fit -0.51 [90%: -4.43, +3.39], P(trimmed better) 0.42, P(loss > 2) 0.27; Bayesian bootstrap -0.09; Student-t -0.66 [-2.87, +1.62]. Equal type weights: -0.84. Raw means by type: binary +1.2, MC -6.8, numeric +2.0 (n 20 each). Same 60 questions, raw trimmed-minus-current means: deepseek -3.75 (se 2.6), glm -0.89 (2.8), haiku +2.87 (3.4), sonnet -1.22 (2.5). Sonnet current-prompt level 30.0 peer points versus deepseek 24.7, glm 21.4, haiku 18.1 on the same questions. Tails: forecasts below -50 were 11.7% current and 13.3% trimmed. Completion tokens -38% (1234 to 760). Sonnet reported 0 reasoning tokens at medium effort in both batch and a sync check (both send the same reasoning setting, so this shows only that the two paths agree); completion tokens run about 1.5x an o200k count of the visible reply, which fits Claude's tokenizer and leaves no room for long hidden thinking. Production does not run Sonnet, so there is no production config to compare. Receipts: scratch/probes/prompt_trim_sonnet_20261203_prodweights/SUMMARY.md (and prompt_trim_sonnet_20261203 for equal weights); runs in cross_pollination_bench_20261126T044017Z, cross_pollination_bench_20261202T073202Z, prompt_trim_bench_20261202T035925Z, prompt_trim_bench_20261202T073603Z. Verdict: Sonnet's result is consistent with the three-model pooled estimate (-1.1) and too noisy to move it. Sonnet's MC deficit (-6.8 raw) is two questions: 44377 (clinicaltrials.gov chatbot study count, -74) and 44551 (hottest state, -63), each a single trimmed draw against two current draws that agree with each other; the other 18 MC questions average +0.02, and the other three models did not lose on those two questions. The count question fits the decision to re-add the count-process rule (46136, the November version of the same count question, was -22). DeepSeek's MC deficit on the same 20 questions (-11.0) does not depend on those two (-12.6 without them). Sonnet 5.5 was listed on OpenRouter on 2026-09-28, before the 2026-10-17 after-release cutoff, so the after-release split (+1.35, 19 questions) also holds for Sonnet.
<!-- SECTION:NOTES:END -->
