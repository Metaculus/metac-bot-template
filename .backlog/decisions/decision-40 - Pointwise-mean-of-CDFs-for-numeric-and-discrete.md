---
id: decision-40
title: Pointwise mean of CDFs for numeric and discrete
date: '2026-12-03 07:27'
status: accepted
---

## Context

Operator decision, 2026-12-02 (Pacific), after the Lake Mead miss (post 46340, question 46573): the November end-of-month
elevation resolved at 1,041.35 ft, above the 99th percentile of both Opus 5.5 and Gemini 4 Argon, while GPT-6.1 Sol had it
between its 95th and 97.5th. The published pointwise median scored -220.0 (spot baseline); the replayed pointwise mean
scores -93.5 on the same members, +126 spot-peer points. The miss itself was a research problem (all three members leaned
on the same short-horizon USBR projection); the aggregation only sets how much it costs. The operator prefers bounded
worst-case loss and accepts a tie on average score: the mean of the CDFs is the equal-weight mixture, so it keeps at least
1/k of each member's density at every outcome.

## Decision

Production (CONDITIONAL_STACKING with the stacker off) publishes the pointwise MEAN of the members' CDFs for numeric,
discrete and date questions on both platforms; binary and multiple choice keep the MEDIAN. Supersedes decision-9 "Mean
over median, ..." and decision-19 "Pointwise mean at k>=5" for the numeric family only; closes task-23. Commits 26169e12
(the change) and b99ef3c4 / 4bbdffc8 (the replay tool, `make aggregation_replay`).

Receipt: `scratch/aggregation_replay_2026-12-03/` in the artifacts repo (inputs: residual_2026-11-04 perf_all_tagged.json
plus the 2026-12-03 trace-index fall pulls; 1,000 eligible questions; the replayed median matches the published score
within 1 point on 371 of 386 artifact-class questions). Spot-peer change of the mean against the median, hierarchical
Student-t paired fit (questions nested in tournaments), strict sampler gate passed:

- Numeric family, artifact class, triple era (n=68): mean change +3.3 per question; posterior +1.4 [-2.4, +5.3],
  P(better) 0.81. Worst-decile mean score -88.8 to -61.0; minimum -220.0 to -104.5. By where the outcome fell under the
  median: outside the range +102.5 summed (17), upper tail +150.1 (5), lower tail +10.6 (3), centre -37.7 (43).

- The same cut without Lake Mead (n=67): +1.5 per question; worst-decile mean -61.1 to -49.5; minimum -106.8 to
  -104.5. Upper-tail gains drop from +150.1 to +23.7 summed; the out-of-range and centre rows are unchanged.
- Tail floor caveat: the replay pins open tails at the 1% grid floor, but production has lifted Metaculus open tails to
  2% since 2026-11-25 (`floor_published_tails`). Flooring both rules' out-of-range probabilities at 2% cuts the
  triple-era out-of-range gain from +102.5 to +51.7 summed (two questions go from +15.9 and +15.8 to about +0 and
  +2.5), so roughly half of that row would not recur under today's config.
- On the 104 artifact questions the 2026-11-24 replay also scored, the per-question changes agree within one point for
  95% of them (mean +0.19 then, +0.28 now); the headline moved because of the 27 newer artifact questions, Lake Mead
  among them.
- Numeric family, artifact class, all eras (n=131): +1.9 per question; posterior +1.4 [-2.1, +5.3], P 0.83.
- Numeric family, no recorded research class (pre-flip, five or six members, n=190): +2.9; posterior +0.6 [-2.8, +4.7],
  P 0.67; worst decile -67.1 to -47.8.
- The 50/50 median-mean blend lands between the two on every measure (triple era posterior +0.8 [-2.0, +3.7]): rejected.
- Binary, artifact, triple era (n=74): -0.06 per question; posterior +0.6 [-2.4, +3.9], P 0.68. Multiple choice,
  artifact, triple era (n=40): +0.56; posterior -0.3 [-3.9, +3.3], P 0.40. Both ties, so both stay on the median.
- The current four-member roster (sub-era fall_four_member) has no resolved numeric question in the replay yet: no read.

2026-12-04 event-scale prior sensitivity on this same cut: a half-normal scale of 2.5 gave posterior mean +1.37,
90% interval [-1.06, +3.90], and P(better) 0.836; scale 5 gave +1.39, [-1.62, +4.54], and 0.801. Both fits passed
the strict sampler gate with no divergences, maximum R-hat 1.0014, and minimum bulk and tail ESS above 8,100.
The previous scale of 5 is retained because the narrower scale had no independent rationale. Offline receipt:
`scratch/model_ability/event_prior_comparison.json`.

## Consequences

A pipeline-behaviour change: add the merge-to-main committer timestamp of the merge that lands 26169e12 to
`performance_analysis/eras.py` as a fine sub-era (task "Mean-pooling era boundary"). Re-read the numeric family with
`make aggregation_replay` once the four-member roster has about 30 resolved numeric questions; revisit only if the mean
is clearly worse there. Binary and multiple choice use the structural mean rule recorded in decision-42; their replay was neutral and does not establish a measured gain. The STACKER_OUTCOME value
`fallback_median` keeps its spelling (a telemetry contract) although CDF questions now pool by mean on that path.

Decision-42, accepted 2026-12-04, supersedes this sentence for binary and multiple-choice questions; the mean follows from the new panel structure, not a replay gain.
