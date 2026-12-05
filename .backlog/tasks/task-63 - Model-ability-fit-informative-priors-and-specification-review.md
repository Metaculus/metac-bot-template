---
id: TASK-63
title: 'Model ability fit: informative priors and specification review'
status: To Do
assignee: []
created_date: '2026-12-04 18:05'
updated_date: '2026-12-04 23:56'
labels: []
dependencies: []
priority: medium
ordinal: 79000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Bayesian model-ability fit (metaculus_bot/performance_analysis/model_ability.py; commits 5ae8f33d, c3910feb; docs/performance_analysis.md "Model ability on one scale") is in for review. Operator intent (2026-12-04): keep weighting by signal (rows over noise variance), replace uniform/flat priors with informative ones, consider specification changes that reduce variance, and check bias. Open questions: where the 94 gemini-3-flash-preview rows come from (operator does not recall it as a forecaster); whether gemini-3.1-pro scoring below gemini-3-pro is an era artifact; cross-era bridge drift (gemini-3.1-pro split by era 9.7 points; grok-4-fast paid vs free 8.7 points). Review notebook: notebooks/model_ability_review.py (being written 2026-12-04).
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Assess a cluster bootstrap sensitivity check for dependence between questions about the same event; the current likelihood and held-out standard errors treat questions as independent.

2026-12-04 review notebook done: notebooks/model_ability_review.py, export scratch/model_ability/model_ability_review.html and .pdf (commits 4070f5ae, 86b32075). gemini-3-flash-preview was a production member 2026-01-07 (56f88bd3) to 2026-02-14 (096b388a); its rows are real. gemini-3.1-pro and gemini-3-pro share no questions; 3.1-pro pre-flip rows sit +1.7 above 3-pro (90% -8.1 to +11.6), so the pooled deficit comes from post-flip rows (era artifact fits). Top proposals: per-model per-era deviation with learned scale; paid replay of current members on archived questions (needs approval); hierarchical ability prior normal(0, tau) replacing the sd-20 zero-sum prior. Question offset prior is the only flat one; the notebook recommends keeping it flat.

2026-12-04 hierarchical revision (commits 4bbb2229, 9b153f9e; older baseline-score units and a forward split that included outcomes resolved after the cutoff): vendor, release-date spline, size tier, model, model-by-type and model-by-period deviations (half-normal(5) spreads, non-centered), free-route term, production-mix headline; chains now parallel (fit about 2 min). Strict gate clean (R-hat 1.001, min bulk ESS 7,450, 0 divergences). Held-out against the pooled spec: 10-fold by question +4.9 (se 6.4), questions from 2026-10-01 fitted on earlier ones +25.2 (se 2.7), PSIS-LOO +5.9 (se 5.8; 13 Pareto k above 0.7). Current members' 90% widths 22 to 16 points; no current pair settled. Same-model gaps explained: grok free/paid is a window effect (OpenAI co-members moved, tail-poor free weeks); gemini-3.1-pro May-July dip is numeric near misses under that period's thin-tailed CDF. Notes: scratch/model_ability/REVISION_NOTES.md; review notebook notebooks/model_ability_review.py.
<!-- SECTION:NOTES:END -->
