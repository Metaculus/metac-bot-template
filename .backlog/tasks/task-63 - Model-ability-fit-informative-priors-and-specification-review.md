---
id: TASK-63
title: 'Model ability fit: informative priors and specification review'
status: To Do
assignee: []
created_date: '2026-12-04 18:05'
labels: []
dependencies: []
priority: medium
ordinal: 79000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Bayesian model-ability fit (metaculus_bot/performance_analysis/model_ability.py; commits 5ae8f33d, c3910feb; docs/performance_analysis.md "Model ability on one scale") is in for review. Operator intent (2026-12-04): keep weighting by signal (rows over noise variance), replace uniform/flat priors with informative ones, consider specification changes that reduce variance, and check bias. Open questions: where the 94 gemini-3-flash-preview rows come from (operator does not recall it as a forecaster); whether gemini-3.1-pro scoring below gemini-3-pro is an era artifact; cross-era bridge drift (gemini-3.1-pro split by era 9.7 points; grok-4-fast paid vs free 8.7 points). Review notebook: notebooks/model_ability_review.py (being written 2026-12-04).
<!-- SECTION:DESCRIPTION:END -->
