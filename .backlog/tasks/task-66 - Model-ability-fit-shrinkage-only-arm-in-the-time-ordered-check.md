---
id: TASK-66
title: 'Model ability fit: shrinkage-only arm in the time-ordered check'
status: To Do
assignee: []
created_date: '2026-12-04 23:56'
labels:
  - analysis
dependencies: []
priority: low
ordinal: 82000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The earlier baseline-score analysis reported a 25-point log-density advantage (SE 2.7) for the hierarchical spec on questions from 2026-10-01, but its training data included outcomes resolved after the cutoff. The pooled spec places models without earlier questions from a zero-sum normal(20) prior. Add a third arm with normal(0, tau) abilities and no vendor, trend or tier terms, scored with checks.held_out_scores on the corrected as-of-cutoff split, to separate the value of the structure from plain shrinkage. Free and offline. Related: task-63.
<!-- SECTION:DESCRIPTION:END -->
