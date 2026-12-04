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
The hierarchical spec beats the pooled spec by 25 (se 2.7) on questions from 2026-10-01 fitted on earlier ones, but the pooled spec places models without earlier questions from a zero-sum normal(20) prior. Add a third arm with normal(0, tau) abilities and no vendor, trend or tier terms, scored with checks.held_out_scores on the same split, to separate the value of the structure from plain shrinkage. Free and offline; about 5 minutes of fitting. Related: task-63.
<!-- SECTION:DESCRIPTION:END -->
