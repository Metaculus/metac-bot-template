---
id: TASK-67
title: 'Model ability fit: heavy-tailed noise or finer periods'
status: To Do
assignee: []
created_date: '2026-12-04 23:56'
labels:
  - analysis
dependencies: []
priority: low
ordinal: 83000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When revisiting periods, center each model's period deviations over its observed cells; uncentered deviations assign some single-period model signal to the period term rather than the headline.

Most same-model gaps in the model-ability fit are carried by a few rows more than 100 points below the question mean, and pairwise gaps between the same co-members moved within one config era (o3 minus kimi -1.6 in late Sep 2025 vs +14.0 in Oct to Dec 2025). Two candidate changes, each judged with checks.kfold_by_question against the current hierarchical spec: (1) Student-t or two-component noise, which loses the closed-form offset integral and changes the estimand toward typical-question advantage; (2) periods by quarter inside each config era. Notes: scratch/model_ability/REVISION_NOTES.md. Related: task-63.
<!-- SECTION:DESCRIPTION:END -->
