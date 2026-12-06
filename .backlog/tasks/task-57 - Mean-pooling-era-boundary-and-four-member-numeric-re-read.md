---
id: TASK-57
title: Mean-pooling era boundary and four-member numeric re-read
status: To Do
assignee: []
created_date: '2026-12-03 07:27'
updated_date: '2026-12-06 01:59'
labels:
  - aggregation
  - numeric
  - analysis
dependencies: []
priority: medium
ordinal: 72000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add the merge-to-main committer timestamp of the merge that lands 26169e12 (numeric, discrete and date questions pooled by the pointwise mean of the CDFs) to metaculus_bot/performance_analysis/eras.py as a fine sub-era. Once the four-member roster has about 30 resolved numeric questions, re-run make aggregation_replay on the newest round files and read the numeric family's four_member_roster cut. Decision: "Pointwise mean of CDFs for numeric and discrete".
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-06: 26169e12 landed in merge 2f50b5b (PR #89), so its boundary is the agent_forecaster sub-era in eras.py. The boundary part is done; the numeric re-read remains.
<!-- SECTION:NOTES:END -->
