---
id: TASK-55
title: 'Prompt trim: add-back arm for the generic binary steps'
status: To Do
assignee: []
created_date: '2026-12-02 23:55'
labels:
  - prompt
  - analysis
dependencies: []
priority: low
ordinal: 55000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up to backlog task-52 (operator: try eventually). The trimmed prompt lost about 1 spot-peer point vs production over 234 questions x 3 cheap models, mostly on binary in the July-August batches. Test one extra arm: trimmed prompt plus the count-process rule plus the generic binary steps it dropped (resolution decomposition and conjunctive clause pricing, anchor on your math, explicit base-rate statement), one draw per model on the same 234 questions, own run directory. About 2.80 USD at sync prices, about half with the batch API. If it closes most of the gap, those steps are what earn the point.
<!-- SECTION:DESCRIPTION:END -->
