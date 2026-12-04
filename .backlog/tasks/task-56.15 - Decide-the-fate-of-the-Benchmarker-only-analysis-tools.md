---
id: TASK-56.15
title: Port the Benchmarker-only analysis tools to run-directory format 2
status: In Progress
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 18:14'
labels:
  - backtest
  - code-quality
dependencies:
  - TASK-56.12
references:
  - scratch_docs_and_planning/backtest_unification_plan_2026-12-03.md
parent_task_id: TASK-56
priority: low
ordinal: 71000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Nothing produces benchmarks/*.jsonl any more. Operator (2026-12-04): every tool that existed must work on the new output; a tool is deleted only if it is superseded and pointless, stated with the evidence, never because it is incompatible. Tools: analyze_correlations.py and its Makefile targets, metaculus_bot/ensemble_analysis/, scoring_patches.py, scoring_extraction.py, scoring_diagnostics.py, the forecasting-tools benchmark displayer. Inventory: scratch_docs_and_planning/backtest_tool_port_inventory_2026-12-04.md (in progress). Also covers any capability of the deleted stacks that the plan did not name as dropped.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every capability in the inventory is ported to run-dir v2, already covered (cited), or deleted as superseded with the reason recorded
- [ ] #2 Each ported tool runs on the real converted November directory and its output has been read
- [ ] #3 Tests use committed fixtures; Makefile targets and docs point at the ported tools
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-04: inventory done (scratch_docs_and_planning/backtest_tool_port_inventory_2026-12-04.md); port plan scratch_docs_and_planning/backtest_tool_port_plan_2026-12-04.md. Superseded and to be deleted with reasons there: scoring_patches/extraction/diagnostics (Benchmarker community-baseline monkey patches), benchmark_identity, cdf_cache. Everything else ported, plus a Benchmarker-to-format-2 converter for the 169 historical benchmarks/ files.
<!-- SECTION:NOTES:END -->
