---
id: TASK-56.16
title: 'Backtest unification: remove leftover bench naming'
status: Done
assignee: []
created_date: '2026-12-04 06:30'
updated_date: '2026-12-04 06:42'
labels:
  - infra
dependencies: []
parent_task_id: TASK-56
type: chore
ordinal: 73000
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No bench model aliases, types, or resolution helper remain in the backtest package or its callers.
- [x] #2 Backtest terminology is used in the requested docs and errors, with saved output strings unchanged.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Rename the remaining bench model constants and type alias, rename the manifest resolution helper and update all importers, and correct the requested backtest descriptions. Preserve serialized result fields and generated report headings. Run the targeted backtest tests and the required free gates, then commit by explicit path.
<!-- SECTION:PLAN:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Renamed leftover model and resolution-helper identifiers, updated the requested backtest descriptions and report error, and preserved saved output strings. Targeted backtest tests passed; lint, typecheck, and import lint passed. The one full make test run had 1 unrelated known-api-wiring failure caused by the concurrent run_python tool addition.
<!-- SECTION:FINAL_SUMMARY:END -->
