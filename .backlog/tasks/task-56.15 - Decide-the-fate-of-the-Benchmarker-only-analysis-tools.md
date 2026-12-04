---
id: TASK-56.15
title: Port the Benchmarker-only analysis tools to run-directory format 2
status: Done
assignee: []
created_date: '2026-12-03 06:55'
updated_date: '2026-12-04 20:08'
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
- [x] #1 Every capability in the inventory is ported to run-dir v2, already covered (cited), or deleted as superseded with the reason recorded
- [x] #2 Each ported tool runs on the real converted November directory and its output has been read
- [x] #3 Tests use committed fixtures; Makefile targets and docs point at the ported tools
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-04: inventory done (scratch_docs_and_planning/backtest_tool_port_inventory_2026-12-04.md); port plan scratch_docs_and_planning/backtest_tool_port_plan_2026-12-04.md. Superseded and to be deleted with reasons there: scoring_patches/extraction/diagnostics (Benchmarker community-baseline monkey patches), benchmark_identity, cdf_cache. Everything else ported, plus a Benchmarker-to-format-2 converter for the 169 historical benchmarks/ files.

2026-12-04: The format-2 analysis command and viewer run on the November converted directory and are covered by committed-fixture tests. The historical Benchmarker converter is blocked: 72 JSONL files contain 2,266 reports with no stored question resolutions. The old reader and scoring modules remain until their historical capability can be replaced. The single full test run had 10,798 passes and three research-provider selection failures; those three pass with optional provider flags explicitly disabled.

2026-12-04: Metaculus fetch completed for all 188 historical questions. Conversion of 72 JSONL files produced zero scored rows: 2,264 missing resolutions and two annulled report occurrences. The requested analysis runs but contains no scores or correlations. Keep legacy tools until historical analysis has a replacement; stage 4 remains open. Converter reports unanchored resolution log scores separately when usable resolutions exist.

2026-12-04: Lead retired historical community-baseline scoring and directed forecast-only conversion. Converted all 72 Benchmarker JSONL files with 2,266 forecast rows and no errors. Largest file: 445 rows, 32 questions, non-null forecast correlations. Removed the superseded legacy analysis and community-scoring modules; run-directory analysis and viewer retain forecast access. Targeted tests, lint, typecheck, and import-linter passed; full suite not rerun per instruction.

2026-12-04 lead review: shared anchored_peer_points between report and analysis; dropped the unanchored-score path; stacking runs in converted Benchmarker files kept as <model>_stacking members; per-member draw counts; ensemble ranking on the shared question set. Acceptance runs read by the lead (November, pooled three directories, largest converted Benchmarker file); numbers in the plan Progress section. Retired as superseded: community-baseline scoring of the 2025 files (Metaculus returns no resolutions for them, the project ranks on resolution spot peer, 635 of 2,266 reports lack the community prediction, all models retired); the legacy mixed correlation that counted a binary question only on exactly equal probabilities.
<!-- SECTION:NOTES:END -->
