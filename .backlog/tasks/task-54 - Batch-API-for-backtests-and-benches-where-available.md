---
id: TASK-54
title: Batch API for backtests and benches where available
status: Done
assignee: []
created_date: '2026-12-02 23:55'
updated_date: '2026-12-04 05:59'
labels:
  - analysis
  - cost
dependencies: []
priority: medium
ordinal: 54000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Operator direction 2026-12-02: design backtests around OpenRouter's Batch API (/api/v1/batches, about half the sync price, 24h window, no cancellation for Anthropic/DeepSeek/Z.AI) wherever the model has a batch variant. The offline probe benches get a --batch-api mode first (Codex build started 2026-12-02). Open: the production-pipeline backtests (make backtest_with_cache and friends go through forecasting-tools GeneralLlm) would need their own batch path; scope and design not yet agreed.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-03: first live batch runs (Haiku smoke, Sonnet replication) found and fixed four problems: OpenRouter answers 404 for a batch for a few seconds after accepting it (lookups now retry 404s and network errors, f49fcf5d); on the shared key batch usage.cost is 0 with is_byok and the charge in cost_details.upstream_inference_cost (BYOK rule now applied, effc3090); a failed first call for a model outside the update rounds was frozen on resume (58398ec9); run.json metadata saved before batch support lacked batch_api (10d1c4ee). Anthropic batches of 20-80 requests finished in 4-8 minutes. Batch prices plus automatic Anthropic prompt caching cost about 64% of the batch-price estimate for Sonnet. The cap counts all spend already in a run directory, so --max-spend-usd must be the prior spend plus the new budget.

2026-12-03: subsumed by task-56 (unify the backtest stacks). Batch support belongs in the shared call layer that every backtest uses, not in scripts/probes/bench_common only.

2026-12-03: closed as subsumed by task-56. Batch support now lives in the shared call layer every backtest uses: make backtest ARGS="run ... --batch-api" (metaculus_bot/backtest/batch_call.py), including the production experiment on the roster. The budget is per invocation, so --budget-usd is the new spend only, not prior spend plus new spend.
<!-- SECTION:NOTES:END -->
