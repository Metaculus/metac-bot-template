---
id: TASK-54
title: Batch API for backtests and benches where available
status: To Do
assignee: []
created_date: '2026-12-02 23:55'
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
