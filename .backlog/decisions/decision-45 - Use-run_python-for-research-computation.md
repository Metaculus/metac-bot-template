---
id: decision-45
title: Use run_python for research computation
date: '2026-12-04 09:48'
status: accepted
---
## Context

The accepted research loop includes `run_python` so its driver can compute quantities from fetched tables and files, and deliver code, input-file identity and output as citeable evidence. The Swiss drought dossier documents the motivating failure: the loop driver found the official data showing 0 of 38 regions but could not compute and return the supporting table rows. The new tool executes code over research evidence; it is not a probabilistic forecasting tool for base forecasters. Receipts: `scratch/fall_loss_dossiers_2026-12-03/DIAGNOSIS.md` and `scratch_docs_and_planning/agent_forecaster_plan_2026-12-03.md` sections 2, 3 and 5.

## Decision

Accept `run_python` as a research computation tool, superseding decision-30's rejection of probabilistic tooling for base forecasters for this scoped use. It computes evidence-backed counts and other quantities from retrieved data; it does not add a probability elicitation or distribution-construction tool to single-call base forecasters.

## Consequences

The tool's evidence and process constraints are specified in WI-2 of the agent-forecaster plan. The old decision remains as history and is superseded for this use only.
