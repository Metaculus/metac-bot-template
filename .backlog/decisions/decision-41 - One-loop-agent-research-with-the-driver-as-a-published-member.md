---
id: decision-41
title: One-loop agent research with the driver as a published member
date: '2026-12-04 09:48'
status: accepted
---
## Context

On 2026-12-03 the operator accepted a single research loop whose driver continues the same conversation to forecast as one of the published members. The new design uses the loop transcript for the other members and removes the ghost-only role. The evidence is the 2026-12-03 agent-forecaster plan, section 2: on the same 85 Fall 2026 FutureEval questions, leaderboard agents beat their same-model single-prompt counterparts for all seven pairs: GPT-6 Astra 19.6 versus -0.9, Opus 5.5 18.7 versus 1.1, Fable 5.1 17.5 versus 2.8, Gemini 4 Argon 16.9 versus -1.3 (about 60 questions), GPT-6.1 Sol 16.0 versus -2.8, Grok 4.7 12.8 versus -8.3, and Gemini 3.8 Flash 12.1 versus -4.1. Each total has a wide interval. On 74 resolved fall questions, the Terra driver's post-research forecast moved toward the outcome 37 times and away 20 times, while its pre-research score matched the published three-model panel (+0.05, interval about +/-6). The loss dossiers found a concrete information-use failure on the Swiss drought question: the driver read the source showing 0 of 38 regions, privately forecast a median of 1.8, and delivered only two table rows while the panel forecast 11 to 13 from a miscounted image. Receipts: `scratch_docs_and_planning/ranks_metac_leaderboard_2026_12_03.txt`, `scratch/residual_2026-12-01/perf_fall-futureeval-2026.json`, `scratch/fall_loss_dossiers_2026-12-03/DIAGNOSIS.md`, and `scratch_docs_and_planning/agent_forecaster_plan_2026-12-03.md`.

## Decision

Accept one loop: Opus 5.5 researches and then continues its own conversation as a published forecaster; Astra and Sol read the research transcript. This supersedes decision-21's rejection of end-to-end agentic research because the leaderboard pairs and our trace evidence are new evidence. It supersedes decision-38's rejection of publishing the driver forecast because the driver is now a frontier model replacing a panel member, not a cheap additional member or a blended ghost.

## Consequences

Commits implementing the design include 7ac807c1 (loop transport and driver prompt), c53b5cad (roster and mean aggregation), 0fb085eb, 91a7a778 and 77400d62 (continuation and transcript), and ed82ce14 (bounded loop fallback and Mantic substitution). The roster or pipeline change opens the `agent-forecaster-2026-12` era at its merge-to-main committer timestamp. Backlog task-17 is overtaken by this decision.
