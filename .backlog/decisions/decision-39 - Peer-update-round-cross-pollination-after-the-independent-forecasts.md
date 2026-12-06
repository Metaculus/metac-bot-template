---
id: decision-39
title: Peer-update round (cross-pollination) after the independent forecasts
date: '2026-12-02 03:35'
status: rejected
---

## Context

Backlog task-45 proposed a short update round: after the independent forecasts, each member sees the other members' answers and revises its own, and the bot publishes the median of the revised forecasts. The cross-pollination bench (`scripts/probes/cross_pollination_bench/`, design `scratch_docs_and_planning/cross_pollination_bench_design_2026-11-25.md`) tested it on 2026-11-26 with three inexpensive models at medium effort (claude-haiku-5.5, deepseek-v4.1-flash-1017, glm-5.3-flash) on 58 resolved Metaculus questions whose research was archived after 2026-09-17: two independent first draws per model, three update variants per draw, 1,392 calls, $5.13 measured. Run directory: `scratch/probes/cross_pollination_bench_20261126T044017Z/` (`scratch` is a symlink into the artifacts repo), report in its `SUMMARY.md`.

## Decision

Do not add a peer-update round. The pre-registered decision rule returned "stop":
- Primary contrast, median under peers' full answers minus median after a plain second look: Student-t model -0.06 peer points per question, 90% interval [-2.46, 2.13], P(gain above 2 points) 0.058, under the 0.10 stop threshold. The normal refit (-0.37) and the Bayesian bootstrap by event (-0.19) agree.
- The peer update did not beat the mechanical blend of each member with its peers' median (Student-t -0.08).
- Showing peers' numbers without their reasoning scored worse than a second look on the mean (normal -3.0, bootstrap -3.9; Student-t +0.2, so a few questions carry it).
- Peers compressed the spread between members (binary mean spread 15.1 to 9.1 points) without improving the median: the members converged rather than corrected.
- Against the first-draw median, both the peer update and the second look score slightly higher in the bootstrap (+2.2 and +2.4) but not in the Student-t model (+0.5 and +0.2), so any gain belongs to a second look, not to peers.

## Consequences

Status `rejected`. Revive only with new evidence that a peer update moves a production-model median toward the outcome more than a second look does, for example a different update design tested on production members against the same second-look control. A second look alone is not worth its extra call at about +0.2 points (Student-t).
