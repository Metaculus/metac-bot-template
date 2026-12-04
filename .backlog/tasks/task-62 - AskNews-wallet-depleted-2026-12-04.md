---
id: TASK-62
title: AskNews wallet depleted (2026-12-04)
status: To Do
assignee: []
created_date: '2026-12-04 18:05'
labels: []
dependencies: []
priority: high
ordinal: 78000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
AskNews returned "402001 - Your wallet balance is depleted" on 2026-12-04 (local probe; same client id as the GitHub secret is assumed, unverified). AskNews is the primary first-pass research provider and backs the loop's search_news tool, so live runs lose it until the wallet is recharged. Operator decision: recharge, or drop AskNews from the provider priority and the loop tool list. Related: task-24 (retry on transient errors), task-15.
<!-- SECTION:DESCRIPTION:END -->
