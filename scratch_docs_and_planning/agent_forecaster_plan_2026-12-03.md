# Agentic research and forecasting: one Opus loop, three forecasts (plan, 2026-12-03)

Status: design agreed with the operator in conversation on 2026-12-03; revised the same day after two adversarial reviews (section 14); not yet built. This file is the
plan a fresh agent executes and audits against. Line numbers and function names were read on
2026-12-03 at branch `prompt-cleanup-ablations-bench`; re-read each before editing, because the
backtest unification (backlog task-56) is moving code in the same tree.

## Status 2026-12-04 (read this first)

Built and committed on branch prompt-cleanup-ablations-bench (commits 7ac807c1 through the latest; `git log --oneline eed07985..HEAD`). Every work item WI-1 to WI-10 is implemented; the build ledger with every ruling is .superpowers/sdd/agent_forecaster_plan_2026-12-03/progress.md. Full suite green (10,783 passed), make lint, typecheck, lint-imports and deps clean. Not pushed.

Verified live: a Haiku 5.5 smoke on the committed loop and continuation (thinking replayed every turn; every step after the first, including a 12-parallel-call step and the continuation, read the whole previous prompt from cache). Not yet verified live on Opus.

Remaining, tracked in Backlog.md: task-60 (pre-merge: one Opus loop-only probe, an operator-dispatched Actions smoke, push and CI, the era label at merge), task-61 (post-merge checks), task-62 (AskNews wallet depleted; the bot runs without it until recharged), task-63 (model-ability fit review, separate work). Decisions 41 to 45 record the design. Deviations from this plan: the probabilistic tooling was kept because live code still calls it; Astra was not probed separately (operator: the Actions smoke covers it).

## 0. Start here (for the agent executing this plan)

- Read in this order: this file; `AGENTS.md` (`CLAUDE.md` links to it), especially the cost gate, since
  nothing here authorises a paid call; `docs/agentic_gap_fill.md`; then the code each work item names.
- Section 3 is settled with the operator. Section 14 lists what two reviewers found in the first draft
  and how each was handled; do not reintroduce a rejected item.
- The operator's stance on roster changes: change when there is a solid reason; the measurement cost is
  one consideration, not a veto. Performance comes first.
- State of the tree on 2026-12-03: branch `prompt-cleanup-ablations-bench`; another session is finishing
  the backtest unification (backlog task-56) there; an agent is building a model-ability (IRT) analysis
  and owns `metaculus_bot/performance_analysis/model_ability*.py`, `tests/test_model_ability.py` and
  `notebooks/`. Touch none of those; commit your own files by explicit path; check `git status` and
  which agents are live before starting.
- Paid probes (section 9) are the operator's to approve one at a time: give the exact command and the
  expected cost, then stop. The cost figures in section 8 are simulations until the probes run.
- Evidence behind the design, if a judgement call needs it:
  `scratch/fall_loss_dossiers_2026-12-03/DIAGNOSIS.md`,
  `scratch_docs_and_planning/ranks_metac_leaderboard_2026_12_03.txt`,
  `scratch/aggregation_replay_2026-12-03/report.md`.

## 1. What changes, in one paragraph

Today a cheap model (`gpt-6.1-terra`, low effort) runs the agentic research loop ("gap-fill v2"), hands a
citation-only findings section to three or four frontier models, and each of those makes one tool-less
call; the bot publishes their median (binary, multiple choice) or the mean of their CDFs (numeric,
discrete, date). After this change, Claude Opus 5.5 at medium effort runs the research loop with up to 50
tool calls including Python execution, and then forecasts by continuing its own conversation, so the model
that read the sources is one of the forecasters. GPT-6.2 Astra (high effort) and GPT-6.1 Sol (high effort)
each make one call that reads the first-pass bundle plus the Opus loop's transcript. The bot publishes the
mean of the three for every question type. Gap-fill v1, the Gemini forecaster slot and the Fable
forecaster slot are removed. On Mantic the roster is the Opus agent alone.

## 2. Why (evidence, with receipts)

- **Same model, agent harness against single prompt, on the same 85 fall questions.** Metaculus's own
  reference bots on the Fall 2026 FutureEval leaderboard
  (`scratch_docs_and_planning/ranks_metac_leaderboard_2026_12_03.txt`, parsed 2026-12-03, points per
  question): GPT-6 Astra 19.6 as an agent against -0.9 with a single prompt plus AskNews; Opus 5.5 18.7
  against 1.1; Fable 5.1 17.5 against 2.8; Gemini 4 Argon 16.9 against -1.3 (about 60 questions); GPT-6.1
  Sol 16.0 against -2.8; Grok 4.7 12.8 against -8.3; Gemini 3.8 Flash 12.1 against -4.1. Each total has a
  wide interval, but seven pairs agree in sign and size. nostreambot scores 11.6; the top-20 line is 19.4.
  Metaculus's agent harness is not public.
- **Our own telemetry.** On 74 resolved fall questions the terra driver's private forecast moved toward
  the outcome 37 times and away 20 times after its own research (`make score_ghosts` against
  `scratch/residual_2026-12-01/perf_fall-futureeval-2026.json`), and before research it scored the same as
  the published three-model panel (+0.05, interval about plus or minus 6).
- **Trace review of the 12 worst fall questions**
  (`scratch/fall_loss_dossiers_2026-12-03/DIAGNOSIS.md`): on the Swiss drought question (-91) the driver
  downloaded the official file showing 0 of 38 regions, forecast a median of 1.8 privately, and delivered
  two table rows; the panel forecast 11 to 13 from a miscounted image. The loop stopped after 64 to 179
  seconds of 540 in all 16 runs read, at its 30-call cap, with no way to compute on a fetched table.
- **Gap-fill v1.** Adding its section to the driver's forecast moved it toward the outcome 30 times and
  away 30 times this fall (same `score_ghosts` run); two of the 12 worst losses anchored on small
  reference classes it produced; it costs about $0.18 a question; the fall preregistration already lists
  "gap-fill v1 off" as a candidate. Caveat: the 30/30 measures the driver, not the panel.
- **Members this fall** (trace index, own score minus published, same questions): GPT-6.1 Sol +3.9 over 80
  questions, Opus 5.5 +1.3 over 81, Gemini 4 Argon -0.6 over 60, Gemini 3.1 Pro -4.7 over 21. Google's
  pricing page says Argon requests reroute to Gemini 4 Carbon on 2026-12-15 (not confirmed for
  OpenRouter); Carbon hit the forecaster deadline on 3 of 3 questions in November at high effort.
- **Mean for binary and multiple choice.** The 2026-12-03 aggregation replay
  (`scratch/aggregation_replay_2026-12-03/report.md`) puts mean against median within noise on today's
  exchangeable panel (binary triple era +0.57 [-2.40, +3.85]; multiple choice -0.32 [-3.92, +3.28]). The
  case for the mean is structural, not a measured gain: with one member holding more information, a
  median of three can give that member no weight.

## 3. Decisions settled with the operator (do not reopen while building)

| Topic | Decision |
|---|---|
| Loop topology | One loop. Opus 5.5 is the research driver and its forecast is the Opus member. |
| Loop settings | Medium effort, 50 tool calls, parallel tool calls kept. Wall deadline set from the timing probe (section 8). |
| Loop fallback | If the Opus loop cannot run, the same loop runs on the current terra-low configuration when the time budget allows. |
| Other members | `gpt-6.2-astra` at high effort (new) and `gpt-6.1-sol` at high effort (unchanged; the operator is not moving Sol to 6.2). Single calls. |
| What Astra and Sol read | The first-pass bundle plus the whole Opus transcript: its notes, every tool call and every tool result (computed results included), and the findings. Only two things are left out: thinking blocks (they cannot be passed) and Opus's own forecast (WI-6). No trimming or rewriting; the per-result character cap is the size guard. |
| Aggregation | Mean for every question type. |
| Removed | Gap-fill v1; the Gemini forecaster slot; the Fable 5.2 single-call slot. First-pass providers stay: AskNews, OpenAI native search, Gemini grounded search, markets, resolution source, financial and time-series data. |
| Mantic | The Opus agent alone in normal operation, same loop settings, on the personal Anthropic key with personal OpenRouter fallback. A Sol single call runs only when the Opus member fails, so a question is never skipped (operator agreed 2026-12-03). |
| Timing of the change | Ships when ready, mid-season, as a labelled era boundary. The operator's ruling (2026-12-03): performance comes first and measurability is a means to it; there is no rule that roster changes wait for a season start. |
| Python | The loop gets a Python execution tool in a rich scientific environment. Isolation is proportionate: do not over-engineer it. |
| Dependencies | New runtime dependencies are approved (list in work item 4). |
| Budget | About $3 a question all in is the ceiling for now. |
| Prompt simplification | Not part of this change (backlog task-52 stays separate). |

## 4. Non-goals

- No second agent yet. Astra becomes an agent in a later change if this one works.
- No debate, critic or peer-update round (backlog decision-39 stands).
- No calibration layer or width adjustment (decision-1, decision-13 stand; corrected fall coverage shows
  no collapse: members cover 77 to 90% at a nominal 90%, published in-range 19 of 23).
- No open-ended CLI harness (Codex CLI, Claude Code) in the workflow.
- No change to first-pass providers, the fetch transports, the publish gate, or the numeric CDF pipeline.

## 5. Target flow per question

1. Time budget granted at intake, as today (`forecaster.py` `_research_and_make_predictions`).
2. First-pass research builds the bundle, as today (`research/orchestrator.py`).
3. **Research loop** (`research/agentic/`, entered through `research/agentic_gap_fill.py` and
   `research/gap_fill_stages.py`): Opus reads the bundle and the question, logs a private forecast before
   any tool call (the existing `GHOST_PRE` / `GHOST_PRE_JSON` markers from `set_research_plan`), then
   researches with `search_news`, `search_web`, `fetch`, `read_document`, `view_image` and the new
   `run_python`. It ends when it concludes, reaches 50 calls, or reaches its deadline. It still writes the
   findings section (comment and archive need it). The loop returns a **research result object** for the
   question: the driver model that actually ran, the exit cause, the findings, the rendered peer
   transcript, and a continuation context holding the message history up to the last complete exchange.
4. **Fan-out**, three coroutines in parallel, each under `FORECASTER_SOFT_DEADLINE`:
   - Opus: the production forecaster prompt for the question type (chosen by the existing runner, so an
     eligible Mantic grid gets the per-bin prompt) is sent as the next user turn of the loop's own
     conversation, preceded by one sentence that the research phase is over and the task is now to
     forecast. The reply goes through the existing generate-and-parse path in `forecaster_runners.py`
     and `_make_prediction` (which stamps the `Model:` attribution), so no new parser exists.
   - Astra and Sol: the existing single call, with research text = bundle + peer transcript.
5. Aggregation: mean. Publish behind the close gate, as today.

The comment's research section carries the bundle and the findings section, not the peer transcript.

## 6. Failure and timing behaviour (the part that must not lose questions)

Rule: every failure degrades to a simpler forecast, never to no forecast. `MIN_FORECASTERS_TO_PUBLISH`
stays 1. Two facts about today's code shape this table: `run_agentic_loop` never raises (it records
`telemetry.error` and returns), and a cut by the outer research-phase timeout cancels the loop and
discards its result.

| Situation | Behaviour | Marker or counter |
|---|---|---|
| Fast path (budget under `TIME_BUDGET_FAST_PATH_THRESHOLD`) | Loop skipped, as gap-fill is today. Opus forecasts as an ordinary single call on the bundle. | existing `TIME_BUDGET_FAST_PATH`, `GAP_FILL_SKIPPED_FOR_BUDGET` |
| Opus loop returns with `telemetry.error` set, with zero tool calls, or after a refusal stop reason | Run the loop once on the terra-low configuration if the remaining research-phase budget covers that configuration's deadline; its tool results feed all members; Opus forecasts as a single call (a terra conversation is never continued by Opus, see WI-5). If the budget does not cover it, no loop. | new `RESEARCH_LOOP_FALLBACK` marker with reason; alertable |
| Opus loop reaches its own deadline or call cap | The loop ends itself (its deadline is always inside the research-phase budget, WI-8), returns what it gathered, and the continuation context ends at the last complete exchange: an assistant turn whose tool calls have no results gets placeholder results saying the call was cancelled, as `dispatch.py` already writes for rejected calls. Opus continues into its forecast. | existing `GAP_FILL_V2` fields `deadline_hit`, `tool_calls` |
| Opus continuation stalls, errors, returns tool calls instead of an answer, or its reply exhausts the extraction ladder | The fallback wraps the whole generate-and-parse attempt in `forecaster.py`, not the LLM wrapper. The continuation gets half of the soft deadline (bounded by the question's remaining time); on any failure the member is rebuilt as an ordinary Opus single call with bundle + peer transcript as research and runs in the time that remains. If that also fails, the member drops through the existing path. | existing forecaster-drop telemetry plus a new drop cause `continuation_fallback` |
| Astra unavailable on the donated key | Existing donated-to-personal fallback (`fallback_openrouter.py`); if unavailable on both, the member drops and the mean of the survivors publishes. | existing |
| Mantic: the Opus member fails after its fallback | A Sol single call on bundle + peer transcript forecasts in its place. It runs only in this case. | new `MANTIC_SOLO_FALLBACK` marker; alertable |
| Benchmarking (`is_benchmarking`) | Loop returns "" as today (live search would leak). Opus forecasts as a single call. See section 10. | existing |

Timing. The phases run in sequence: first pass, loop, fan-out. `PER_QUESTION_WALL_CLOCK_DEADLINE` is
3,510 s, `RESEARCH_PHASE_BUDGET_SHARE` 0.5, `FORECASTER_SOFT_DEADLINE` 600 s.
- The loop's deadline becomes the smaller of its constant and the remaining research-phase time minus a
  margin, passed into `LoopConfig` per question. Today the constant alone is used
  (`agentic_gap_fill.py`), so the outer cut can fire first and discard a paid loop. This part is strictly
  safer than today.
- `run_research` holds the research concurrency limiter (6) for the whole loop. That cannot bind today:
  of 432 runs since 2026-09-09 none held more than 5 questions and tournament runs are almost always one
  (`credit_run_summary`). No change; revisit only if batch sizes grow.
- A slower model with a higher call cap is not a strictly-safer change. The plan therefore requires: the
  timing probe before merge; a controlled-clock test of a close-limited question for every row above;
  `make close_margin_watch` and the `publish_skipped_closed` counter read after the first live batch;
  and a revert that is honest about what it restores: one named configuration switch back to terra at
  low effort and 30 calls (not the model constant alone), with which the Opus member forecasts as a
  single call.

Model retirement at season scale is not detected by any test (`tests/test_model_name_locations.py` only
pins which files hold model ids). The fallback rows above are what keep the bot publishing; the
`RESEARCH_LOOP_FALLBACK` and drop markers are what surface it.

## 7. Work items

Each item is built test-first, with unit tests beside the end-to-end tests (the suite's `e2e` tests run
the full pipeline with mocked LLMs). Items 1 to 4 are independent; 5 depends on 1 and 2; 6 on 5; 7 to 10
can follow in any order. File overlap with task-56 is named where it exists.

**WI-1. Loop transport: Anthropic caching, thinking replay, role, direct route.**
`research/agentic/llm.py` `build_default_llm_call`, `research/agentic/loop_state.py`,
`research/agentic/tool_schemas.py`.
- Store the provider's assistant message unchanged. Today `_parse_response_message`
  (`loop_state.py`) rebuilds each assistant turn from `content` and `tool_calls` only, and
  `_normalize_tool_call` rewrites ids and arguments; both discard thinking or `reasoning_details` blocks,
  which Opus 5.5 requires back unchanged and which the cache depends on. Keep the parsed view for the
  loop's own logic, and replay the original.
- Cache breakpoints for Anthropic models: one on the system prompt, one on the last content block of the
  newest message, advanced each step (example: `CACHE_BREAKPOINT` in
  `metaculus_bot/backtest/model_call.py`). OpenAI models keep automatic caching and get none.
- Offer the same tool list on every turn. Today `_tool_schemas` drops the external tools once the loop
  must conclude, which changes the cached prefix (tools render first) and rewrites the whole transcript
  into the cache on the concluding turn; most runs end at the cap. Admission already rejects calls over
  the cap and the budget line already tells the model to conclude.
- The continuation call keeps the same tool list and the same `tool_choice` as the research turns
  (changing `tool_choice` invalidates the message cache on Anthropic); the prompt says to answer now, and
  a reply that contains tool calls counts as a continuation failure (section 6).
- Route: OpenRouter donated-first as today on Metaculus, pinned to one upstream provider for the whole
  loop (thinking blocks and caches are per provider); on Mantic the direct Anthropic key
  (`PERSONAL_ANTHROPIC_KEY_ENV`, as `mantic_forecasters()` does) with personal OpenRouter fallback. A
  route change mid-conversation cannot replay signed thinking, so it restarts as a fresh call. Effort is
  passed in the form each provider expects.
- Ledger: `gap_fill_v2_driver` stays the role for loop calls (a data contract; the model field
  distinguishes eras). The continuation forecast books under `forecaster:anthropic`.
- Tests: a captured provider response with a thinking block, passed through the loop, appears
  byte-identical in the next serialized request, on both routes; breakpoints present and advancing for an
  Anthropic model and absent for an OpenAI model; the tool list is identical on a research turn, the
  concluding turn and the continuation; route selection per platform.

**WI-2. `run_python` tool.** New module under `research/agentic/`, registered in
`build_gap_fill_tools` (`tools.py`), schema in `tool_schemas.py`, description in
`tool_descriptions.py`.
- Runs model-written code in a subprocess (`python -I`) with a per-question working directory, a wall
  timeout (120 s), an output cap, and an environment reduced to what Python needs (no API keys). Where the
  runner allows it, start it in new user, PID and network namespaces (`unshare`), which also hides the
  parent's `/proc` environment; where it does not, run without and log which mode is active once per run.
  That is the whole isolation design. No container images, no seccomp profiles.
- Whole files for the code to open. Specify, from the existing fetch path, where source bytes are
  retained: the fetch ladder's run cache holds parsed sections or a PDF reference for some sources
  (`research/fetch_ladder/run_cache.py`), and a paid remote document read can succeed without the bot
  ever holding the bytes. Each fetch result states whether a local file is available and its name; a
  remote-only read says it is not.
- Computed results must be deliverable. The findings gate accepts a finding only with delivered evidence
  behind it (`loop.py` `_materialize_text_proposal`, the provenance checks). Add a `run_python` output as
  a citeable evidence kind that records the code, the input file and the output, so "0 of 38 regions,
  computed from <file>" passes the gate with the supporting rows attached.
- Counts as one tool call against the cap.
- Tests: a child process cannot read a sentinel secret from its environment; a timeout kills a sleep; the
  output cap applies; and one end-to-end test of the motivating case: a cached workbook or archived CSV is
  fetched, code counts rows, and the count and its rows reach the rendered findings.

**WI-3. Runtime dependencies.** `uv add`: numpy (explicit), statsmodels (move from dev), scikit-learn,
pdfplumber, beautifulsoup4, html5lib, pyarrow, polars, matplotlib (move from dev), tabulate, duckdb.
Commit `pyproject.toml` and `uv.lock`; run `make deps` and `make audit`. The driver prompt lists what is
importable.

**WI-4. Driver prompt for Opus.** `research/agentic/driver_prompt.py`.
- Rewrite the role. Today the system prompt says the driver's job is not to forecast and that findings go
  to a panel. New role: research first; then forecast as one of three members; two other forecasters will
  read the tool calls, tool results and findings. Keep the dry-run-then-research structure and the
  findings gates.
- Add: batch independent tool calls in one step; when a question turns on a count, a level or a rate,
  fetch the primary data and compute it with `run_python`, including how much the same-length window has
  varied historically; when a table or file from the resolution source is fetched, deliver the computed
  answer and the rows behind it verbatim; do not state or compute the forecast itself in tool calls or
  code during research (the forecast belongs to the final turn).
- Prompt tests check the formatter and parser contract, never wording; each new rule is stated once as a named constant
  (`docs/prompts.md`).

**WI-5. Opus forecasts by continuing the loop conversation.**
- The loop returns a continuation context whenever it took at least one step: messages up to the last
  complete exchange, the tool list, the transport, and the driver model. (Today `GhostContext` exists
  only when a ghost prompt was given, the loop concluded explicitly and the ghost ran; the deadline and
  crash exits return none.) Remove the ghost phase and the v1 ghost; keep `GHOST_PRE`.
- `run_research` returns the research result object of section 5 instead of a string (or the object is
  carried beside the string through `gap_fill_stages.py` and `orchestrator.py`); it must not travel only
  through the archive sink.
- The Opus member is built per question in `_research_and_make_predictions`: `FORECASTER_LLMS` is shared
  across concurrently running questions and `invoke(prompt)` carries no question id, so a shared wrapper
  cannot know which conversation to continue.
- Continue only when the context's driver model equals the member's model. After a terra fallback or the
  revert switch, the Opus member is a plain single call, so a terra-written forecast is never labelled
  `claude-opus-5.5`.
- For the continuation the forecaster prompt is rendered with a short pointer in the research slot (the
  bundle and tool results are already in the conversation). The fallback single call is rebuilt with the
  real research text, never with the pointer.
- The deadline split and the fallback live in `forecaster.py` around the whole generate-and-parse attempt
  (section 6). The runners already retry generation and parse after `invoke` returns, so a wrapper-level
  retry would retry the broken continuation and could not see a parse failure.
- Task-56.3 ("share one reply-to-prediction function") touches `forecaster_runners.py`: coordinate, do
  not fork the reply functions.
- Tests: e2e with mocked LLMs for binary, multiple choice, numeric, date, a Mantic numeric grid and a
  coarse Mantic date grid, through extraction, comment rendering and attribution; every row of section 6
  as its own test, the stalled-continuation and unparseable-reply cases with a controlled clock.

**WI-6. Peer transcript for Astra and Sol.**
- Pass the transcript along as it is: Opus's visible notes, every tool call with its arguments, every tool
  result verbatim (`run_python` code and output included), and the findings. No summarising, trimming or
  number scrubbing.
- Two exclusions only. Thinking blocks, which cannot be passed. And Opus's own forecast: the
  `set_research_plan` call's dry-run forecast fields (its arguments carry the dry-run percentile vector
  with no marker, as the Swiss dossier shows) and any structured forecast block. The rest of the plan
  call (the gaps it intends to research) stays. WI-4 tells Opus not to state or compute its forecast
  during research, so notes and code stay clean; check that on the probe transcripts.
- Size guard, robust for every tool: the existing per-result cap (`LoopConfig.max_result_chars`, 8,000
  characters, inside the operator's 5,000 to 10,000 range) is enforced at one point, where a tool result
  becomes a message (`dispatch.py` `_format_tool_content` and the budget-line wrapper), never inside
  individual tools. Verify that no path appends a tool message without going through it (error results,
  duplicate-call warnings, rejected calls, pagination tails, image results, the new `run_python`). A
  registry-wide test feeds every tool registered by `build_gap_fill_tools`, plus the internal tools, an
  oversized result and an oversized error and asserts the stored message is within the cap; a new tool
  that bypasses the cap fails that test. Fifty capped
  results are at most about 100k tokens, far inside every member's context. The cost table assumes about
  56k; the probe reports the real figure.
- Append under its own header after the bundle.
- Tests: the actual Astra and Sol request, built from a transcript with a distinctive dry-run forecast in
  the plan call, contains no trace of it, while Opus's notes, a source statistic in a tool result and a
  computed result all survive verbatim; a `run_python` output over the cap is cut at the cap.

**WI-7. Remove gap-fill v1.** The v1 pass in `research/gap_fill_stages.py`, the v1-only parts of
`research/targeted.py`, `GAP_FILL_ENABLED` handling, the analyzer and resolver model configs, the v1
ghost (`run_gap_fill_v2_ghost_v1`, `build_ghost_v1_prompt`), `GAP_FILL_V1_SECTION_HEADER` uses, counters,
workflow env lines, the resolver probe (`scripts/probes/gap_fill_resolver_probe.py`, `make
probe_resolver`) and their tests.
- Do NOT delete `research/targeted.py` wholesale: `stacking_route.py` imports
  `extract_disagreement_crux` and `run_targeted_search` from it at import time, so every bot mode would
  fail to start. Keep those two functions and what they need. Add a CLI import check to the tests.
- Marker specs in `scripts/telemetry/markers.py` stay (the archive holds their history); they stop being
  emitted.
- Also delete the prod-disabled probabilistic tooling (`run_tools_for_forecaster`,
  `PROBABILISTIC_TOOLS_ENABLED`; decision-30 calls it a settled dead path and `run_python` covers its
  purpose) if the deletion is clean; otherwise leave it and say so.

**WI-8. Roster, aggregation and loop configuration.** `llm_configs.py`, `constants.py`,
`aggregation_pipeline.py`, `stacking_route.py`.
- `FORECASTER_LLMS`: `gpt-6.1-sol` high, `claude-opus-5.5` (effort medium, matching the loop, since the
  forecast continues the loop conversation), `gpt-6.2-astra` high. Remove Fable and Argon.
  `mantic_forecasters()` returns the Opus entry, with Sol as the failure-only substitute of section 6.
- Loop configuration: Opus 5.5, medium, 50 tool calls, `max_steps` reviewed against 50 calls (20 today),
  deadline from the probe and bounded per question as in section 6. One named fallback configuration
  holds today's terra-low values (model, effort, 30 calls, 540 s) and is what both the failure row and the
  revert switch use.
- `_conditional_stacking_base_strategy` returns MEAN for binary and multiple choice. The multiple-choice
  mean already aligns options by name, clamps and renormalises once (`aggregation_strategies.py`
  `_aggregate_mc_options`), so only the strategy choice changes. Add, do not rename, the telemetry value
  that records the rule.
- Single-member clamp. Today any single surviving binary forecast is floored to [0.05, 0.95]
  (`_floor_single_survivor_binary`, reached through `stacking_route.py`). That floor is for a degraded
  run. Apply it when fewer members survived than the roster holds, so Mantic's one-of-one forecast keeps
  the ordinary [0.02, 0.98] clip and a Metaculus one-of-three still gets the floor.
- `DONATED_KEY_BLOCKED_GOOGLE_MODELS` stays as is.
- Tests: `tests/test_model_name_locations.py` and roster tests updated; the binary mean (rounded) and the
  multiple-choice mean with two and three survivors; one-of-one against one-of-three through the
  production router.

**WI-9. Telemetry, cost and analysis.**
- Loop completion marker (`GAP_FILL_V2`): add fields for python calls, cache reads and cache writes
  (separately for research steps, the concluding turn and the forecast), and whether the run was the
  fallback configuration (additive; register in `scripts/telemetry/markers.py` and
  `docs/telemetry_markers.md`).
- New era label at the merge-to-main committer timestamp in `performance_analysis/eras.py`.
- `scripts/score_ghosts.py`: the pre/post read pairs `GHOST_PRE_JSON` with the Opus member's forecast
  from `member_forecast` (the ghost marker is gone). `GHOST_PRE_JSON` identifies the POST through its
  URL and `member_forecast` identifies the QUESTION, so map post to question explicitly
  (`performance_analysis/id_mapping.py`), require the same run, and require a genuine Opus continuation:
  add a field on the member record saying whether the forecast was a continuation, a fresh single call
  or a fallback, and count unmatched, fallback and fresh-call cases separately. Compare the raw
  (pre-clamp) values on both sides so a publish clamp cannot register as a research gain. Tests with
  differing post and question ids and with a terra fallback. This is the success instrument
  (section 11).
- `performance_analysis/width_monitor.py`: add a per-member interval-coverage table by era (member 5th to
  95th percentile against the resolution, using the module's existing out-of-range convention). Add it to
  the residual playbook's standard dimensions.
- `make cost_report` unchanged in form; confirm the Mantic direct-Anthropic rows carry dollars (today
  they are booked with no charge, which understates Mantic; fix by pricing them from token counts).

**WI-10. Docs, workflows and backlog.**
- `docs/architecture.md`, `docs/agentic_gap_fill.md`, `docs/operations.md` (cost-gate table, workflow
  env), `docs/roster_history.md`, `docs/constants.md`, `docs/prompts.md`, `CLAUDE.md` pipeline outline and
  cost table. Workflow YAMLs: remove `GAP_FILL_ENABLED` and Gemini-forecaster-only settings; any change
  that raises per-run cost is called out in the PR for the operator.
- Backlog: new decisions recording (a) one-loop agent design accepted, superseding decision-21 with the
  leaderboard pairs as the new evidence, and superseding decision-38 (the driver's forecast is now a
  published member, as a frontier model replacing a member rather than a cheap model added to one);
  (b) mean for binary and multiple choice accepted on structural grounds, superseding decision-9 and
  decision-11 and the sentence in decision-40 that these types "return only with a replay that shows a
  gain" (the replay is neutral; the panel is no longer exchangeable); (c) gap-fill v1 removed;
  (d) Google forecaster slot retired (closes task-9); (e) decision-30 superseded by `run_python`.
  Tasks: Astra as a second agent; the registered small-reference-class hypothesis (when the bundle states
  a k-of-n reference class with n under about 15, member forecasts sit closer to k/n than their stated
  reasoning implies and score worse; testable on the archive); task-17 and task-10 closed as overtaken.
- The fall preregistration says the roster stays fixed and already records four mid-season changes; add
  this one to that record with its era label.

## 8. Cost

Simulated on the terra driver's 166 single-question runs from the last 30 days, repriced at Opus 5.5 list
($4 input, $20 output, $5 cache write, $0.20 cache read per million tokens), with Claude token counts
inflated by 1.2. Astra 6.2 is $8 input, $40 output on OpenRouter's list.

| Line | Per question | Basis |
|---|---|---|
| First-pass research (OpenRouter roles, Gemini first-party, search fees) | about $0.31 | measured, last 30 days |
| Opus loop, medium, 50 calls, including its forecast | about $1.15 | simulated; assumes 900 output tokens per step and a 7,500-token forecast |
| Astra 6.2 high, single call | about $0.58 | assumed: Sol's measured token counts at Astra's price |
| Astra reading the transcript (about 56k tokens) | about $0.45 | assumed transcript size |
| Sol 6.1 high, single call plus transcript | about $0.26 | measured call, assumed transcript |
| **Metaculus total** | **about $2.75** | |
| **Mantic total (Opus alone)** | **about $1.46** | |

Today's all-in figure is about $1.40 on Metaculus. Roughly $2.50 of the new total lands on the donated
OpenRouter key if it serves Astra. The margin under $3 is thin: 31,000 more transcript tokens cost $0.25
on Astra alone, and the transcript is passed whole (WI-6), so its real size decides whether the total holds. `make cost_report` cannot verify an
all-in ceiling by itself, because it reads OpenRouter ledger rows and omits Gemini first-party calls, the
remote document reader, AskNews and Exa. The probe therefore prices the actual rendered prompts, loop
tools, cache writes and reads, parser calls and fallbacks, states the estimate used for each off-ledger
line, reports Mantic separately, and the operator sees the measured total before activation if it
exceeds $3.

## 9. Paid probes before merge (each needs the operator's approval at the time)

The live CLI hard-codes `publish_reports_to_metaculus=True` (`cli.py`), so no existing command runs the
pipeline without publishing. Add one spend-gated probe script beside
`scripts/probes/forecaster_timing_probe.py` that builds `TemplateForecaster` with publishing off and
benchmarking off, behind `--i-accept-spend`. With publishing off the time budget is the static one, not
close-derived, so close-limited behaviour is covered by the controlled-clock tests, not by the probe.

1. **Astra on the donated key, and its cost and time at high effort**: one production-prompt call on
   archived research through `make probe_forecaster_timing ARGS="--qid <id> --model gpt-6.2-astra
   --i-accept-spend"` after the roster edit exists locally (the probe takes roster names). About $0.60.
2. **Opus loop and continuation, live, no publish**: three open questions (binary, numeric, multiple
   choice) through the new probe script, loop and continuation only. Record wall time, steps, tool
   calls, cache reads and writes per phase, output tokens per step, gate rejections, and dollars. About
   $1.20 each.
3. **One full question end to end without publishing**, through the same script: three members, the
   mean, the comment, the rendered peer transcript and its token count, and the all-in cost of section 8.
   About $2.75.

Stop conditions: no cache reads from step two, or a full rewrite on the concluding turn or the forecast
(fix WI-1 first); loop wall time whose 90th percentile does not fit the research-phase budget (lower the
call cap and re-probe; effort stays medium unless the operator changes it); Astra not served on either
key (the operator chooses a substitute); a forecast visible in the peer transcript (fix WI-6).

## 10. Backtests

Under `is_benchmarking` the loop does not run, so a backtest of the production configuration measures
three single calls on archived research with the mean, not the agent. Say this in
`docs/operations.md` and in the unified backtest's production-arm description (task-56.12). Tool-using
members cannot be replayed on resolved questions without leakage; evaluation of the agent is live only.

## 11. How we will know it worked

- **Primary**: the Opus member's forecast against its own pre-research forecast on resolved questions
  (`score_ghosts` pre/post read): share moved toward the outcome and mean score change, by type. Read
  it knowing that the pre-research forecast sits in the conversation and anchors the final one (terra's
  ghost equalled its dry run on 30 of 60 summer binaries, decision-38), so "unchanged" is partly
  anchoring.
- **Members**: own score minus published per member, and the replayed median against the published mean
  (`make aggregation_replay`), era-bucketed.
- **Outcome**: spot peer per question on the tournament against the 11.6 of the pre-change fall season,
  read with its interval; the leaderboard's Opus agent (18.7) is the reference level.
- **Mantic**: the Opus agent alone gives a solo-agent score.
- **Guards**: `make cost_report` at or under about $3; no rise in `publish_skipped_closed`,
  `WALLCLOCK_ABORT` or forecaster drops; `make close_margin_watch` stays clear of its red line.
Thirty resolved questions is the first point at which any of these is worth reading.

## 12. Assumptions not yet verified

- OpenRouter passes Anthropic cache breakpoints and returns thinking blocks that can be replayed, and can
  be pinned to one upstream provider for a whole loop.
- How an Opus 5.5 refusal (its classifiers cover bio and cyber, which touches pandemic questions) appears
  through OpenRouter and litellm: a stop reason, or empty content. The fallback trigger in section 6 needs
  whichever it is.
- The donated key serves `gpt-6.2-astra`.
- The GitHub-hosted runner permits unprivileged user namespaces for `unshare`.
- The loop's `max_steps` (20) and per-result cap (8,000 characters) suit 50 calls on Opus.
- Opus at medium effort plans and batches tool calls as well as terra does under the same gates
  (lint, provenance, conclude gate); if the gates reject Opus's findings at a higher rate, that shows in
  the probe's marker fields.
- OpenRouter will follow Google's Argon-to-Carbon reroute on 2026-12-15 (moot once the slot is removed).

## 13. Execution notes

- Branch: the current branch carries the backtest unification in flight with another session; start this
  work on a new branch once that merges, or sequence WI-1 to WI-4 (which do not touch task-56 files)
  first. One merge for the whole change, because roster and pipeline changes are one era boundary.
- Delegation: WI-1, WI-2, WI-3, WI-7, WI-9 are well-specified and testable (codex, Terra at medium or
  Luna at xhigh); WI-4 is prompt wording (Opus); WI-5, WI-6, WI-8 are specified here and testable
  (Terra). One writer per file; `research/agentic/tools.py` is touched by WI-2 only.
- Gates before done: `make test`, `make lint`, `make typecheck`, `make lint_imports`, `make deps`,
  `make audit`; then the probes in section 9; then CI green on the branch.
- Before declaring done, check every work item and every row of section 6 against the diff.

## 14. Review record (2026-12-03, one pass)

Two read-only adversarial reviews of the first draft completed: Claude Opus 5.5 and Codex on
gpt-6.2-astra. A third, Antigravity on Gemini 4 Carbon, ran for 18 minutes and ended on an account usage
quota with no output, so no Gemini review is reflected here. If it is retried, use Gemini 4 Neon and have
it write findings to a file as it goes, because the quota is small. Findings were re-derived against the code
before being applied.

| Finding | Source | Disposition |
|---|---|---|
| The continuation context usually does not exist (ghost-only, explicit conclude only; none on deadline or crash), is not passed to the forecaster, and a deadline can leave tool calls without results | Opus, Codex | Fixed: sections 5 and 6, WI-5 |
| The terra fallback could never fire because the loop never raises | Opus, Codex | Fixed: section 6 trigger on `telemetry.error`, zero tool calls, refusal |
| Mantic's single member can drop and publish nothing | Opus, Codex | Fixed: failure-only Sol substitute (operator agreed) |
| Continuation timeout leaves no time for its retry; a wrapper cannot see a parse failure | Opus, Codex | Fixed: fallback in `forecaster.py` around generate-and-parse with a split deadline |
| Deleting `research/targeted.py` breaks the import in `stacking_route.py` | Codex | Fixed: WI-7 narrowed |
| The dry-run forecast leaks through `set_research_plan` arguments; Python output cannot be scrubbed | Codex | Fixed: WI-6 removes the forecast fields only; everything else passes verbatim by the operator's ruling |
| Thinking blocks are dropped in `_parse_response_message`, not where the draft said | Opus, Codex | Fixed: WI-1 |
| The tool list changes on the concluding turn and `tool_choice` changes on the forecast, both breaking the cache | Opus, Codex | Fixed: WI-1 |
| The outer research cut discards a paid loop; the concurrency limiter starves late questions | Opus | Loop deadline fixed (section 6). Limiter left alone: no run since 2026-09-09 held more than 5 questions |
| A terra continuation could be published as Opus | Opus, Codex | Fixed: WI-5 model match; revert switch is a named configuration |
| The driver's system prompt forbids forecasting; Mantic per-bin template mismatch | Opus, Codex | Fixed: WI-4, WI-5 tests |
| The end-to-end probe would publish | Opus, Codex | Fixed: section 9 probe script |
| Mid-season change conflicts with the season rule | Codex | Rejected: the operator ruled there is no such rule; the line in CLAUDE.md and AGENTS.md was corrected |
| The single-survivor clamp becomes routine on Mantic | Opus, Codex | Fixed: WI-8 |
| The success metric joins post ids to question ids and could compare terra with Opus | Codex | Fixed: WI-9 |
| Python acceptance test misses cached and remote-only sources; computed results cannot pass the findings gate | Codex | Fixed: WI-2 |
| Cost guard cannot verify an all-in $3; transcript may be twice the assumed size | Opus, Codex | Section 8 probe prices the real prompts; no transcript trimming (operator ruling), the per-result cap is the guard |
| Decisions 38 and 40 are overridden but unnamed | Opus | Fixed: WI-10 |
