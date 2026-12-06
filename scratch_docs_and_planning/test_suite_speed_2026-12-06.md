# Test suite speed (2026-12-06)

Goal: the default suite (`make test`, CI's test job, the pre-push hook) takes about 11.5 minutes locally
(691 s, 10,259 tests, serial, 12 cores idle). Bring it to a couple of minutes without losing coverage
of behaviour callers depend on. Operator direction: optimize or cut long tests, move less important
ones to a slow suite; MCMC tests should run only rarely.

Evidence: `~/logs/test_durations.log` (`pytest --durations=0 --durations-min=0.5`). 96 test phases
over 0.5 s sum to 587 s; the other ~10,160 tests take ~100 s together.

| File | Seconds | Cause (to confirm) |
|---|---|---|
| tests/test_model_ability.py | 173 | MCMC fits |
| tests/test_paired_comparison.py | 127 | MCMC fits (some already marked slow) |
| tests/test_open_bound_tails_e2e.py | 112 | each test ~10.1 s or ~20.3 s: looks like an unmocked 10 s wait or deadline |
| tests/test_aggregation_replay.py | 25 | one CLI test |
| tests/backtest/test_backtest_e2e.py | 22 | e2e |
| tests/test_backfill_cli.py | 17 | subprocess startup |
| tests/test_performance_analysis_type_pooling.py | 14 | MCMC (marked slow) |
| tests/test_prod_import_hygiene.py, backtest run lock, cross-pollination analysis, trace_review app, section strip, clip threshold CLI, native search provider, forecast alert e2e, fallback_openrouter teardown | 5-9 each | mixed: subprocesses, real sleeps |

Items:
1. MCMC / sampler tests (model_ability, paired_comparison, type_pooling, and any other test that runs a
   sampler) are marked `slow` and deselected by default (addopts). The `slow` marker already exists but
   is never deselected. New `make test_slow` runs only them; `make test_all` runs everything but live
   and backtest_parity.
2. A separate GitHub workflow runs the slow tests on workflow_dispatch, weekly on a schedule, and on
   push or pull_request touching the sampler modules or their tests (paths filter). Free (Actions
   minutes only); no bot run.
3. Non-MCMC tests over ~3 s: find the cause. Patch unmocked sleeps, waits, deadlines and budgets
   through the constants or module attributes the code reads (patch where used), shrink oversized
   fixtures, reuse expensive module-scoped setup. Mark slow only what is inherently heavy and low value
   for every push. Never loosen an assertion or mock away the behaviour under test.
4. pytest-xdist (dev dependency) runs the default suite in parallel in `make test`, CI's test job
   (with coverage) and the pre-push hook. Targeted runs (`make test-select`, plain `uv run pytest
   path`) stay serial unless asked. Fix any test that breaks under parallel runs at its cause (shared
   files, cwd, env, ports, global state); never by forcing serial execution unless a test genuinely
   needs exclusive access, and then group it with `xdist_group` and say why.
5. Verify: full default suite passes three times in parallel; `make test_slow` passes; record wall times.
6. Update the testing lines in AGENTS.md (Development paragraph: suite time, pre-push hook), the testing
   section of docs/operations.md or wherever `make test` targets are documented, and the CI timeout
   comment in ci.yaml if its numbers no longer hold.
