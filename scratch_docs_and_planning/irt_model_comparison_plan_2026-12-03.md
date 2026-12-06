# Model ability on one scale: an IRT-style comparison of ensemble members (2026-12-03)

## Goal

Put every LLM that has served as a nostreambot ensemble member on one ability scale, with posterior
intervals, so models that never forecast the same questions can be compared across eras. Reference
design: the Epoch Capabilities Index (ECI, https://github.com/epoch-research/eci-public, MIT), whose
Bayesian fit is an IRT curve with per-model capability, per-benchmark difficulty and slope, and flat
capability priors. Our response is a continuous, heavy-tailed score per (model, question), so the
likelihood is our own; the borrowed ideas are the per-item offset that absorbs difficulty, the
sum-to-zero identification, flat-ish ability priors, and a diagnostics-gated sampler.

## Data (verified 2026-12-03)

- `backtests/trace_index/members.parquet` joined to `forecasts.parquet` on `forecast_key`; Metaculus only
  (raise on any other platform). Rows: `role == "member"`, `rankable`, non-null `own_score`.
- `own_score` is the Metaculus baseline log score of the member's own declared forecast
  (`member_replay.replay_solo_score` -> `scoring_common`): binary `100(log2 p + 1)`, multiple choice
  `100(log2 p / log2 K + 1)`, numeric and discrete `50 ln(pmf / baseline)`. It is absolute, not
  peer-relative, so the field's strength over time does not enter it (operator ruling 2026-12-03:
  never a peer score as the response).
- Binary member values in comments are post-clamp, and the clamp moved from 0.01/0.99 to 0.02/0.98 at
  the widening flip (`eras.WIDENING_FLIP_MERGED_AT`): 171 pre-flip rows sit at 0.01 or 0.99. Binary
  scores are recomputed from `prob_on_outcome` clipped to the common [0.02, 0.98] so one floor
  applies in every era. Multiple choice already has one floor (0.01) in every era.
- Numeric rows at the grid's censoring floor (`score_censored`, 0-8% per model) are kept as observed:
  the floor is the score a forecast actually earns.
- Exclusions: `cohorts.KNOWN_BUG_QIDS` and `cohorts.DEGRADED_RUN_QIDS` (the canonical cohorts, by
  question id); questions with fewer than two fitted members (no within-question contrast); models
  with fewer than `MIN_ROWS_PER_MODEL` (20) rows, listed as not estimable (today claude-fable-5,
  claude-fable-5.2, gpt-6-sol, one row each). The record-class rule (artifact / comment_backfill /
  log_backfill) concerns research records; member values come from the published comment, so it
  does not split member scores.
- Aliases: `canonical_model_name` rewrites OpenRouter's older version-first Claude slugs, so `claude-4.6-opus`
  becomes `claude-opus-4.6` (bc307cdb introduced the old slug in `llm_configs.py`; the two never share a
  question). A rule rather than a literal map, because model ids may live only in the files
  `tests/test_model_name_locations.py` pins. `grok-4-fast:free` stays a
  separate entrant (a different endpoint). The notebook refits without the alias as a linking check.

## Model

y[q, m] = b[q] + theta[m] + eps,  eps ~ Normal(0, sigma[type(q)] * kappa[m])

- b[q]: per-question offset (difficulty and luck of the outcome), flat prior, integrated out
  analytically, so the fit has about 60 parameters.
- theta[m]: ability in score points per question, ZeroSumNormal(sd 20) over fitted models: identified
  relative to the fitted models' mean, weak enough not to shrink (low bias first).
- sigma[type]: HalfNormal(100) residual scale per question type; kappa[m]: per-model scale
  multiplier, log kappa ZeroSumNormal(0.5), so erratic models get wider intervals.
- theta[a] - theta[b] is the expected own-score difference on the same question, averaged over the
  pooled question set: the "mean points" estimand that matters for the tournament.
- One ability per model, not per type: current members have 15-40 rows per type cell. Points pool
  across types on the score scale, each type weighted by rows over its noise variance (`type_weights`).

Why not per-question scale or discrimination (decided on prototypes, 2026-12-03; those fits did not pass the strict
sampler gate, so the numbers are indicative): a per-question spread reweights toward calm questions. The fitted
gap-versus-spread exponent came out near 0.4 (gaps grow sublinearly with spread), and the per-question-scale fit
reversed the raw paired difference for gemini-3.1-pro-preview (raw -8.3 points against gpt-5.5 on 198 shared
questions, fit roughly +8 to +13): it scored "advantage on a calm question" and forgave confident misses. Ties at the
clamp (24 questions with identical member scores) also make per-question scales degenerate. The additive model
reproduces the raw paired differences within their bootstrap intervals.

## Checks

1. Simulation recovery (built first): simulate from the model with known abilities on a synthetic
   chained incidence (unit test, in the normal suite) and on the real incidence (notebook); 90%
   interval coverage and rank agreement.
2. Recovery from a generator that is not the model: binary forecasts with per-model sharpness and
   noise around a latent probability, outcomes drawn, scored by `scoring_common.binary_log_score`
   with the common clamp, true ability = expected score by Monte Carlo. This tests the estimand
   against skewed, overconfident forecasters.
3. Prior predictive check on within-question deviations; posterior predictive checks per model
   (mean and sd of within-question deviations, lower 5% quantile) and per type.
4. Linking: the model-by-model shared-question graph must be connected (raise otherwise); report
   hops and the weakest link for each comparison, and check interval width grows with distance.
5. Sensitivity fits in the notebook: no alias merge (the two Opus 4.6 spellings should agree);
   gemini-3.1-pro-preview split by config era (the halves should agree if one ability per model holds).
6. Sampler: `posterior_summary.sampling_diagnostics` strict gate (0 divergences, R-hat <= 1.005,
   bulk and tail ESS >= 1000), 8 chains x 4000 draws, numpyro NUTS.

## Files

- `metaculus_bot/performance_analysis/model_ability.py`: loading, preparation, linking graph, model,
  fit, summaries, CLI (`python -m ...model_ability`).
- `metaculus_bot/performance_analysis/model_ability_checks.py`: simulators, recovery, predictive checks.
- `tests/test_model_ability.py`: unit tests in classes, including the recovery fit.
- `Makefile`: `model_ability` target (free, read-only, writes `scratch/model_ability/`).
- `notebooks/model_ability.py`: marimo notebook, display only; run with
  `uv run --with marimo marimo edit notebooks/model_ability.py` (marimo is not a dependency because
  pyproject.toml carries another agent's uncommitted edits).
- `docs/performance_analysis.md`: a "Model ability on one scale" section.

## Out of scope

The published aggregate and the gap-fill ghost as entrants (the aggregate is a function of the
members and needs its own fit); per-type abilities; reasoning-effort variants of one model id.
