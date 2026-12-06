import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import json

    import marimo as mo
    import numpy as np
    import pandas as pd

    from metaculus_bot.performance_analysis import model_ability as ability
    from metaculus_bot.performance_analysis import model_ability_checks as checks
    from metaculus_bot.performance_analysis import model_ability_plots as plots

    notebook_directory = mo.notebook_dir()
    if notebook_directory is None:
        raise ValueError("the model-ability notebook must run from a saved file")
    INDEX_DIR = notebook_directory.parent / "backtests" / "trace_index"
    FIT_ROOT = notebook_directory.parent / "scratch" / "model_ability" / "fits"
    CURRENT_MEMBERS = ("gpt-6.1-sol", "claude-opus-5.5", "gemini-4-argon", "gemini-3.1-pro-preview")
    RECENT_MEMBERS = (*CURRENT_MEMBERS, "gpt-5.6-sol", "claude-opus-4.8", "gpt-5.5")
    RAW_COMPARISON_MIN_SHARED = 60
    RECOVERY_FIT = {"draws": 2000, "tune": 1000, "chains": 8, "spec": ability.Spec.POOLED}
    MODEL_RECOVERY_REPLICATES = 10
    CALIBRATION_REPLICATES = 5
    SPLIT_MODEL = "gemini-3.1-pro-preview"
    WORST_ROWS = 5
    plots.use_style()


@app.cell
def _(data, diagnostics, manifest):
    _first, _last = data.rows["submitted_at"].min(), data.rows["submitted_at"].max()
    _excluded = ", ".join(f"{count} {reason.replace('_', ' ')}" for reason, count in data.excluded.items())
    _sparse = ", ".join(f"{model} ({rows})" for model, rows in data.sparse_models.items())
    mo.md(
        f"""
    # Model ability on one scale, across eras

    **Question.** How well does each LLM that has served as a nostreambot ensemble member forecast, on one scale,
    when models from different eras never forecast the same questions?

    **Data.** The trace index built {manifest["built_at"][:10]} (`backtests/trace_index/`): {len(data.scores):,}
    scored member forecasts on {len(data.question_keys):,} resolved Metaculus questions from {len(data.models)} models,
    submitted {_first:%Y-%m-%d} to {_last:%Y-%m-%d}. All rankable member rows are used, with no sampling. Rows left
    out: {_excluded}. Models with too few rows to estimate (rows in brackets): {_sparse}.

    **Status.** Final for this build of the index; rerun after `make trace_index`. Fits are saved under
    `scratch/model_ability/fits/`, one folder per index build, so a rerun on the same build only reloads them. The main fit passed the strict
    sampler gate ({diagnostics["divergences"]} divergences, largest R-hat {diagnostics["max_r_hat"]:.4f}, smallest
    bulk ESS {diagnostics["min_ess_bulk"]:,.0f}).

    **Specification.** This notebook documents the earlier specification, one ability per model.
    `notebooks/model_ability_review.py` presents the vendor, trend and type hierarchy that replaced it.

    **Where the results are.** Section 1 ranks every model, Section 2 compares the current members, Section 3 follows
    each vendor's lineage. Sections 4 to 8 support them, and Section 9 says what the model cannot tell you.
    """
    )
    return


@app.cell
def _():
    mo.md(
        r"""
    ## Methods

    - **Score.** The Metaculus baseline log score of a member's own forecast, scored as if it had been published
      alone (`own_score`) and converted to spot-peer point units. The score is absolute, so the field's strength over
      time does not enter it.
      Binary scores are recomputed with the 2% and 98% clamp in every era, since comments before May 2026 carry a
      1% clamp.
    - **Ability.** From the model `score = question offset + ability + noise`. The question offset absorbs how
      hard the question was and how lucky its outcome, and is integrated out. The noise is normal with a scale per
      question type times a scale per model. Ability is in score points per question, relative to the mean of the
      fitted models, so a difference between two models is the expected difference in their scores on the same
      question. Models that never met are compared through chains of shared questions.
    - **Raw paired difference.** The plain mean score difference on the questions two models both forecast, with a
      bootstrap interval over questions.
    - **Recovery checks.** Simulate scores with known abilities on the real model-by-question pattern, refit, and
      check that the intervals cover the truth.
    """
    )
    return


@app.cell
def _():
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text())
    fit_dir = FIT_ROOT / manifest["built_at"].replace(":", "")
    member_rows = ability.load_member_rows(INDEX_DIR)
    data = ability.prepare_ability_data(member_rows, merge_free_routes=False)
    assert data.rows.groupby("forecast_key")["model"].size().min() >= 2
    assert not data.rows.duplicated(["forecast_key", "model"]).any()
    assert (data.rows["platform"] == "metaculus").all()
    data.rows[["question_id", "question_type", "model", "submitted_at", "config_era", "score"]].head()
    return data, fit_dir, manifest, member_rows


@app.cell
def _(data, fit_dir):
    inference = ability.fit_or_load(data, fit_dir / "main.nc", spec=ability.Spec.POOLED)
    diagnostics = ability.fit_diagnostics(inference)
    table = ability.ability_table(data, inference)
    weights = ability.type_weights(data, inference)
    return diagnostics, inference, table, weights


@app.cell
def _(table):
    plots.ability_forest(table, title="Ability of every ensemble member, points per question")
    return


@app.cell
def _(data, table):
    _best = table.iloc[0]
    _worst = table.iloc[-1]
    _current = table[table["model"].isin(CURRENT_MEMBERS)]
    _width = (_current["ability_high_90"] - _current["ability_low_90"]).median()
    _older = table[~table["model"].isin(CURRENT_MEMBERS) & (table["rows"] >= 150)]
    _older_width = (_older["ability_high_90"] - _older["ability_low_90"]).median()
    _shared = pd.DataFrame(ability.shared_question_counts(data), index=data.models, columns=data.models)
    _newest = [model for model in CURRENT_MEMBERS if model != SPLIT_MODEL]
    _newest_rows = table[table["model"].isin(_newest)]["rows"]
    _bridge = _shared.loc[_newest, [model for model in data.models if model not in _newest]].max().max()
    assert _width > _older_width
    mo.md(
        f"""
    ## 1. Ranking

    The highest posterior mean is {_best.model} at {_best.ability:+.1f} points (90% interval
    {_best.ability_low_90:+.1f} to {_best.ability_high_90:+.1f}); the lowest is {_worst.model} at
    {_worst.ability:+.1f}. The current members' 90% intervals are a median {_width:.0f} points wide against
    {_older_width:.0f} for models with at least 150 rows. The three newest ({", ".join(_newest)}) have
    {_newest_rows.min()} to {_newest_rows.max()} rows each and share at most {_bridge} questions with any older
    model, so their place on the long-run scale rests on a thin bridge. Most of the ranking among models within a few points of each other is not settled by
    these data.
    """
    )
    return


@app.cell
def _(data, inference):
    recent_pairs = ability.pairwise_table(data, inference, ability.all_pairs(RECENT_MEMBERS))
    current_pairs = recent_pairs[
        recent_pairs["model_a"].isin(CURRENT_MEMBERS) & recent_pairs["model_b"].isin(CURRENT_MEMBERS)
    ].assign(label=lambda frame: frame["model_a"] + "  minus  " + frame["model_b"])
    plots.difference_forest(current_pairs, title="Current members, pairwise ability differences")
    return current_pairs, recent_pairs


@app.cell
def _(current_pairs, data):
    _lines = "\n".join(
        f"- {row.model_a} minus {row.model_b}: {row.difference:+.1f} points (90% interval {row.difference_low_90:+.1f}"
        f" to {row.difference_high_90:+.1f}), P(first better) {row.prob_a_better:.2f}, {row.shared_questions} shared"
        " questions."
        for row in current_pairs.itertuples()
    )
    _settled = current_pairs[(current_pairs["difference_low_90"] > 0) | (current_pairs["difference_high_90"] < 0)]
    _newest = [model for model in CURRENT_MEMBERS if model != SPLIT_MODEL]
    _together = (
        data.rows[data.rows["model"].isin(_newest)].groupby("forecast_key")["model"].nunique() == len(_newest)
    ).sum()
    mo.md(
        f"""
    ## 2. The current members

    {_lines}

    {len(_settled)} of {len(current_pairs)} pairs have a 90% interval that excludes zero. {", ".join(_newest)} forecast
    {_together} questions together, so the differences among them are better determined than their positions on the
    long-run scale. {SPLIT_MODEL} never met gemini-4-argon, so that comparison runs through a chain.
    """
    )
    return


@app.cell
def _(data, inference):
    plots.probability_heatmap(
        ability.probability_matrix(data, inference, RECENT_MEMBERS),
        title="Recent and current members: P(row scores higher than column on the same question)",
    )
    return


@app.cell
def _(data, inference, table):
    lineage = ability.pairwise_table(data, inference, ability.lineage_pairs(table)).assign(
        label=lambda frame: (
            frame["model_a"].map(ability.vendor_of) + ": " + frame["model_a"] + " minus " + frame["model_b"]
        )
    )
    plots.difference_forest(
        lineage, title="Within each vendor, each model minus the one used before it (tier switches included)"
    )
    return (lineage,)


@app.cell
def _(lineage):
    _better = lineage[lineage["prob_a_better"] > 0.9]
    _worse = lineage[lineage["prob_a_better"] < 0.1]
    mo.md(
        f"""
    ## 3. Vendor lineages

    Each row compares a model with the same vendor's previous model, in order of first use. {len(_better)} of
    {len(lineage)} successions have P(newer better) above 0.9 and {len(_worse)} below 0.1; the rest are not settled.
    A step between eras rests on the chain of shared questions between them, so its interval is wider than the
    step between two models that served together.
    """
    )
    return


@app.cell
def _(data, table):
    links = ability.linking_table(data)
    plots.linking_graph(table, links, title="Which models forecast the same questions")
    return (links,)


@app.cell
def _(data, inference):
    all_pairs = ability.pairwise_table(data, inference, ability.all_pairs(data.models))
    _sd_by_hops = all_pairs.groupby("hops")["difference_sd"].median()
    assert _sd_by_hops.is_monotonic_increasing
    plots.width_versus_link(all_pairs, title="Comparison uncertainty against the chain that links two models")
    return (all_pairs,)


@app.cell
def _(all_pairs, links):
    _sd_by_hops = all_pairs.groupby("hops")["difference_sd"].median()
    _hops = ", ".join(f"{hops} hop(s) {sd:.1f}" for hops, sd in _sd_by_hops.items())
    mo.md(
        f"""
    ## 4. How the eras are linked

    The graph is connected: every pair of models is joined by a chain of shared questions, at most
    {int(links["hops"].max())} hops long. The median posterior sd of a pairwise difference grows with the chain's
    length ({_hops} points), as it should. A cross-era comparison rests on those chains; there is no common yardstick
    beyond them.
    """
    )
    return


@app.cell
def _(all_pairs, data):
    _close = all_pairs[all_pairs["shared_questions"] >= RAW_COMPARISON_MIN_SHARED]
    raw_pairs = checks.paired_mean_differences(
        data, list(zip(_close["model_a"], _close["model_b"], strict=True)), np.random.default_rng(0)
    )
    fitted_versus_raw = _close.merge(raw_pairs, on=["model_a", "model_b", "shared_questions"], validate="one_to_one")
    plots.model_versus_raw(fitted_versus_raw, title="Fitted differences against raw paired means")
    return (fitted_versus_raw,)


@app.cell
def _(fitted_versus_raw, weights):
    _inside = (
        (fitted_versus_raw["difference"] >= fitted_versus_raw["raw_low_90"])
        & (fitted_versus_raw["difference"] <= fitted_versus_raw["raw_high_90"])
    ).mean()
    _correlation = np.corrcoef(fitted_versus_raw["difference"], fitted_versus_raw["raw_difference"])[0, 1]
    _text = mo.md(
        f"""
    ## 5. The fit against raw paired means

    For the {len(fitted_versus_raw)} pairs that shared at least {RAW_COMPARISON_MIN_SHARED} questions, the fitted
    difference falls inside the raw paired mean's 90% bootstrap interval for {_inside:.0%} of pairs (correlation
    {_correlation:.2f}). The fit is close to the raw means but not equal to them: it also uses every other chain
    between the two models, and it weights each model's rows by that model's noise scale. This is the check that the
    ability is "mean points", not a robust "typical question" measure that would forgive confident misses.

    Within a model, each question type is weighted by its rows over its noise variance, so a type with small score
    differences between members counts for more per row than its share of rows. The table gives each type's share
    of rows and of weight; the raw means above weight every question equally, so their agreement with the fit says
    the weighting moves the abilities little.
    """
    )
    mo.vstack([_text, weights.round(3)])
    return


@app.cell
def _(data, fit_dir, inference):
    model_recovery = ability.table_or_load(
        fit_dir / "model_recovery_strict.parquet",
        lambda: checks.model_recovery_replications(
            data, inference, replications=MODEL_RECOVERY_REPLICATES, seed=100, **RECOVERY_FIT
        ),
    )
    plots.recovery_scatter(model_recovery, title="Recovery of known abilities on the real design")
    return (model_recovery,)


@app.cell
def _(data, fit_dir):
    _rng = np.random.default_rng(200)
    calibration = checks.calibration_truth(
        sharpness=_rng.uniform(0.6, 1.6, len(data.models)), noise_sd=_rng.uniform(0.2, 1.0, len(data.models)), rng=_rng
    )
    calibration_recovery = ability.table_or_load(
        fit_dir / "calibration_recovery_strict.parquet",
        lambda: checks.calibration_recovery_replications(
            data, calibration, replications=CALIBRATION_REPLICATES, seed=300, **RECOVERY_FIT
        ),
    )
    plots.recovery_scatter(calibration_recovery, title="Recovery when forecasts, not scores, are simulated")
    return (calibration_recovery,)


@app.cell
def _(calibration_recovery, model_recovery):
    def _summary(frame: pd.DataFrame) -> tuple[float, float]:
        per_replicate = frame.groupby("replicate")[["true_ability", "estimate"]].corr().xs("true_ability", level=1)
        return frame["covered"].mean(), per_replicate["estimate"].median()

    _model_coverage, _model_correlation = _summary(model_recovery)
    _calibration_coverage, _calibration_correlation = _summary(calibration_recovery)
    _both = pd.concat([model_recovery, calibration_recovery])
    mo.md(
        f"""
    ## 6. Recovery checks

    **From the model's own generator.** Scores simulated with the fitted abilities and noise scales on the real
    model-by-question pattern, {MODEL_RECOVERY_REPLICATES} replicates: the 90% intervals cover the true ability
    {_model_coverage:.0%} of the time, and the median correlation between true and estimated ability is
    {_model_correlation:.2f}.

    **From a generator that is not the model.** Every question is made binary with a latent probability and an
    outcome; each model forecasts with its own sharpness (some overconfident) and noise, and the forecast is scored
    by the real rule. True ability is each model's expected score. Over {CALIBRATION_REPLICATES} replicates the 90%
    intervals cover the truth {_calibration_coverage:.0%} of the time (median correlation
    {_calibration_correlation:.2f}). This tests the mean-points estimand against skewed, heavy-tailed scores of the
    kind the real data have.

    Every refit passed the strict sampler gate (largest R-hat {_both["max_r_hat"].max():.4f}, smallest bulk ESS
    {_both["min_ess_bulk"].min():,.0f}); a refit that failed it would have stopped the notebook.
    """
    )
    return


@app.cell
def _(data, inference):
    posterior_checks = checks.posterior_predictive_table(data, inference, np.random.default_rng(400))
    plots.predictive_intervals(
        posterior_checks[posterior_checks["group"].isin(data.models)],
        statistic="5th percentile of deviation",
        title="Lower tail of each model's scores, observed and predicted",
    )
    return (posterior_checks,)


@app.cell
def _(data, posterior_checks):
    plots.predictive_intervals(
        posterior_checks[posterior_checks["group"].isin(data.models)],
        statistic="mean deviation",
        title="Each model's mean score against its co-members, observed and predicted",
    )
    return


@app.cell
def _(data, posterior_checks):
    _prior_checks = checks.prior_predictive_table(data, np.random.default_rng(500))
    _prior_spread = _prior_checks[
        (_prior_checks["statistic"] == "sd of deviation") & _prior_checks["group"].isin(data.types)
    ]
    _per_model = posterior_checks[posterior_checks["group"].isin(data.models)]
    _tail = _per_model[_per_model["statistic"] == "5th percentile of deviation"]
    _mean = _per_model[_per_model["statistic"] == "mean deviation"]
    _tail_outside = ((_tail["predictive_p"] < 0.05) | (_tail["predictive_p"] > 0.95)).sum()
    _tail_milder = (_tail["observed"] > _tail["replicated_high_90"]).sum()
    _mean_outside = ((_mean["predictive_p"] < 0.05) | (_mean["predictive_p"] > 0.95)).sum()
    _overall = posterior_checks[posterior_checks["group"] == "all"].set_index("statistic")
    _median_observed = _overall.loc["median absolute deviation", "observed"]
    _median_replicated = _overall.loc["median absolute deviation", "replicated_median"]
    _extreme_observed = _overall.loc["99th percentile absolute deviation", "observed"]
    _extreme_replicated = _overall.loc["99th percentile absolute deviation", "replicated_median"]
    assert _median_observed < _median_replicated
    assert _extreme_observed > _extreme_replicated
    _prior_text = ", ".join(f"{row.group} {row.predictive_p:.2f}" for row in _prior_spread.itertuples())
    mo.md(
        f"""
    ## 7. Predictive checks

    Each model's mean score against its co-members, the quantity the ability estimates, is reproduced:
    {_mean_outside} of {len(_mean)} models fall outside the replicated 90% interval. The shape of the noise is not.
    Real deviations from co-members are more peaked and have longer extreme tails than normal noise: the observed
    median absolute deviation is {_median_observed:.1f} points against a replicated {_median_replicated:.1f}, and
    the 99th percentile {_extreme_observed:.0f} against {_extreme_replicated:.0f}. So {_tail_outside} of
    {len(_tail)} models have a 5th percentile outside its replicated interval, {_tail_milder} of them milder than the
    normal noise predicts. Section 6 shows the ability intervals still cover the truth under scored forecasts with
    tails like these. A heavy-tailed noise model would fit the shape better, but it would also discount the rare
    confident misses that cost real points, which is the estimand drift described in the methods doc.

    The prior predictive spread of deviations brackets the observed one for every question type (prior predictive
    p: {_prior_text}).
    """
    )
    return


@app.cell
def _(fit_dir, member_rows):
    _unmerged_data = ability.prepare_ability_data(member_rows, merge_slug_spellings=False, merge_free_routes=False)
    _unmerged = ability.fit_or_load(_unmerged_data, fit_dir / "unmerged_aliases.nc", spec=ability.Spec.POOLED)
    ability.fit_diagnostics(_unmerged)
    _unmerged_pair = ability.pairwise_table(_unmerged_data, _unmerged, [("claude-opus-4.6", "claude-4.6-opus")])
    _split_data = ability.prepare_ability_data(
        ability.split_model_by_era(member_rows, SPLIT_MODEL), merge_free_routes=False
    )
    _split = ability.fit_or_load(_split_data, fit_dir / "split_by_era.nc", spec=ability.Spec.POOLED)
    ability.fit_diagnostics(_split)
    _halves = [model for model in _split_data.models if model.startswith(SPLIT_MODEL + "@")]
    _split_pairs = ability.pairwise_table(_split_data, _split, ability.all_pairs(_halves))
    sensitivity = {
        "unmerged_pair": _unmerged_pair,
        "split_pairs": _split_pairs,
        "split_table": ability.ability_table(_split_data, _split),
    }
    return (sensitivity,)


@app.cell
def _(all_pairs, sensitivity, table):
    _alias = sensitivity["unmerged_pair"].iloc[0]
    _split_pairs, _split_table = sensitivity["split_pairs"], sensitivity["split_table"]
    _split_lines = "\n".join(
        f"- {row.model_a} minus {row.model_b}: {row.difference:+.1f} (90% interval {row.difference_low_90:+.1f} to"
        f" {row.difference_high_90:+.1f}), P(first better) {row.prob_a_better:.2f}."
        for row in _split_pairs.itertuples()
    )
    _halves = _split_table[_split_table["model"].str.startswith(SPLIT_MODEL + "@")]
    _others = table[table["model"] != SPLIT_MODEL].set_index("model")["ability"]
    _others_split = _split_table.set_index("model")["ability"].loc[_others.index]
    _shift = (_others_split - _others_split.mean()) - (_others - _others.mean())
    _moved = _shift.abs().idxmax()
    _free = all_pairs[(all_pairs["model_a"] == "grok-4-fast") & (all_pairs["model_b"] == "grok-4-fast:free")].iloc[0]
    _note = mo.md(
        f"""
    ## 8. Sensitivity fits

    **The two spellings of Claude Opus 4.6.** Fitted as separate models, claude-opus-4.6 minus claude-4.6-opus is
    {_alias.difference:+.1f} points (90% interval {_alias.difference_low_90:+.1f} to {_alias.difference_high_90:+.1f},
    linked through {_alias.hops} hop(s); the two spellings never shared a question). The interval includes zero, so
    the data do not contradict merging them.

    **One ability per model.** {SPLIT_MODEL}, the main bridge between eras, refitted as one model per config era:

    {_split_lines}

    If one ability per model held, these differences would sit near zero. A large one means the bridge model's
    standing moved between eras (a prompt or pipeline change that suited it differently), and every cross-era
    comparison that runs through it inherits that shift. Splitting it moves every other model's ability by at most
    {abs(_shift[_moved]):.1f} points ({_moved}, against the mean of the other models), so the main ranking does not
    hinge on treating it as one model.

    **The same weights behind two endpoints.** grok-4-fast minus grok-4-fast:free (OpenRouter's free route, used for
    two weeks in September 2025) is {_free.difference:+.1f} points (90% interval {_free.difference_low_90:+.1f} to
    {_free.difference_high_90:+.1f}). Like the bridge split, this is a contrast within one model that the posterior
    intervals do not account for; differences of this size between models of different eras should be read with it in
    mind.
    """
    )
    mo.vstack([_note, _halves[["model", "rows", "eras", "ability", "ability_low_90", "ability_high_90"]].round(1)])
    return


@app.cell
def _(data, table):
    _deviations = data.rows.assign(deviation=checks.within_question_deviations(data, data.scores))
    deviation_profile = (
        _deviations.groupby("model")["deviation"]
        .agg(
            mean_vs_co_members="mean",
            median_vs_co_members="median",
            share_below_minus_100=lambda values: (values < -100).mean(),
        )
        .loc[table["model"]]
        .round(2)
    )
    mo.vstack(
        [
            mo.md(
                "**Each model's scores against its co-members on the same question**: the mean, the median, and the"
                " share of rows more than 100 points below the question's mean score."
            ),
            deviation_profile,
        ]
    )
    return


@app.cell
def _(data, table):
    _extremes = [table.iloc[0]["model"], table.iloc[1]["model"], table.iloc[-1]["model"], table.iloc[-2]["model"]]
    mo.vstack(
        [mo.md("## Raw rows behind the extreme estimates")]
        + [
            mo.vstack(
                [
                    mo.md(f"**{model}**: its {WORST_ROWS} rows furthest below its co-members"),
                    checks.worst_rows(data, model, WORST_ROWS).round(2),
                ]
            )
            for model in _extremes
        ]
    )
    return


@app.cell
def _(data, table, weights):
    _sparse = ", ".join(data.sparse_models) or "none"
    _weight_text = ", ".join(
        f"{row.question_type} {row.share_of_weight:.0%} of the weight from {row.share_of_rows:.0%} of the rows"
        for row in weights.itertuples()
    )
    _few = table[table["rows"] < 60]["model"].tolist()
    mo.md(
        f"""
    ## 9. What this model can and cannot say

    - It cannot place {_sparse}: each has fewer than {ability.MIN_ROWS_PER_MODEL} scored rows. Models with under 60
      rows ({", ".join(_few)}) have intervals too wide to rank them against close neighbours.
    - Ability is one number per model, pooled over question types on the score scale and weighted by rows over
      each type's noise variance: {_weight_text}. A model better at numeric than binary questions is averaged.
    - Ability is attached to a model id. A model id run at another reasoning effort, or under another prompt, is
      treated as the same model; Section 8's split shows how much one bridge model moved between eras.
    - Comparisons across eras rest on chains of shared questions (Section 4). A pipeline change that helped some
      models more than others in one era would be read as ability.
    - A member missing from a question (dropped at the soft deadline, or unparsed) is treated as missing at random.
      A model that tends to drop out on hard questions would look better than it is.
    - The score is the member's own forecast scored alone, not its contribution to the published median or mean.
      A model that is sharp and usually right but sometimes confidently wrong can still help the aggregate, whose
      median clips its misses.
    """
    )
    return


@app.cell
def _(all_pairs, recent_pairs, table):
    mo.vstack(
        [
            mo.md("## Appendix"),
            mo.md("**Every model's ability** (points per question, relative to the mean fitted model)"),
            table.round(2),
            mo.md("**Recent and current members, every pair**"),
            recent_pairs.round(2),
            mo.md("**Every pair of models**"),
            all_pairs.round(2),
        ]
    )
    return


@app.cell
def _(data, diagnostics, posterior_checks):
    mo.vstack(
        [
            mo.md("**Posterior predictive checks**"),
            posterior_checks.round(2),
            mo.md(f"**Sampler diagnostics** (draws {diagnostics['draws']:,}); rows excluded: {data.excluded}"),
            pd.DataFrame(diagnostics["parameters"]).round(4),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
