# /// script
# [tool.marimo.display]
# theme = "dark"
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import logging

    from streamlit import logger as streamlit_logger

    # Importing metaculus_bot loads forecasting_tools, which logs cost-tracking and streamlit-cache warnings.
    streamlit_logger.set_log_level("error")
    logging.getLogger("forecasting_tools").setLevel(logging.ERROR)

    import json
    from typing import cast

    import marimo as mo
    import numpy as np
    import pandas as pd

    from metaculus_bot.constants import MODEL_RELEASES, OPENROUTER_LISTING
    from metaculus_bot.performance_analysis import model_ability as ability
    from metaculus_bot.performance_analysis import model_ability_checks as checks
    from metaculus_bot.performance_analysis import model_ability_plots as plots

    notebook_directory = mo.notebook_dir()
    if notebook_directory is None:
        raise ValueError("the model-ability review must run from a saved notebook")
    ROOT = notebook_directory.parent
    INDEX_DIR = ROOT / "backtests" / "trace_index"
    FIT_ROOT = ROOT / "scratch" / "model_ability" / "fits"
    FIGURES = ROOT / "scratch" / "model_ability" / "figures"
    SEED = 20261204
    FOLDS = 10
    FORWARD_CUTOFF = pd.Timestamp("2026-10-01", tz="UTC")
    EARLIER_FORWARD_CUTOFF = pd.Timestamp("2026-08-01", tz="UTC")
    SCORED_CURRENT_MODELS = ("gpt-6.1-sol", "claude-opus-5.5", "gemini-4-argon")
    REDUCED_KNOT_QUANTILES = (0.1, 0.5, 0.9)
    ROBUSTNESS_VARIANTS = (
        ("Baseline four-knot spline", "baseline", "spline", ability.TREND_KNOT_QUANTILES, 1.0, 1.0),
        ("Linear trend", "linear", "linear", ability.TREND_KNOT_QUANTILES, 1.0, 1.0),
        ("Quadratic trend", "quadratic", "quadratic", ability.TREND_KNOT_QUANTILES, 1.0, 1.0),
        ("Reduced-knot spline", "reduced_knots", "spline", REDUCED_KNOT_QUANTILES, 1.0, 1.0),
        ("Wider type spread prior", "wide_type", "spline", ability.TREND_KNOT_QUANTILES, 1.0, 2.0),
        ("Half spread priors", "half_spread", "spline", ability.TREND_KNOT_QUANTILES, 0.5, 1.0),
        ("Double spread priors", "double_spread_bounded_normal", "spline", ability.TREND_KNOT_QUANTILES, 2.0, 1.0),
    )
    RECOVERY_REPLICATIONS = 8
    TYPE_NAMES = {
        "binary": "Binary",
        "numeric": "Numeric",
        "multiple_choice": "Multiple choice",
        "discrete": "Discrete",
    }
    GROK = "grok-4-fast"
    GEMINI = "gemini-3.1-pro-preview"
    GROK_REFERENCES = ("kimi-k2-0905", "qwen3-235b-a22b-thinking-2507", "o3", "gpt-5")
    OLD_SPEC = "one ability per model (previous)"
    NEW_SPEC = "vendor, trend and type hierarchy (new)"
    plots.use_style()


@app.cell
def _():
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text())
    fit_dir = FIT_ROOT / manifest["built_at"].replace(":", "")
    member_rows = ability.load_member_rows(INDEX_DIR)
    data = ability.prepare_ability_data(member_rows)
    pooled_data = ability.prepare_ability_data(member_rows, merge_free_routes=False)
    assert data.question_keys == pooled_data.question_keys
    inference = ability.fit_or_load(data, fit_dir / "hierarchical_bounded_normal.netcdf")
    pooled = ability.fit_or_load(pooled_data, fit_dir / "main.nc", spec=ability.Spec.POOLED)
    diagnostics = ability.fit_diagnostics(inference)
    ability.fit_diagnostics(pooled)
    released = {model: pd.Timestamp(MODEL_RELEASES[model].released) for model in data.models}
    table = ability.ability_table(data, inference).assign(released=lambda frame: frame["model"].map(released))
    pooled_table = ability.ability_table(pooled_data, pooled)
    latest = table.loc[table["last_submitted"] == table["last_submitted"].max(), "model"].tolist()
    return (
        data,
        diagnostics,
        fit_dir,
        inference,
        latest,
        pooled,
        pooled_data,
        pooled_table,
        table,
    )


@app.cell
def _(data, diagnostics):
    _mix = ", ".join(f"{TYPE_NAMES[t].lower()} {w:.0%}" for t, w in ability.PRODUCTION_TYPE_MIX.items())
    _first, _last = data.rows["submitted_at"].min(), data.rows["submitted_at"].max()
    mo.md(
        f"""
    # Forecasting ability of every LLM our Metaculus bot has used, on one scale

    **Question.** How good is each LLM that has served in our bot's forecasting ensemble, on one scale, although
    most of them never forecast the same questions?

    **Data.** {len(data.scores):,} forecasts by {len(data.models)} models on {len(data.question_keys):,} resolved
    Metaculus questions, {_first.day} {_first:%b %Y} to {_last.day} {_last:%b %Y}, all rows. Each forecast is scored
    alone with Metaculus's baseline log score, converted to spot-peer point units for each question type.

    **Model.** Score = question difficulty + ability + noise. Ability combines the vendor, one release-date trend
    shared by all vendors, a small-or-fast tier, the model, and the question type; a deviation per model and period
    absorbs drift when the bot's setup changed (18 May and 21 July 2026). The headline weights question types by the bot's mix ({_mix}). Units: points per
    question against the average model. Sampler: {diagnostics["divergences"]} divergences, largest R-hat
    {diagnostics["max_r_hat"]:.3f}.

    Questions are treated as independent. Related questions about one event can make intervals, pairwise probabilities
    and held-out standard errors overconfident. Period deviations are not centered within each model, so a model seen
    in one period has some signal assigned to the period term and excluded from the headline.
    """
    )


@app.cell
def _(data, inference, latest, table):
    _pairs = ability.pairwise_table(data, inference, ability.all_pairs(latest))
    _open = ((_pairs["difference_low_90"] < 0) & (_pairs["difference_high_90"] > 0)).all()
    assert _open, "the title says no current pair is settled"
    _fig = plots.ability_forest(
        table, title="Every member on one scale; no current member is clearly ahead of another", highlight=latest
    )
    plots.save_figure(_fig, FIGURES, "ability_forest")


@app.cell
def _(latest, table):
    _current = table[table["model"].isin(latest)]
    _width = (_current["ability_high_90"] - _current["ability_low_90"]).median()
    mo.md(
        f"""
    The current members sit at {", ".join(f"{r.model} {r.ability:+.1f}" for r in _current.itertuples())}, with 90%
    intervals a median {_width:.0f} points wide; every pairwise 90% interval among them includes zero.
    """
    )


@app.cell
def _(data, inference, table):
    _days = pd.date_range(table["released"].min(), table["released"].max(), freq="7D").date
    trend = ability.trend_curve(data, inference, list(_days))
    _peak = trend.loc[trend["mean"].idxmax()]
    _start, _end = trend.iloc[0], trend.iloc[-1]
    _gain = _peak["mean"] - _start["mean"]
    assert _gain > 0, "the title says ability rose with release date"
    assert (_end["high"] - _end["low"]) > 2 * (_peak["high"] - _peak["low"]), (
        "the title says the late trend is uncertain"
    )
    _fig = plots.ability_by_release(
        table,
        trend,
        title=f"Ability rose about {_gain:.0f} points with release date up to {_peak['released']:%B %Y}; later it is uncertain",
    )
    plots.save_figure(_fig, FIGURES, "ability_by_release")
    return (trend,)


@app.cell
def _(inference, trend):
    _spreads = ability.spread_table(inference).set_index("spread")
    _end = trend.iloc[-1]
    mo.md(
        f"""
    The trend rises through spring 2026, then flattens, but few models sit on its late part: by
    {_end["released"]:%B %Y} its 90% band spans {_end["low"]:+.0f} to {_end["high"]:+.0f} points. Models deviate from
    their vendor, date and tier by only {_spreads.loc["model", "posterior_median"]:.1f} points (posterior median), so
    the newest models' estimates come mostly from their vendor and release date.
    """
    )


@app.cell
def _(data, inference, table):
    _recent = table.loc[table["last_submitted"] >= pd.Timestamp("2026-05-18", tz="UTC"), "model"]
    _by_type = ability.type_ability_table(data, inference)
    _by_type = _by_type[_by_type["model"].isin(_recent)].assign(vendor=lambda f: f["model"].map(ability.vendor_of))
    _fig = plots.type_ability_grid(
        _by_type, title="Ability by question type, models used since 18 May 2026", type_names=TYPE_NAMES
    )
    plots.save_figure(_fig, FIGURES, "ability_by_type")


@app.cell
def _(inference):
    _type = ability.spread_table(inference).set_index("spread").loc["type"]
    mo.md(
        f"""
    Per-type abilities stay close to each model's average: the learned spread across types is
    {_type["posterior_median"]:.1f} points, small next to the gaps between models.
    """
    )


@app.cell
def _():
    mo.md("""
    ## Why one model scored differently in two periods
    """)


@app.cell
def _(data):
    _grok = data.rows[data.rows["model"] == GROK]
    _keys = np.asarray(data.question_keys)
    windows = {}
    for _route, _name in ((ability.FREE_ROUTE, "free"), (ability.STANDARD_ROUTE, "paid")):
        _rows = _grok[_grok["route"] == _route]
        _first, _last = _rows["submitted_at"].min(), _rows["submitted_at"].max()
        _label = f"{_name} route, {_first.day} {_first:%b} to {_last.day} {_last:%b %Y} ({len(_rows)} questions)"
        windows[_label] = np.isin(_keys, _rows["forecast_key"].unique())
    grok_gaps = checks.paired_gaps_by_window(
        data,
        [(GROK, ref) for ref in GROK_REFERENCES] + [("o3", "kimi-k2-0905"), ("gpt-5", "kimi-k2-0905")],
        windows,
        np.random.default_rng(SEED),
    )
    _wide = grok_gaps.pivot(index="label", columns="group", values=["estimate", "low", "high"])
    _free, _paid = list(windows)
    for _pair in (f"{GROK} minus kimi-k2-0905", f"{GROK} minus qwen3-235b-a22b-thinking-2507"):
        _row = _wide.loc[_pair]
        assert cast(float, _row[("low", _paid)]) < cast(float, _row[("high", _free)]), (
            f"title says {_pair} held level across the windows"
        )
        assert cast(float, _row[("low", _free)]) < cast(float, _row[("high", _paid)]), (
            f"title says {_pair} held level across the windows"
        )
    for _pair in ("o3 minus kimi-k2-0905", "gpt-5 minus kimi-k2-0905"):
        assert cast(float, _wide.loc[_pair, ("low", _paid)]) > cast(float, _wide.loc[_pair, ("estimate", _free)]), (
            f"title says {_pair} widened"
        )
    _fig = plots.grouped_intervals(
        grok_gaps,
        title="In the paid-route weeks o3 and gpt-5 pulled ahead; grok-4-fast held level with kimi and qwen",
        xlabel="Mean score difference on shared questions (points)",
        groups=list(windows),
        caption="Bars: 90% bootstrap intervals over questions. The two route windows do not overlap in time.",
    )
    plots.save_figure(_fig, FIGURES, "grok_route_windows")


@app.cell
def _(data, pooled_table):
    _pooled = pooled_table.set_index("model")["ability"]
    _gap = _pooled[GROK + ":free"] - _pooled[GROK]
    _free = data.rows[(data.rows["model"] == GROK) & (data.rows["route"] == ability.FREE_ROUTE)]
    _in_weeks = data.rows["submitted_at"].between(_free["submitted_at"].min(), _free["submitted_at"].max())
    _questions = data.rows.loc[_in_weeks, "forecast_key"].nunique()
    mo.md(
        f"""
    grok-4-fast ran on OpenRouter's free route for two weeks, then the paid route; the previous fit put the two
    {_gap:.1f} points apart. The free route forecast {len(_free)} of the {_questions} questions in its weeks, and grok
    held level with kimi and qwen in both windows. Instead o3 and gpt-5 pulled ahead in the paid weeks by avoiding
    large misses. The free weeks held almost none, so the previous fit placed the free route near o3 and the paid route
    near kimi.
    """
    )


@app.cell
def _(data, inference):
    _rng = np.random.default_rng(SEED)
    gemini = checks.deviation_by_period(
        data,
        GEMINI,
        {"numeric and discrete": ["numeric", "discrete"], "binary and multiple choice": ["binary", "multiple_choice"]},
        _rng,
    ).assign(group=lambda f: f["group"].map(ability.PERIOD_NAMES))
    _fig = plots.grouped_intervals(
        gemini,
        title=f"{GEMINI}: the May-to-July dip is in numeric questions",
        xlabel="Score minus the mean score of all models on the question (points)",
        groups=[ability.PERIOD_NAMES[p] for p in ability.PERIOD_NAMES],
        caption="Bars: 90% bootstrap intervals over questions.",
    )
    _post = gemini[gemini["group"] == ability.PERIOD_NAMES["post_flip"]].set_index("label")
    assert cast(float, _post.loc["numeric and discrete", "high"]) < 0, "title says the dip is in numeric questions"
    assert (
        cast(float, _post.loc["binary and multiple choice", "low"])
        < 0
        < cast(float, _post.loc["binary and multiple choice", "high"])
    )
    deviations = ability.period_deviation_table(data, inference)
    plots.save_figure(_fig, FIGURES, "gemini_periods")
    return (deviations,)


@app.cell
def _(data, deviations, inference):
    _noise = ability.type_weights(data, inference).set_index("question_type").loc["numeric", "noise_sd"]
    _endpoint = np.quantile(ability.posterior_draws(inference, "endpoint_effect"), [0.05, 0.5, 0.95])
    _gem = deviations[deviations["model"] == GEMINI].set_index("period").loc["post_flip"]
    mo.md(
        f"""
    {GEMINI} lost points from 18 May to 21 July 2026 on numeric questions. In that period the bot turned each model's
    percentiles into a distribution with almost no probability past the outer ones, so outcomes just outside gemini's
    narrow ranges took the lowest score. Later its numeric scores recovered and binary misses cost it instead.

    The new fit treats grok's routes as one model plus a route term (free minus paid) of {_endpoint[1]:+.1f} points,
    90% {_endpoint[0]:+.1f} to {_endpoint[2]:+.1f}, which cannot separate route from weeks. It shrinks gemini's
    May-to-July deviation to {_gem["deviation"]:+.1f} points, because such deviations prove small across all models
    and a handful of minimum scores is small against numeric noise of about {_noise:.0f} points.
    """
    )


@app.cell
def _():
    mo.md("""
    ## The new specification against the previous one
    """)


@app.cell
def _(latest, pooled_table, table):
    _new = table.set_index("model")
    _old = pooled_table.set_index("model").loc[_new.index]
    _rows = []
    for _name, _frame in ((OLD_SPEC, _old), (NEW_SPEC, _new)):
        _rows.append(
            pd.DataFrame(
                {
                    "label": _new.index,
                    "group": _name,
                    "estimate": _frame["ability"].to_numpy(),
                    "low": _frame["ability_low_90"].to_numpy(),
                    "high": _frame["ability_high_90"].to_numpy(),
                }
            )
        )
    spec_compare = pd.concat(_rows, ignore_index=True)
    _width = (spec_compare["high"] - spec_compare["low"]).groupby(spec_compare["group"]).median()
    _range = spec_compare.groupby("group")["estimate"].agg(lambda values: values.max() - values.min())
    assert _width[NEW_SPEC] < _width[OLD_SPEC], "title says the new specification narrows the intervals"
    assert _range[NEW_SPEC] < _range[OLD_SPEC], "title says the new specification pulls the estimates together"
    _fig = plots.grouped_intervals(
        spec_compare,
        title="The new specification narrows and pulls together the estimates",
        xlabel="Ability (spot-peer points per question, vs the fitted models' mean)",
        groups=[OLD_SPEC, NEW_SPEC],
        caption="Bars: 90% posterior intervals. grok-4-fast pools both routes in the new fit and is its paid route in the old one.",
    )
    current_widths = {
        name: (frame.loc[latest, "ability_high_90"] - frame.loc[latest, "ability_low_90"]).median()
        for name, frame in (("old", _old), ("new", _new))
    }
    plots.save_figure(_fig, FIGURES, "specification_comparison")
    return (current_widths,)


@app.cell
def _(data, fit_dir, pooled_data):
    _held_out = {}
    for _spec, _data in ((ability.Spec.POOLED, pooled_data), (ability.Spec.HIERARCHICAL, data)):
        _held_out[("kfold", _spec)] = ability.table_or_load(
            fit_dir / f"kfold_{_spec}.parquet",
            lambda spec=_spec, frame=_data: checks.kfold_by_question(frame, spec=spec, folds=FOLDS, seed=SEED),
        )
        _held_out[("forward", _spec)] = ability.table_or_load(
            fit_dir / f"forward_{_spec}_095.parquet",
            lambda spec=_spec, frame=_data: checks.held_out_scores(
                frame,
                checks.questions_submitted_from(frame, FORWARD_CUTOFF),
                train=checks.questions_resolved_before(frame, FORWARD_CUTOFF),
                spec=spec,
                seed=SEED,
            ),
        )
    held_out = {
        check: checks.paired_elpd_difference(
            pd.concat([_held_out[(check, spec)] for spec in ability.Spec]),
            ability.Spec.HIERARCHICAL,
            ability.Spec.POOLED,
        )
        for check in ("kfold", "forward")
    }
    forward_hierarchical = _held_out[("forward", ability.Spec.HIERARCHICAL)]
    return forward_hierarchical, held_out


@app.cell
def _(data, inference, pooled, pooled_data):
    loo = {"old": ability.loo_by_question(pooled_data, pooled), "new": ability.loo_by_question(data, inference)}
    return (loo,)


@app.cell
def _(data, held_out, loo):
    _pointwise = np.asarray(loo["new"].elpd_i) - np.asarray(loo["old"].elpd_i)
    comparison = pd.DataFrame(
        {
            "check": [
                f"{FOLDS}-fold cross-validation",
                f"Questions from {FORWARD_CUTOFF.day} {FORWARD_CUTOFF:%b %Y}",
                "PSIS leave-one-out",
            ],
            "questions": [held_out["kfold"]["questions"], held_out["forward"]["questions"], len(data.question_keys)],
            "log score gain, new minus old": [
                held_out["kfold"]["elpd_difference"],
                held_out["forward"]["elpd_difference"],
                float(_pointwise.sum()),
            ],
            "standard error": [
                held_out["kfold"]["standard_error"],
                held_out["forward"]["standard_error"],
                float(np.sqrt(len(_pointwise)) * _pointwise.std(ddof=1)),
            ],
        }
    )
    comparison.round(1)
    return (comparison,)


@app.cell
def _(comparison, current_widths):
    _old_width, _new_width = current_widths["old"], current_widths["new"]
    _kfold, _forward, _ = comparison.itertuples(index=False)
    assert abs(_kfold[2]) < 2 * _kfold[3], "the text says cross-validation cannot separate the specifications"
    assert _forward[2] > 2 * _forward[3], "the text says the new specification predicts later questions better"
    mo.md(
        f"""
    The table gives the summed log density of held-out questions' scores. Random cross-validation
    cannot separate them ({_kfold[2]:+.1f}, standard error {_kfold[3]:.1f}). On the {_forward[1]} questions after
    {FORWARD_CUTOFF.day} {FORWARD_CUTOFF:%B %Y}, fitted on outcomes available before that cutoff, the new one leads by {_forward[2]:.0f}
    (standard error {_forward[3]:.1f}), because it places models with few earlier questions from their vendor and
    date. Leave-one-out agrees but is unreliable on a few heavy-tailed questions. The current members' 90% intervals shrink from about {_old_width:.0f} to {_new_width:.0f} points.
    """
    )


@app.cell
def _():
    mo.md("""
    ## Robustness to trend and spread assumptions
    """)


@app.cell
def _(data, fit_dir, forward_hierarchical, inference):
    if not forward_hierarchical["spec"].eq(str(ability.Spec.HIERARCHICAL)).all():
        raise ValueError("the robustness comparison needs the baseline hierarchical holdout")
    sensitivity_fits = {"baseline": inference}
    sensitivity_designs = {}
    for _, _key, _trend, _knots, _spread_scale, _type_scale in ROBUSTNESS_VARIANTS:
        sensitivity_designs[_key] = ability.hierarchy_design(data, trend=_trend, knot_quantiles=_knots)
        if _key != "baseline":
            sensitivity_fits[_key] = ability.fit_or_load(
                data,
                fit_dir / f"robustness_{_key}.netcdf",
                design=sensitivity_designs[_key],
                seed=SEED,
                spread_prior_scale=_spread_scale,
                type_spread_prior_scale=_type_scale,
            )
    return sensitivity_designs, sensitivity_fits


@app.cell
def _(data, sensitivity_fits):
    ability_tables = []
    type_spread_tables = []
    diagnostic_rows = []
    for label, _key, _, _, _, _ in ROBUSTNESS_VARIANTS:
        variant_inference = sensitivity_fits[_key]
        model_table = ability.ability_table(data, variant_inference)
        model_table["rank"] = np.arange(1, len(model_table) + 1)
        ability_tables.append(model_table.assign(variant=label))
        type_spread = ability.spread_table(variant_inference)
        type_spread_tables.append(type_spread[type_spread["spread"] == "type"].assign(variant=label))
        _variant_diagnostics = ability.fit_diagnostics(variant_inference)
        diagnostic_rows.append(
            {
                "variant": label,
                "max_r_hat": _variant_diagnostics["max_r_hat"],
                "min_ess_bulk": _variant_diagnostics["min_ess_bulk"],
                "divergences": _variant_diagnostics["divergences"],
            }
        )
    all_sensitivity = pd.concat(ability_tables, ignore_index=True)
    if not set(SCORED_CURRENT_MODELS).issubset(data.models):
        raise ValueError("the scored current-member cohort is absent from the prepared data")
    current_sensitivity = pd.concat(
        [
            all_sensitivity[all_sensitivity["variant"] == label]
            .set_index("model")
            .loc[list(SCORED_CURRENT_MODELS)]
            .reset_index()
            for label, *_ in ROBUSTNESS_VARIANTS
        ],
        ignore_index=True,
    )
    type_spread_sensitivity = pd.concat(type_spread_tables, ignore_index=True)
    sensitivity_diagnostics = pd.DataFrame.from_records(diagnostic_rows)
    robustness_tables = {
        "current_members": current_sensitivity,
        "type_spreads": type_spread_sensitivity,
    }
    all_sensitivity.to_csv(ROOT / "scratch" / "model_ability" / "robustness_all_models.csv", index=False)
    type_spread_sensitivity.to_csv(ROOT / "scratch" / "model_ability" / "robustness_type_spread.csv", index=False)
    sensitivity_diagnostics.to_csv(ROOT / "scratch" / "model_ability" / "robustness_diagnostics.csv", index=False)
    _fig = plots.ability_robustness_summary(
        current_sensitivity,
        type_spread_sensitivity,
        title="Current-member ability and type-spread sensitivity",
    )
    plots.save_figure(_fig, FIGURES, "ability_robustness")
    current_sensitivity[["variant", "model", "rank", "ability", "ability_low_90", "ability_high_90"]].round(1)
    return (
        current_sensitivity,
        robustness_tables,
        sensitivity_diagnostics,
        type_spread_sensitivity,
    )


@app.cell
def _(sensitivity_diagnostics):
    sensitivity_diagnostics.round(3)


@app.cell
def _(data, fit_dir, forward_hierarchical, sensitivity_designs):
    _test = checks.questions_submitted_from(data, FORWARD_CUTOFF)
    _baseline = forward_hierarchical.assign(spec="Baseline four-knot spline")
    trend_score_rows = [
        {
            "variant": "Baseline four-knot spline",
            "questions": len(_baseline),
            "log score difference": 0.0,
            "standard error": 0.0,
        }
    ]
    for _label, _key in (
        ("Linear trend", "linear"),
        ("Quadratic trend", "quadratic"),
        ("Reduced-knot spline", "reduced_knots"),
    ):
        _scores = ability.table_or_load(
            fit_dir / f"robustness_forward_20261001_{_key}.parquet",
            lambda design=sensitivity_designs[_key]: checks.held_out_scores(
                data,
                _test,
                train=checks.questions_resolved_before(data, FORWARD_CUTOFF),
                spec=ability.Spec.HIERARCHICAL,
                design=design,
                seed=SEED,
            ),
        )
        if not np.array_equal(_scores["question_key"].to_numpy(), _baseline["question_key"].to_numpy()):
            raise ValueError(f"{_label} and the baseline scored different held-out questions")
        _comparison = checks.paired_elpd_difference(
            pd.concat([_scores.assign(spec=_label), _baseline], ignore_index=True), _label, "Baseline four-knot spline"
        )
        trend_score_rows.append(
            {
                "variant": _label,
                "questions": _comparison["questions"],
                "log score difference": _comparison["elpd_difference"],
                "standard error": _comparison["standard_error"],
            }
        )
    trend_time_scores = pd.DataFrame.from_records(trend_score_rows)
    trend_time_scores.to_csv(ROOT / "scratch" / "model_ability" / "robustness_time_scores_20261001.csv", index=False)
    trend_time_scores.round(1)
    return (trend_time_scores,)


@app.cell
def _(data, fit_dir, pooled_data, trend_time_scores):
    if trend_time_scores.empty:
        raise ValueError("the earlier cutoff comparison requires the trend holdouts")
    _october_scores = {}
    for _spec, _frame in ((ability.Spec.POOLED, pooled_data), (ability.Spec.HIERARCHICAL, data)):
        _october_scores[_spec] = ability.table_or_load(
            fit_dir / f"forward_{_spec}_095.parquet",
            lambda spec=_spec, frame=_frame: checks.held_out_scores(
                frame,
                checks.questions_submitted_from(frame, FORWARD_CUTOFF),
                train=checks.questions_resolved_before(frame, FORWARD_CUTOFF),
                spec=spec,
                seed=SEED,
            ),
        )
    _october = checks.paired_elpd_difference(
        pd.concat([_october_scores[spec] for spec in ability.Spec]), ability.Spec.HIERARCHICAL, ability.Spec.POOLED
    )
    _early_scores = {}
    for _spec, _frame in ((ability.Spec.POOLED, pooled_data), (ability.Spec.HIERARCHICAL, data)):
        _early_scores[_spec] = ability.table_or_load(
            fit_dir / f"forward_20260801_{_spec}_095.parquet",
            lambda spec=_spec, frame=_frame: checks.held_out_scores(
                frame,
                checks.questions_submitted_from(frame, EARLIER_FORWARD_CUTOFF),
                train=checks.questions_resolved_before(frame, EARLIER_FORWARD_CUTOFF),
                spec=spec,
                seed=SEED,
            ),
        )
    _early = checks.paired_elpd_difference(
        pd.concat([_early_scores[spec] for spec in ability.Spec]), ability.Spec.HIERARCHICAL, ability.Spec.POOLED
    )
    time_score_sensitivity = pd.DataFrame.from_records(
        [
            {
                "cutoff": f"{FORWARD_CUTOFF:%Y-%m-%d}",
                "questions": _october["questions"],
                "hierarchical minus pooled": _october["elpd_difference"],
                "standard error": _october["standard_error"],
            },
            {
                "cutoff": f"{EARLIER_FORWARD_CUTOFF:%Y-%m-%d}",
                "questions": _early["questions"],
                "hierarchical minus pooled": _early["elpd_difference"],
                "standard error": _early["standard_error"],
            },
        ]
    )
    time_score_sensitivity.to_csv(
        ROOT / "scratch" / "model_ability" / "robustness_hierarchy_vs_pooled.csv", index=False
    )
    time_score_sensitivity.round(1)
    return (time_score_sensitivity,)


@app.cell
def _(data, robustness_tables, time_score_sensitivity, trend_time_scores):
    _october = time_score_sensitivity.iloc[0]
    _august = time_score_sensitivity.iloc[1]
    _trend_summary = "; ".join(
        f"{row['variant']}: {row['log score difference']:+.1f} (SE {row['standard error']:.1f})"
        for _, row in trend_time_scores.iloc[1:].iterrows()
    )
    _current = robustness_tables["current_members"]
    _baseline = _current[_current["variant"] == "Baseline four-knot spline"].set_index("model")
    _alternatives = _current[_current["variant"] != "Baseline four-knot spline"]
    _largest_shift = (
        _alternatives.assign(shift=lambda frame: (frame["ability"] - frame["model"].map(_baseline["ability"])).abs())
        .sort_values("shift", ascending=False)
        .iloc[0]
    )
    _type = robustness_tables["type_spreads"].set_index("variant")
    _baseline_type = _type.loc["Baseline four-knot spline"]
    _wide_type = _type.loc["Wider type spread prior"]
    mo.md(
        f"""
    Across all {len(data.scores):,} scored forecasts on {len(data.question_keys):,} questions, the same scored current members
    remain in the cohort: {", ".join(SCORED_CURRENT_MODELS)}. Across the trend and spread alternatives, the largest
    current-member mean shift is {_largest_shift["shift"]:.1f} points for {_largest_shift["model"]} under
    {_largest_shift["variant"]}; trend time-score changes versus baseline are {_trend_summary}. The hierarchical fit's
    time-score lead over pooled is {_october["hierarchical minus pooled"]:+.1f} (SE {_october["standard error"]:.1f})
    on {_october["questions"]} questions after 1 October and {_august["hierarchical minus pooled"]:+.1f}
    (SE {_august["standard error"]:.1f}) on {_august["questions"]} after 1 August; these windows overlap. Across-type
    spread changes from {_baseline_type["posterior_median"]:.1f} (90% {_baseline_type["posterior_low_90"]:.1f} to
    {_baseline_type["posterior_high_90"]:.1f}) under the baseline prior to {_wide_type["posterior_median"]:.1f}
    (90% {_wide_type["posterior_low_90"]:.1f} to {_wide_type["posterior_high_90"]:.1f}) under the wider type prior.
    Full model variants and diagnostics are in
    `scratch/model_ability/REVISION_NOTES.md` and `scratch/model_ability/robustness_all_models.csv`.
    """
    )


@app.cell
def _():
    mo.md("""
    ## Checks
    """)


@app.cell
def _(data, fit_dir, inference):
    _truth = checks.hierarchy_truth_from_fit(inference)
    recovery = ability.table_or_load(
        fit_dir / "hierarchy_recovery.parquet",
        lambda: checks.hierarchy_recovery_replications(data, _truth, replications=RECOVERY_REPLICATIONS, seed=SEED),
    )
    _coverage = recovery["covered"].mean()
    _fig = plots.recovery_scatter(
        recovery,
        title=f"Fitted Gaussian model: 90% intervals cover the simulated truth {_coverage:.0%} of the time",
    )
    plots.save_figure(_fig, FIGURES, "recovery")
    return (recovery,)


@app.cell
def _(data, fit_dir):
    _rng = np.random.default_rng(200)
    _truth = checks.calibration_truth(
        sharpness=_rng.uniform(0.6, 1.6, len(data.models)),
        noise_sd=_rng.uniform(0.2, 1.0, len(data.models)),
        rng=_rng,
    )
    skewed_recovery = ability.table_or_load(
        fit_dir / "hierarchical_calibration_recovery.parquet",
        lambda: checks.calibration_recovery_replications(
            data, _truth, replications=RECOVERY_REPLICATIONS, seed=300, spec=ability.Spec.HIERARCHICAL
        ),
    )
    mo.md(
        f"Hierarchical fit on simulated binary forecasts: 90% intervals cover {skewed_recovery['covered'].mean():.0%} of the true abilities across {RECOVERY_REPLICATIONS} replications."
    )
    return (skewed_recovery,)


@app.cell
def _(inference):
    _spreads = ability.spread_table(inference)
    _rows = []
    for _group, _prefix in (("prior", "prior"), ("posterior", "posterior")):
        _rows.append(
            pd.DataFrame(
                {
                    "label": _spreads["spread"].map(
                        {
                            "vendor": "between vendors",
                            "model": "between models",
                            "type": "across question types",
                            "period": "across periods",
                        }
                    ),
                    "group": _group,
                    "estimate": _spreads[f"{_prefix}_median"],
                    "low": _spreads[f"{_prefix}_low_90"],
                    "high": _spreads[f"{_prefix}_high_90"],
                }
            )
        )
    _fig = plots.grouped_intervals(
        pd.concat(_rows, ignore_index=True),
        title="Learned spreads against their half-normal priors",
        xlabel="Spread (points)",
        groups=["prior", "posterior"],
        caption="Dots: medians. Bars: 90% intervals.",
        reference=None,
    )
    plots.save_figure(_fig, FIGURES, "spreads")


@app.cell
def _(inference, recovery):
    _tier = np.quantile(ability.posterior_draws(inference, "tier_effect"), [0.05, 0.5, 0.95])
    _coverage = recovery["covered"].mean()
    mo.md(
        f"""
    In the fitted Gaussian simulation on the real pattern of who forecast what, 90% intervals cover the true ability
    {_coverage:.0%} of the time. Small or fast models score {abs(_tier[1]):.0f} points
    below flagships (90% {_tier[0]:+.0f} to {_tier[2]:+.0f}).
    """
    )


@app.cell
def _(data):
    _secondary = sorted(model for model in data.models if MODEL_RELEASES[model].source != OPENROUTER_LISTING)
    mo.md(
        f"""
    ## What would help

    Replaying older models on archived questions resolved after their training cutoffs would link eras directly, but
    the paid calls are hard to justify for a ranking that does not change the roster.

    Metaculus holds question-level scores for the bots it runs on many LLMs; outside teams see only summed
    tournament scores. This model applied to those scores would place far more LLMs on one scale. The code is `metaculus_bot/performance_analysis/model_ability.py`.

    ## Limitations

    - Ability is a model's own forecast scored alone, not its contribution to the published aggregate.
    - {len(_secondary)} release dates come from secondary sources ({", ".join(_secondary)}); the rest are OpenRouter
      listing dates.
    """
    )


if __name__ == "__main__":
    app.run()
