import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import json

    import marimo as mo
    import numpy as np
    import pandas as pd

    from metaculus_bot.performance_analysis import eras
    from metaculus_bot.performance_analysis import model_ability as ability
    from metaculus_bot.performance_analysis import model_ability_checks as checks
    from metaculus_bot.performance_analysis import model_ability_plots as plots

    ROOT = mo.notebook_dir().parent
    INDEX_DIR = ROOT / "backtests" / "trace_index"
    FIT_ROOT = ROOT / "scratch" / "model_ability" / "fits"
    BRIDGE_MODEL = "gemini-3.1-pro-preview"
    GEMINI_PRO = "gemini-3-pro-preview"
    GEMINI_FLASH = "gemini-3-flash-preview"
    MIN_DIRECT_SHARED = 100
    MIN_REFERENCE_SHARED = 30
    ERA_NAMES = {eras.PRE_FLIP: "pre-flip", eras.POST_FLIP: "post-flip", eras.TRIPLE_ERA: "triple"}
    plots.use_style()


@app.cell
def _():
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text())
    fit_dir = FIT_ROOT / manifest["built_at"].replace(":", "")
    for _name in ("main.nc", "split_by_era.nc"):
        assert (fit_dir / _name).exists(), (
            f"{_name} missing: run notebooks/model_ability.py first; this review never refits"
        )
    member_rows = ability.load_member_rows(INDEX_DIR)
    data = ability.prepare_ability_data(member_rows)
    inference = ability.fit_or_load(data, fit_dir / "main.nc")
    diagnostics = ability.fit_diagnostics(inference)
    table = ability.ability_table(data, inference)
    split_data = ability.prepare_ability_data(ability.split_model_by_era(member_rows, BRIDGE_MODEL))
    split_inference = ability.fit_or_load(split_data, fit_dir / "split_by_era.nc")
    ability.fit_diagnostics(split_inference)
    latest = table.loc[table["last_submitted"] == table["last_submitted"].max(), "model"].tolist()
    pooled_gemini_gap = ability.pairwise_table(data, inference, [(BRIDGE_MODEL, GEMINI_PRO)]).iloc[0]
    return (
        data,
        diagnostics,
        inference,
        latest,
        manifest,
        member_rows,
        pooled_gemini_gap,
        split_data,
        split_inference,
        table,
    )


@app.cell
def _(data, diagnostics, latest, manifest):
    mo.md(
        f"""
    # Model ability on one scale: review

    **Question.** Where does each past and present ensemble member stand on one scale, which comparisons are firm,
    and what should change in the specification?

    **Data.** Trace index built {manifest["built_at"][:10]}: {len(data.scores):,} member forecasts on
    {len(data.question_keys):,} resolved Metaculus questions, {len(data.models)} models, all rows. Eras: pre-flip
    before {eras.WIDENING_FLIP_MERGED_AT:%Y-%m-%d}, post-flip to {eras.B4E9DF0_MERGED_AT:%Y-%m-%d}, triple after.

    **Status.** Reloads the committed fit (sampler clean: {diagnostics["divergences"]} divergences, largest R-hat
    {diagnostics["max_r_hat"]:.3f}); nothing is refitted. Latest members in the data: {", ".join(latest)}. Too few rows to
    place: {", ".join(data.sparse_models)}.

    **Model.** score = question offset + ability + normal noise (scale per question type times per model). Ability
    is in own-score points per question against the mean fitted model.
    """
    )
    return


@app.cell
def _(latest, table):
    plots.ability_forest(
        table,
        title="Ability of every placeable ensemble member, points per question",
        highlight=latest,
        era_names=ERA_NAMES,
    )
    return


@app.cell
def _(data, latest, table):
    _current = table[table["model"].isin(latest)]
    _width = (_current["ability_high_90"] - _current["ability_low_90"]).median()
    _shared = pd.DataFrame(ability.shared_question_counts(data), index=data.models, columns=data.models)
    _bridge = int(_shared.loc[latest, [model for model in data.models if model not in latest]].to_numpy().max())
    mo.md(
        f"""
    - Latest members: {", ".join(f"{row.model} {row.ability:+.1f}" for row in _current.itertuples())}; their 90%
      intervals are a median {_width:.0f} points wide, wider than some models with fewer rows, because none
      of them shares more than {_bridge} questions with any older model.
    - Positions across eras rest on chains of shared questions and on bridge models staying stable, which
      Figure 3 calls into question.
    """
    )
    return


@app.cell
def _(data, inference, latest, table):
    _recent = table.loc[table["eras"].str.contains(f"{eras.POST_FLIP}|{eras.TRIPLE_ERA}"), "model"].tolist()
    _pairs = ability.pairwise_table(data, inference, ability.all_pairs(_recent))
    _keep = (_pairs["shared_questions"] >= MIN_DIRECT_SHARED) | (
        _pairs["model_a"].isin(latest) & _pairs["model_b"].isin(latest)
    )
    direct = (
        ability.orient_better_first(_pairs[_keep])
        .sort_values("difference", ascending=False)
        .assign(
            label=lambda f: f["model_a"] + " minus " + f["model_b"] + " (" + f["shared_questions"].astype(str) + ")"
        )
    )
    plots.difference_forest(direct, title="Models that served together: pairwise ability gaps")
    return (direct,)


@app.cell
def _(data, direct, inference, latest):
    _firm = direct[direct["difference_low_90"] > 0]
    _every = ability.pairwise_table(data, inference, ability.all_pairs(data.models))
    _every_direct = _every[_every["shared_questions"] >= MIN_DIRECT_SHARED]
    _every_firm = (_every_direct["difference_low_90"] > 0) | (_every_direct["difference_high_90"] < 0)
    _latest_pairs = direct[direct["model_a"].isin(latest) & direct["model_b"].isin(latest)]
    assert (_latest_pairs["difference_low_90"] < 0).all()
    mo.md(
        f"""
    Pairs of models that served after the flip and shared at least {MIN_DIRECT_SHARED} questions in any era
    (count in brackets), plus the latest members. {len(_firm)} of {len(direct)} have a 90% interval above zero:
    {"; ".join(_firm["model_a"] + " over " + _firm["model_b"])}. None of the latest members' pairs is settled.
    Over all eras, {_every_firm.sum()} of {len(_every_direct)} such pairs are settled, most of them pre-flip.
    """
    )
    return


@app.cell
def _(data, inference, split_data, split_inference):
    halves = [model for model in split_data.models if model.startswith(BRIDGE_MODEL + "@")]

    def _plain(model: str) -> str:
        base, _, era = model.partition("@")
        return f"{base} ({ERA_NAMES[era]})" if era else base

    _drift = ability.pairwise_table(split_data, split_inference, ability.all_pairs(halves))
    _routes = ability.pairwise_table(
        data, inference, [(model.removesuffix(":free"), model) for model in data.models if model.endswith(":free")]
    )
    same_model = (
        ability.orient_better_first(pd.concat([_drift, _routes], ignore_index=True))
        .sort_values("difference", ascending=False)
        .assign(label=lambda f: f["model_a"].map(_plain) + " minus " + f["model_b"].map(_plain))
    )
    plots.difference_forest(same_model, title="One model in two periods or on two routes: gaps that should be zero")
    return halves, same_model


@app.cell
def _(direct, same_model):
    _largest = same_model.iloc[0]
    _typical = direct["difference"].median()
    assert _largest["difference"] > _typical
    mo.md(
        f"""
    The largest same-model gap is {_largest.difference:.1f} points (90% {_largest.difference_low_90:+.1f} to
    {_largest.difference_high_90:+.1f}; {_largest.label}), against a median gap of {_typical:.1f} between
    different models in Figure 2. Every same-model interval reaches zero, so drift is likely but not settled. The
    intervals assume one fixed ability per model and leave drift out, so cross-era ranks are weaker than they look.
    """
    )
    return


@app.cell
def _(data, member_rows):
    _forecasts = pd.read_parquet(
        INDEX_DIR / "forecasts.parquet", columns=["forecast_key", "tournament", "member_models"]
    )
    _flash = member_rows[member_rows["model"] == GEMINI_FLASH].merge(
        _forecasts, on="forecast_key", validate="one_to_one"
    )
    _rosters = (
        _flash.assign(roster=_flash["member_models"].map(lambda models: ", ".join(sorted(models))))
        .groupby(["tournament", "roster"])
        .agg(questions=("forecast_key", "size"), first=("submitted_at", "min"), last=("submitted_at", "max"))
        .reset_index()
    )
    _rosters["first"] = _rosters["first"].dt.strftime("%Y-%m-%d")
    _rosters["last"] = _rosters["last"].dt.strftime("%Y-%m-%d")
    _sizes = sorted({len(models) for models in _flash["member_models"]})
    _fitted_keys = data.rows.loc[data.rows["model"] == GEMINI_FLASH, "forecast_key"]
    _dropped = _flash[~_flash["forecast_key"].isin(_fitted_keys)]
    assert _dropped["question_id"].astype(str).isin(ability.EXCLUDED_QIDS).all()
    mo.vstack(
        [
            mo.md(
                f"""
    ## Was {GEMINI_FLASH} ever a forecaster?

    Yes. Commit 56f88bd3 (2026-01-07) added it to `FORECASTER_LLMS` and 096b388a (2026-02-14) removed it. All
    {len(_flash)} rows are parsed from published tournament comments, in rosters of
    {" or ".join(map(str, _sizes))} members; {len(_dropped)} falls in an exclusion cohort. No data-loading change is needed; `docs/roster_history.md`
    starts in September 2026, which is why it looked unfamiliar.
    """
            ),
            _rosters.set_index("tournament"),
        ]
    )
    return


@app.cell
def _(halves, pooled_gemini_gap, split_data, split_inference):
    _shared = pd.DataFrame(
        ability.shared_question_counts(split_data), index=split_data.models, columns=split_data.models
    )
    _pre_half = f"{BRIDGE_MODEL}@{eras.PRE_FLIP}"
    assert _shared.loc[GEMINI_PRO, halves].sum() == 0
    _references = [
        model
        for model in split_data.models
        if not model.startswith("gemini")
        and (_shared.loc[[GEMINI_PRO, _pre_half], model] >= MIN_REFERENCE_SHARED).all()
    ]
    _entrants = [GEMINI_PRO, *halves]
    _pairs = [(entrant, ref) for entrant in _entrants for ref in _references if _shared.loc[entrant, ref] > 0]
    _raw = checks.paired_mean_differences(split_data, _pairs, np.random.default_rng(0))
    _raw["cell"] = _raw.apply(
        lambda r: f"{r.raw_difference:+.1f} [{r.raw_low_90:+.1f}, {r.raw_high_90:+.1f}] n={r.shared_questions}", axis=1
    )
    _split_table = ability.ability_table(split_data, split_inference).set_index("model")
    _rows = split_data.rows
    gemini_table = (
        _raw.pivot(index="model_a", columns="model_b", values="cell")
        .reindex(_entrants)
        .fillna("never met")
        .assign(
            **{
                "fitted ability, era-split fit": _split_table.loc[_entrants, "ability"].map("{:+.1f}".format),
                "multiple-choice rows": [
                    f"{(_rows.loc[_rows['model'] == entrant, 'question_type'] == 'multiple_choice').mean():.0%}"
                    for entrant in _entrants
                ],
            }
        )
        .rename(index=lambda model: model.replace("@", " ").replace(eras.TRIPLE_ERA, "triple").replace("_", "-"))
        .rename_axis(index="Gemini entrant minus", columns=None)
    )
    _split_gap = ability.pairwise_table(split_data, split_inference, [(_pre_half, GEMINI_PRO)]).iloc[0]
    assert _split_gap["difference"] > pooled_gemini_gap["difference"]
    assert _split_gap["difference_low_90"] < 0 < pooled_gemini_gap["difference_high_90"]
    mo.vstack(
        [
            mo.md(
                f"""
    ## Is {BRIDGE_MODEL} really worse than {GEMINI_PRO}?

    Not shown by these data, in either direction. The two never forecast the same question. Pooled over its eras,
    {BRIDGE_MODEL} sits {pooled_gemini_gap.difference:+.1f} points from {GEMINI_PRO} (90%
    {pooled_gemini_gap.difference_low_90:+.1f} to {pooled_gemini_gap.difference_high_90:+.1f}); its pre-flip rows
    alone sit {_split_gap.difference:+.1f} ({_split_gap.difference_low_90:+.1f} to
    {_split_gap.difference_high_90:+.1f}). The pooled deficit comes from its later eras. Table: raw mean score of each Gemini entrant minus a shared
    co-member on their common questions, with 90% bootstrap intervals.
    """
            ),
            gemini_table,
        ]
    )
    return


@app.cell
def _(data, inference, table):
    _weights = ability.type_weights(data, inference).set_index("question_type")
    _noise = ", ".join(f"{t.replace('_', ' ')} {sd:.0f}" for t, sd in _weights["noise_sd"].items())
    _kappa = table["scale_multiplier"]
    priors = pd.DataFrame(
        {
            "parameter": ["question offset", "ability", "noise scale per type", "noise multiplier per model (log)"],
            "prior as coded": [
                "flat (improper), integrated out",
                f"zero-sum normal, sd {ability.ABILITY_PRIOR_SD:.0f}",
                f"half-normal, sd {ability.TYPE_SCALE_PRIOR_SD:.0f}",
                f"zero-sum normal, sd {ability.LOG_KAPPA_PRIOR_SD}",
            ],
            "posterior": [
                "not sampled",
                f"sd of model means {table['ability'].std():.1f}",
                _noise,
                f"multipliers {_kappa.min():.2f} to {_kappa.max():.2f}",
            ],
        }
    )
    mo.vstack(
        [
            mo.md(
                f"""
    ## Specification and priors

    Only the question offset is flat. The ability prior is proper but wide: its sd is
    {ability.ABILITY_PRIOR_SD / table["ability"].std():.1f} times the spread of the fitted abilities, so it barely
    shrinks thin models.
    """
            ),
            priors.set_index("parameter"),
        ]
    )
    return


@app.cell
def _():
    mo.md(
        r"""
    **Proposals, by expected value** (none implemented):

    | # | Change | Why |
    |---|---|---|
    | 1 | Model-by-era deviation, normal with a learned sd (half-normal, sd 5) | Figure 3's drift becomes part of the intervals; removes bridge bias |
    | 2 | Replay current members on archived questions older models forecast, after their training cutoff (paid backtest) | Direct links replace the thin chains behind the latest members' wide intervals |
    | 3 | Hierarchical ability: normal(0, tau), tau half-normal sd 10 | Pulls thin models toward the field |
    | 4 | Small model-by-type deviation | Multiple choice carries most of the weight; separates type skill from ability |
    | 5 | Student-t noise, as a sensitivity fit only | Fits the peaked, heavy-tailed residuals, but discounts confident misses (the estimand) |
    | 6 | Informative noise priors | Thousands of rows already pin the scales |
    | 7 | Keep the question offset flat | A proper prior would let which questions a model saw leak into its ability |

    Explicit paired differences add nothing: the integrated offset already compares models within each question.

    **Bias risks.** Members dropped at the deadline or unparsed are treated as missing at random. Pipeline changes
    interact with models (Figure 3). Type mix differs by model (table above). Models stay in the roster after good
    runs and leave after bad ones. Binary rows share one clamp; numeric rows keep their era's scoring.

    ## Limitations

    - The proposals' effects are predicted, not fitted.
    - Ability is a member's own score, not its contribution to the published aggregate.
    """
    )
    return


if __name__ == "__main__":
    app.run()
