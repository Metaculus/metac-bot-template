"""Figures for the model-ability notebooks: one function per figure, dark theme, colors fixed per vendor.

The palette is the visualization skill's dark theme (colorblind-checked); `save_figure` writes SVG and PNG for posting.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from matplotlib.transforms import Bbox

BACKGROUND = "#15171c"
INK = "#e8eaee"
MUTED_INK = "#9aa1ac"
GRID = "#2a2e36"
CONTEXT_GRAY = "#5c626d"
HIGHLIGHT_BAND = "#232730"
PALETTE = ("#3068c8", "#30a272", "#ab8cee", "#c9832a", "#b9478a")
VENDOR_COLORS: dict[str, str] = {
    "OpenAI": PALETTE[1],
    "Anthropic": PALETTE[3],
    "Google": PALETTE[0],
    "xAI": PALETTE[2],
    "Open-weight": PALETTE[4],
}
FOCUS_COLOR = PALETTE[0]
MISS_COLOR = PALETTE[4]
STYLE = {
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "savefig.facecolor": BACKGROUND,
    "savefig.edgecolor": BACKGROUND,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.edgecolor": MUTED_INK,
    "xtick.color": MUTED_INK,
    "ytick.color": MUTED_INK,
    "grid.color": GRID,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "font.size": 10,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
}
INTERVAL_NOTE = "Thick bar: 80% posterior interval; middle: 90%; thin: 95%."
INTERVAL_WIDTHS = {80: 5.0, 90: 2.6, 95: 1.0}
FIGURE_FORMATS = ("svg", "png")


def use_style() -> None:
    plt.style.use(STYLE)


def save_figure(fig: Figure, directory: Path, name: str) -> Figure:
    """Write the figure as `<name>.svg` and `<name>.png` in `directory`, on the dark background; return it."""
    directory.mkdir(parents=True, exist_ok=True)
    for extension in FIGURE_FORMATS:
        fig.savefig(directory / f"{name}.{extension}")
    return fig


def _stacked_intervals(ax: Axes, positions: np.ndarray, frame: pd.DataFrame, *, prefix: str, colors: list[str]) -> None:
    """80%, 90% and 95% intervals drawn as nested bars of decreasing thickness."""
    for level, width in sorted(INTERVAL_WIDTHS.items(), reverse=True):
        alpha = 1.0 if level == 80 else 0.75
        ax.hlines(
            positions,
            frame[f"{prefix}_low_{level}"],
            frame[f"{prefix}_high_{level}"],
            color=colors,
            lw=width,
            alpha=alpha,
        )


def _horizontal_grid(ax: Axes) -> None:
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)


def _caption(fig: Figure, text: str) -> None:
    fig.text(0.01, 0.005, text, color=MUTED_INK, fontsize=9, ha="left", va="bottom", wrap=True)


def _vendor_legend(ax: Axes, vendors: list[str], *, below: float = -0.07) -> None:
    handles = [Line2D([], [], marker="o", ls="", color=VENDOR_COLORS[vendor], label=vendor) for vendor in vendors]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, below), ncol=len(handles))


def ability_forest(
    table: pd.DataFrame,
    *,
    title: str,
    highlight: Sequence[str] = (),
    era_names: Mapping[str, str] | None = None,
) -> Figure:
    """Every model's ability with stacked 80%, 90% and 95% intervals, best at the top, colored by vendor.

    `highlight` models get a shaded row and a bold label; `era_names` adds each model's periods to its label.
    """
    ordered = table.sort_values("ability")
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(ordered) + 1.6))
    positions = np.arange(len(ordered))
    colors = [VENDOR_COLORS[v] for v in ordered["vendor"]]
    _stacked_intervals(ax, positions, ordered, prefix="ability", colors=colors)
    ax.scatter(ordered["ability"], positions, color=INK, edgecolors=colors, zorder=3, s=20)
    ax.axvline(0, color=MUTED_INK, lw=0.8, ls="--")
    labels = [f"{model}  (n={rows})" for model, rows in zip(ordered["model"], ordered["rows"], strict=True)]
    if era_names is not None:
        eras = [
            ", ".join(name for era, name in era_names.items() if era in cell.split(", ")) for cell in ordered["eras"]
        ]
        labels = [f"{label}; {era}" for label, era in zip(labels, eras, strict=True)]
    ax.set_yticks(positions, labels)
    highlighted = ordered["model"].isin(highlight).to_numpy()
    for position in positions[highlighted]:
        ax.axhspan(position - 0.45, position + 0.45, color=HIGHLIGHT_BAND, zorder=0)
    for tick, bold in zip(ax.get_yticklabels(), highlighted, strict=True):
        tick.set_fontweight("bold" if bold else "normal")
    ax.set_xlabel("Ability: spot-peer points per question, relative to the mean fitted model")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    _horizontal_grid(ax)
    _vendor_legend(ax, [v for v in VENDOR_COLORS if v in set(ordered["vendor"])])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    note = " Shaded, bold rows: the current members." if len(highlight) else ""
    _caption(fig, INTERVAL_NOTE + " n is the number of scored forecasts." + note)
    return fig


def difference_forest(pairs: pd.DataFrame, *, title: str, label_column: str = "label") -> Figure:
    """Posterior differences (a minus b) with intervals, a line at zero, and P(a better) beside each row."""
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(pairs) + 1.4))
    positions = np.arange(len(pairs))[::-1]
    ax.hlines(positions, pairs["difference_low_95"], pairs["difference_high_95"], color=MUTED_INK, lw=1)
    ax.hlines(positions, pairs["difference_low_90"], pairs["difference_high_90"], color=FOCUS_COLOR, lw=3.5)
    ax.scatter(pairs["difference"], positions, color=FOCUS_COLOR, zorder=3, s=22)
    ax.axvline(0, color=MUTED_INK, lw=0.8, ls="--")
    ax.set_yticks(positions, pairs[label_column])
    right = ax.get_xlim()[1]
    for position, probability in zip(positions, pairs["prob_a_better"], strict=True):
        ax.text(right, position, f" P={probability:.2f}", va="center", fontsize=9, color=MUTED_INK)
    ax.set_xlabel("Difference in spot-peer points per question (first minus second)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    _horizontal_grid(ax)
    fig.tight_layout(rect=(0, 0.04, 0.95, 1))
    _caption(fig, INTERVAL_NOTE + " P is the posterior probability that the first model scores higher.")
    return fig


def probability_heatmap(matrix: pd.DataFrame, *, title: str) -> Figure:
    """P(row model scores higher than column model on the same question)."""
    fig, ax = plt.subplots(figsize=(1.0 * len(matrix) + 2.5, 0.8 * len(matrix) + 1.5))
    values = matrix.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(values, np.nan)
    colormap = plt.get_cmap("RdBu").with_extremes(bad=BACKGROUND)
    image = ax.imshow(np.ma.masked_invalid(values), cmap=colormap, vmin=0, vmax=1)
    ax.set_xticks(range(len(matrix)), matrix.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.grid(visible=False)
    for (row, column), value in np.ndenumerate(values):
        if row != column:
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if abs(value - 0.5) > 0.3 else "#1d2026",
            )
    fig.colorbar(image, ax=ax, label="P(row scores higher than column)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def linking_graph(table: pd.DataFrame, links: pd.DataFrame, *, title: str) -> Figure:
    """Models placed by when they forecast (x) and vendor (y); lines join models that shared questions."""
    vendors = [v for v in VENDOR_COLORS if v in set(table["vendor"])]
    midpoint = table["first_submitted"] + (table["last_submitted"] - table["first_submitted"]) / 2
    xs = mdates.date2num(pd.to_datetime(midpoint).dt.to_pydatetime())
    ys = _lane_positions(table, vendors)
    position = {model: (x, y) for model, x, y in zip(table["model"], xs, ys, strict=True)}
    fig, ax = plt.subplots(figsize=(12, 6.5))
    direct = links[links["shared_questions"] > 0]
    widest = float(direct["shared_questions"].max())
    for row in direct.itertuples(index=False):
        (xa, ya), (xb, yb) = position[str(row.model_a)], position[str(row.model_b)]
        width = 0.4 + 3.6 * float(row.shared_questions) / widest  # pyright: ignore[reportArgumentType]
        ax.plot([xa, xb], [ya, yb], color=CONTEXT_GRAY, lw=width, alpha=0.6, zorder=1)
    label_below = (table.sort_values("first_submitted").groupby("vendor").cumcount() % 2 == 1).loc[table.index]
    for model, vendor, x, y, below in zip(table["model"], table["vendor"], xs, ys, label_below, strict=True):
        ax.scatter(x, y, color=VENDOR_COLORS[vendor], s=40, zorder=3)
        ax.annotate(str(model), (x, y), xytext=(4, -11 if below else 4), textcoords="offset points", fontsize=8)
    ax.xaxis_date()
    ax.set_yticks(range(len(vendors)), vendors)
    ax.set_xlabel("Midpoint of the model's time in the ensemble")
    ax.set_title(title)
    ax.grid(visible=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _caption(fig, "Line width is proportional to the number of questions two models both forecast.")
    return fig


def _lane_positions(table: pd.DataFrame, vendors: list[str]) -> np.ndarray:
    """One horizontal lane per vendor, with models in a lane staggered so their labels do not collide."""
    lane = table["vendor"].map({v: i for i, v in enumerate(vendors)}).to_numpy(dtype=float)
    return lane + (table.groupby("vendor").cumcount() % 3).to_numpy(dtype=float) * 0.22 - 0.22


def width_versus_link(pairs: pd.DataFrame, *, title: str) -> Figure:
    """Posterior sd of each pairwise difference against the questions on its weakest link, by chain length."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for hops, group in pairs.groupby("hops"):
        label = "1 hop" if hops == 1 else f"{hops} hops"
        ax.scatter(group["weakest_link_questions"], group["difference_sd"], s=14, label=label, alpha=0.45)
    ax.set_xscale("log")
    ticks = [20, 50, 100, 200, 400]
    ax.set_xticks(ticks, [str(tick) for tick in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Questions on the chain's weakest link (log scale)")
    ax.set_ylabel("Posterior sd of the difference (points)")
    ax.legend(title="Shortest chain", loc="upper right")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def model_versus_raw(compare: pd.DataFrame, *, title: str) -> Figure:
    """Fitted difference against the raw paired mean on shared questions, both with 90% intervals."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.errorbar(
        compare["raw_difference"],
        compare["difference"],
        xerr=[compare["raw_difference"] - compare["raw_low_90"], compare["raw_high_90"] - compare["raw_difference"]],
        yerr=[
            compare["difference"] - compare["difference_low_90"],
            compare["difference_high_90"] - compare["difference"],
        ],
        fmt="o",
        ms=4,
        color=FOCUS_COLOR,
        ecolor=CONTEXT_GRAY,
        elinewidth=0.7,
        alpha=0.6,
    )
    limit = 1.1 * float(np.abs(compare[["raw_difference", "difference"]]).max().max()) + 5
    ax.plot([-limit, limit], [-limit, limit], color=MUTED_INK, lw=0.8, ls="--")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("Raw mean difference on shared questions (points; 90% bootstrap interval)")
    ax.set_ylabel("Fitted ability difference (points; 90% posterior interval)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def recovery_scatter(replications: pd.DataFrame, *, title: str) -> Figure:
    """Estimated against true ability across simulation replicates, with the identity line."""
    fig, ax = plt.subplots(figsize=(7, 6))
    covered = replications["covered"]
    ax.scatter(
        replications.loc[covered, "true_ability"],
        replications.loc[covered, "estimate"],
        s=10,
        alpha=0.5,
        color=FOCUS_COLOR,
        label="90% interval covers the truth",
    )
    ax.scatter(
        replications.loc[~covered, "true_ability"],
        replications.loc[~covered, "estimate"],
        s=14,
        color=MISS_COLOR,
        label="interval misses the truth",
    )
    span = [
        replications[["true_ability", "estimate"]].min().min(),
        replications[["true_ability", "estimate"]].max().max(),
    ]
    ax.plot(span, span, color=MUTED_INK, lw=0.8, ls="--")
    ax.set_xlabel("True ability (points)")
    ax.set_ylabel("Posterior mean ability (points)")
    ax.legend(loc="upper left")
    ax.set_title(title)
    replicates = replications["replicate"].nunique()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _caption(
        fig,
        f"Each point is one model in one simulated dataset ({replicates} datasets); "
        f"90% intervals cover the truth {covered.mean():.0%} of the time.",
    )
    return fig


def predictive_intervals(table: pd.DataFrame, *, statistic: str, title: str) -> Figure:
    """Observed statistic per group against its replicated 90% interval."""
    rows = table[table["statistic"] == statistic].sort_values("replicated_median")
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(rows) + 1.5))
    positions = np.arange(len(rows))
    ax.hlines(positions, rows["replicated_low_90"], rows["replicated_high_90"], color=CONTEXT_GRAY, lw=4)
    outside = (rows["predictive_p"] < 0.05) | (rows["predictive_p"] > 0.95)
    ax.scatter(rows["observed"], positions, color=np.where(outside, MISS_COLOR, "#1f5fbf"), zorder=3, s=18)
    ax.set_yticks(positions, rows["group"])
    ax.set_xlabel(f"{statistic.capitalize()} (points; deviation = score minus the question's mean member score)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    _horizontal_grid(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _caption(
        fig,
        "Gray: 90% interval of the statistic in data replicated from the posterior, rows sorted by its median. "
        "Dot: observed, red when outside the interval.",
    )
    return fig


def grouped_intervals(
    table: pd.DataFrame,
    *,
    title: str,
    xlabel: str,
    groups: Sequence[str],
    caption: str,
    reference: float | None = 0.0,
) -> Figure:
    """Rows of estimates with intervals, one marker per group on each row, offset vertically so they do not overlap.

    `table` has columns label, group, estimate, low and high; rows keep their first-seen order, top to bottom.
    """
    labels = list(dict.fromkeys(table["label"]))
    height = 0.5 * len(labels) + 2.2
    fig, ax = plt.subplots(figsize=(9, height))
    offsets = np.linspace(0.18, -0.18, len(groups)) if len(groups) > 1 else np.zeros(1)
    base = {label: len(labels) - 1 - index for index, label in enumerate(labels)}
    for offset, group, color in zip(offsets, groups, PALETTE, strict=False):
        rows = table[table["group"] == group]
        positions = rows["label"].map(base).to_numpy(dtype=float) + offset
        ax.hlines(positions, rows["low"], rows["high"], color=color, lw=2.4)
        ax.scatter(rows["estimate"], positions, color=color, zorder=3, s=24, label=group)
    if reference is not None:
        ax.axvline(reference, color=MUTED_INK, lw=0.8, ls="--")
    ax.set_yticks(list(base.values()), list(base.keys()))
    ax.set_xlabel(xlabel)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    _horizontal_grid(ax)
    fig.legend(
        *ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.3 / height), ncol=len(groups)
    )
    fig.tight_layout(rect=(0, 0.75 / height, 1, 1))
    _caption(fig, caption)
    return fig


def ability_by_release(table: pd.DataFrame, trend: pd.DataFrame, *, title: str) -> Figure:
    """Headline ability against release date, colored by vendor, with the shared release-date trend and its band.

    `table` needs model, vendor, released and the ability interval columns; `trend` needs released, mean, low, high.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(trend["released"], trend["low"], trend["high"], color=CONTEXT_GRAY, alpha=0.35, lw=0)
    ax.plot(trend["released"], trend["mean"], color=MUTED_INK, lw=1.5)
    for vendor, group in table.groupby("vendor"):
        color = VENDOR_COLORS[str(vendor)]
        ax.vlines(group["released"], group["ability_low_90"], group["ability_high_90"], color=color, lw=1.2, alpha=0.8)
        ax.scatter(group["released"], group["ability"], color=color, s=30, zorder=3)
    ax.axhline(0, color=MUTED_INK, lw=0.8, ls="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_xlabel("Release date")
    ax.set_ylabel("Ability (spot-peer points per question, vs the fitted models' mean)")
    ax.set_title(title)
    _vendor_legend(ax, [vendor for vendor in VENDOR_COLORS if vendor in set(table["vendor"])], below=-0.1)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _place_point_labels(ax, mdates.date2num(table["released"]), table["ability"].to_numpy(), table["model"].tolist())
    _caption(
        fig,
        "Bars: 90% intervals. Gray line and band: the shared release-date trend (mean, 90%), centered on the fitted models.",
    )
    return fig


def type_ability_grid(table: pd.DataFrame, *, title: str, type_names: Mapping[str, str]) -> Figure:
    """Small multiples, one panel per question type: each chosen model's ability within that type, with intervals."""
    types = list(type_names)
    fig, axes = plt.subplots(
        1, len(types), figsize=(3.1 * len(types), 0.45 * table["model"].nunique() + 1.8), sharex=True, sharey=True
    )
    models = list(dict.fromkeys(table.sort_values("model")["model"]))
    positions = {model: len(models) - 1 - index for index, model in enumerate(models)}
    for ax, question_type in zip(np.atleast_1d(axes), types, strict=True):
        rows = table[table["question_type"] == question_type]
        y = rows["model"].map(positions).to_numpy(dtype=float)
        colors = [VENDOR_COLORS[vendor] for vendor in rows["vendor"]]
        _stacked_intervals(ax, y, rows, prefix="ability", colors=colors)
        ax.scatter(rows["ability"], y, color=INK, edgecolors=colors, zorder=3, s=18)
        ax.axvline(0, color=MUTED_INK, lw=0.8, ls="--")
        ax.set_title(type_names[question_type], fontsize=11)
        _horizontal_grid(ax)
    first = np.atleast_1d(axes)[0]
    first.set_yticks(list(positions.values()), list(positions.keys()))
    fig.supxlabel("Ability within the question type (spot-peer points per question)", fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _caption(fig, INTERVAL_NOTE)
    return fig


def ability_robustness_summary(abilities: pd.DataFrame, type_spreads: pd.DataFrame, *, title: str) -> Figure:
    """Current-member intervals and type-spread priors/posteriors across the sensitivity fits."""
    ability_columns = {"variant", "model", "ability", "ability_low_90", "ability_high_90"}
    spread_columns = {
        "variant",
        "prior_median",
        "prior_low_90",
        "prior_high_90",
        "posterior_median",
        "posterior_low_90",
        "posterior_high_90",
    }
    if not ability_columns.issubset(abilities) or not spread_columns.issubset(type_spreads):
        raise ValueError("robustness tables do not have the columns required for plotting")
    variants = list(dict.fromkeys(abilities["variant"].astype(str)))
    models = list(dict.fromkeys(abilities["model"].astype(str)))
    if not variants or not models or set(variants) != set(type_spreads["variant"].astype(str)):
        raise ValueError("robustness tables have inconsistent variants or no current models")
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(variants)))
    fig, (ability_ax, spread_ax) = plt.subplots(
        1, 2, figsize=(13, 0.48 * max(len(models), 7) + 3.2), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    variant_offsets = np.linspace(-0.32, 0.32, len(variants))
    model_positions = np.arange(len(models))
    for variant_index, (variant, color) in enumerate(zip(variants, colors, strict=True)):
        rows = abilities[abilities["variant"].astype(str) == variant].set_index("model").reindex(models)
        if rows[["ability", "ability_low_90", "ability_high_90"]].isna().any().any():
            raise ValueError(f"{variant} is missing a current-member interval")
        y = model_positions + variant_offsets[variant_index]
        ability_ax.hlines(y, rows["ability_low_90"], rows["ability_high_90"], color=color, lw=1.4)
        ability_ax.scatter(rows["ability"], y, color=color, marker="o", s=18, zorder=3, label=variant)
    ability_ax.axvline(0, color=MUTED_INK, lw=0.8, ls="--")
    ability_ax.set_yticks(model_positions, models)
    ability_ax.set_xlabel("Ability (spot-peer points per question)")
    ability_ax.set_title("Current members", loc="left")
    _horizontal_grid(ability_ax)
    spread_rows = type_spreads.set_index("variant").loc[variants]
    spread_positions = np.arange(len(variants))
    for variant_index, (variant, color) in enumerate(zip(variants, colors, strict=True)):
        row = spread_rows.loc[variant]
        y = spread_positions[variant_index]
        spread_ax.hlines(y + 0.14, row["prior_low_90"], row["prior_high_90"], color=color, lw=1.3, ls="--")
        spread_ax.scatter(row["prior_median"], y + 0.14, color=color, marker="s", s=19)
        spread_ax.hlines(y - 0.14, row["posterior_low_90"], row["posterior_high_90"], color=color, lw=2.2)
        spread_ax.scatter(row["posterior_median"], y - 0.14, color=color, marker="o", s=19)
    spread_ax.set_yticks(spread_positions, variants)
    spread_ax.invert_yaxis()
    spread_ax.set_xlabel("Across-type spread (points)")
    spread_ax.set_title("Prior (dashed squares) and posterior (solid circles)", loc="left", fontsize=10)
    _horizontal_grid(spread_ax)
    fig.legend(
        [
            Line2D([], [], marker="o", ls="", color=color, label=variant)
            for variant, color in zip(variants, colors, strict=True)
        ],
        variants,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        fontsize=8,
    )
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    return fig


LABEL_OFFSETS = ((4, 3), (4, -11), (4, 13), (4, -21), (4, 23), (4, -31), (-4, 3), (-4, -11), (-4, 13), (-4, -21))


def _place_point_labels(ax: Axes, xs: np.ndarray, ys: np.ndarray, labels: list[str]) -> None:
    """Label each point at the first nearby offset whose text box overlaps no label placed before it.

    A label moved off the default spot gets a thin leader line to its point; if every spot collides, the default wins.
    """
    renderer = ax.figure.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
    label_boxes: list[Bbox] = []
    leader = {"arrowstyle": "-", "color": MUTED_INK, "lw": 0.5}
    for index in np.argsort(-np.asarray(ys)):
        point = (float(xs[index]), float(ys[index]))
        offset = next(
            (
                spot
                for spot in LABEL_OFFSETS
                if not any(_label_box(ax, point, labels[index], offset=spot).overlaps(box) for box in label_boxes)
            ),
            LABEL_OFFSETS[0],
        )
        text = ax.annotate(
            labels[index],
            point,
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            ha="left" if offset[0] > 0 else "right",
            arrowprops=None if offset == LABEL_OFFSETS[0] else leader,
        )
        label_boxes.append(text.get_window_extent(renderer))


def _label_box(ax: Axes, point: tuple[float, float], label: str, *, offset: tuple[int, int]) -> Bbox:
    """The display box a label would take at `offset` from `point`, slightly padded."""
    text = ax.annotate(
        label, point, xytext=offset, textcoords="offset points", fontsize=7.5, ha="left" if offset[0] > 0 else "right"
    )
    box = text.get_window_extent(ax.figure.canvas.get_renderer()).expanded(1.05, 1.15)  # pyright: ignore[reportAttributeAccessIssue]
    text.remove()
    return box
