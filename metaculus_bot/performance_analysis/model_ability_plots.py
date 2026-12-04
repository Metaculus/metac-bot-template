"""Figures for the model-ability notebook: one function per figure, light theme, colors fixed per vendor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

INK = "#1d2026"
MUTED_INK = "#6b7280"
GRID = "#e6e8eb"
CONTEXT_GRAY = "#b4b9c2"
VENDOR_COLORS: dict[str, str] = {
    "Anthropic": "#c47812",
    "OpenAI": "#2a9d6f",
    "Google": "#1f5fbf",
    "xAI": "#a47de3",
    "Moonshot": MUTED_INK,
    "Alibaba": MUTED_INK,
}
MISS_COLOR = "#b3261e"
LEGEND_VENDORS: dict[str, str] = {
    "Anthropic": "Anthropic",
    "OpenAI": "OpenAI",
    "Google": "Google",
    "xAI": "xAI",
    "Moonshot": "Moonshot and Alibaba",
    "Alibaba": "Moonshot and Alibaba",
}
STYLE = {
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "text.color": INK,
    "axes.labelcolor": INK,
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
}
INTERVAL_NOTE = "Thick bar: 90% posterior interval; thin bar: 95%."


def use_style() -> None:
    plt.style.use(STYLE)


def _horizontal_grid(ax: Axes) -> None:
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)


def _caption(fig: Figure, text: str) -> None:
    fig.text(0.01, 0.005, text, color=MUTED_INK, fontsize=9, ha="left", va="bottom", wrap=True)


def _vendor_legend(ax: Axes, vendors: list[str]) -> None:
    labels = dict.fromkeys(LEGEND_VENDORS[v] for v in vendors)
    first_vendor = {LEGEND_VENDORS[v]: v for v in reversed(vendors)}
    handles = [
        Line2D([], [], marker="o", ls="", color=VENDOR_COLORS[first_vendor[label]], label=label) for label in labels
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3)


def ability_forest(
    table: pd.DataFrame,
    *,
    title: str,
    highlight: Sequence[str] = (),
    era_names: Mapping[str, str] | None = None,
) -> Figure:
    """Every model's ability with 90% and 95% intervals, best at the top, colored by vendor.

    `highlight` models get a shaded row and a bold label; `era_names` adds each model's eras to its label.
    """
    ordered = table.sort_values("ability")
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(ordered) + 1.6))
    positions = np.arange(len(ordered))
    colors = [VENDOR_COLORS[v] for v in ordered["vendor"]]
    ax.hlines(positions, ordered["ability_low_95"], ordered["ability_high_95"], color=colors, lw=1)
    ax.hlines(positions, ordered["ability_low_90"], ordered["ability_high_90"], color=colors, lw=3.5)
    ax.scatter(ordered["ability"], positions, color=colors, zorder=3, s=22)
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
        ax.axhspan(position - 0.45, position + 0.45, color=GRID, zorder=0)
    for tick, bold in zip(ax.get_yticklabels(), highlighted, strict=True):
        tick.set_fontweight("bold" if bold else "normal")
    ax.set_xlabel("Ability: expected own-score points per question, relative to the mean fitted model")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    _horizontal_grid(ax)
    _vendor_legend(ax, [v for v in VENDOR_COLORS if v in set(ordered["vendor"])])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    note = " Shaded, bold rows: the latest members." if len(highlight) else ""
    _caption(fig, INTERVAL_NOTE + " n is the number of scored forecasts." + note)
    return fig


def difference_forest(pairs: pd.DataFrame, *, title: str, label_column: str = "label") -> Figure:
    """Posterior differences (a minus b) with intervals, a line at zero, and P(a better) beside each row."""
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(pairs) + 1.4))
    positions = np.arange(len(pairs))[::-1]
    ax.hlines(positions, pairs["difference_low_95"], pairs["difference_high_95"], color=MUTED_INK, lw=1)
    ax.hlines(positions, pairs["difference_low_90"], pairs["difference_high_90"], color="#1f5fbf", lw=3.5)
    ax.scatter(pairs["difference"], positions, color="#1f5fbf", zorder=3, s=22)
    ax.axvline(0, color=MUTED_INK, lw=0.8, ls="--")
    ax.set_yticks(positions, pairs[label_column])
    right = ax.get_xlim()[1]
    for position, probability in zip(positions, pairs["prob_a_better"], strict=True):
        ax.text(right, position, f" P={probability:.2f}", va="center", fontsize=9, color=MUTED_INK)
    ax.set_xlabel("Difference in expected own-score points per question (first minus second)")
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
    colormap = plt.get_cmap("RdBu").with_extremes(bad="#ffffff")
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
                color="white" if abs(value - 0.5) > 0.3 else INK,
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
        color="#1f5fbf",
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
        color="#1f5fbf",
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
