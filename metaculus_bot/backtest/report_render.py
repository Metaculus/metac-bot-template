"""Markdown rendering and output files for backtest reports."""

from __future__ import annotations

import json
import logging
import statistics
from pathlib import Path
from typing import Any, cast

from metaculus_bot.backtest.report_formatting import display as _display
from metaculus_bot.backtest.report_formatting import flatten as _flatten
from metaculus_bot.backtest.report_formatting import interval as _interval
from metaculus_bot.backtest.report_formatting import markdown_table as _markdown_table

logger = logging.getLogger(__name__)


def render_markdown(results: dict[str, Any], analysis: dict[str, Any] | None = None) -> str:
    if results.get("level_report"):
        rows = [
            [
                model,
                block["n"],
                block["mean_peer_points"],
                block["published_peer_points"],
                block["mean_difference"],
                len(block["excluded"]),
            ]
            for model, block in results["by_model"].items()
        ]
        release_rows = []
        for model, block in results["by_model"].items():
            for label, after_release in (("Before release", False), ("After release", True)):
                values = [item for item in block["questions"] if item["after_release"] == after_release]
                difference = (
                    statistics.fmean(item["peer_points"] - item["published_peer_points"] for item in values)
                    if values
                    else None
                )
                release_rows.append([model, label, len(values), difference])
        return "\n".join(
            [
                "# Single-arm level report",
                "",
                "Levels use the published forecast as the spot-peer reference.",
                "",
                *_markdown_table(
                    ["Model", "Questions", "Mean peer points", "Published peer points", "Difference", "Excluded"], rows
                ),
                "",
                "## After-release sensitivity",
                "",
                *_markdown_table(["Model", "Period", "Questions", "Mean difference"], release_rows),
                "",
                "## Fidelity limits",
                "",
                "Research is archived rather than rerun, including the prediction-market and resolution-source text.",
                "Deadlines, retries and key fallback are not replayed; outright call failures can reduce the ensemble.",
                "Batch calls are pinned to one provider. Date questions and Mantic per-bin elicitation are excluded.",
                "Stacking is disabled. One replay draw is compared with one published draw from that day's models and prompt.",
                "Models may know later outcomes; the leak cutoff and after-release split are sensitivity checks, not proof.",
                "Batch and sync equivalence is assumed. The comment and publish path is not exercised; make test_e2e covers it with mocked models.",
                "",
            ]
        )
    lines = [
        "# Backtest report",
        "",
        "Effect sign: treatment minus reference (positive = treatment better).",
        "",
    ]
    comparison_rows = []
    for item in results["comparison"]:
        comparison_rows.append(
            [
                item["model"],
                item["n_paired"],
                item["mean_difference"],
                item["difference_by_qtype"],
                item["mean_peer_points"],
                item["binary_brier"],
                item["binary_forecast_minus_yes_rate"],
                item["mc_resolved_probability"],
                item["continuous_80_coverage"],
                item["completion_tokens"],
                item["reasoning_tokens"],
                item["movement"],
            ]
        )
    lines.extend(["## Comparison by model", ""])
    lines.extend(
        _markdown_table(
            [
                "Model",
                "Paired",
                "Mean difference",
                "Difference by type",
                "Mean peer points",
                "Binary Brier",
                "Binary forecast minus yes rate",
                "MC resolved probability",
                "Continuous 80% coverage",
                "Completion tokens",
                "Reasoning tokens",
                "Movement",
            ],
            comparison_rows,
        )
    )
    lines.append("")
    if results.get("batch_summary"):
        lines.extend(["## Batch summary", ""])
        lines.extend(
            _markdown_table(
                ["Batch", "Model", "Paired", "Mean difference"],
                [
                    [item["batch"], item["model"], item["n"], item["mean_difference"]]
                    for item in results["batch_summary"]
                ],
            )
        )
        lines.append("")
    if analysis is not None:
        lines.extend(_render_analysis(analysis))
    if results.get("tails"):
        lines.extend(
            _render_tails({"Pooled across models": results["tails"]["pooled"], **results["tails"]["by_model"]})
        )
    for model in results["models"]:
        lines.extend(_render_result_block(f"{model}", results["by_model"][model]))
    lines.extend(_render_result_block(results["comparison"][-1]["model"], results["ensemble"]))
    return "\n".join(lines)


def _render_result_block(title: str, results: dict[str, Any]) -> list[str]:
    lines = [f"## {title}", ""]
    sections = (
        ("Status", "status"),
        ("Cost", "cost"),
        ("Per question", "per_question"),
        ("Paired rows and exclusions", "paired_rows"),
        ("Absolute scores", "absolute"),
        ("Binary", "binary"),
        ("Multiple choice", "multiple_choice"),
        ("Pooled calibration", "pooled_calibration"),
        ("Continuous forecasts", "continuous"),
        ("Movement", "movement"),
    )
    for section_title, key in sections:
        lines.extend([f"### {section_title}", ""])
        value = results.get(key)
        if key == "per_question":
            rows = [
                [
                    item["question_id"],
                    item.get("batch"),
                    item["qtype"],
                    item["title"],
                    item["resolution"],
                    item["reference_mean"],
                    item["treatment"],
                    item["difference"],
                    item["treatment_vs_reference_draw_1"],
                    item["reference_draw_1_vs_draw_2"],
                ]
                for item in cast(list[dict[str, Any]], value or [])
            ]
            lines.extend(
                _markdown_table(
                    [
                        "Question",
                        "Batch",
                        "Type",
                        "Title",
                        "Resolution",
                        "Reference mean",
                        "Treatment",
                        "Difference",
                        "Treatment vs draw 1",
                        "Draw 1 vs 2",
                    ],
                    rows,
                )
            )
        elif key == "paired_rows":
            paired = cast(list[dict[str, Any]], value or [])
            excluded = cast(list[dict[str, Any]], results.get("excluded", []))
            lines.extend(_markdown_table(["Paired units", "Excluded questions"], [[len(paired), len(excluded)]]))
            if excluded:
                lines.extend(
                    [
                        "",
                        *_markdown_table(
                            ["Question", "Reason"], [[item["question_id"], item["reason"]] for item in excluded]
                        ),
                    ]
                )
        else:
            lines.extend(_markdown_table(["Metric", "Value"], _flatten(value)))
        lines.append("")
    return lines


def _render_analysis(analysis: dict[str, Any]) -> list[str]:
    pooled = analysis["pooled_by_model"]
    weights = pooled.get("group_weights", {})
    lines = [
        "## Hierarchical analysis",
        "",
        f"Type weights used: {_display(weights)}.",
        "",
        "### Pooled across models",
        "",
    ]
    lines.extend(
        _render_prompt_trim_effect_table(f"{pooled['n_units']} questions, {pooled['n_clusters']} events", pooled)
    )
    member_rows = [[name, summary["mean"], _interval(summary)] for name, summary in pooled["normal"]["members"].items()]
    lines.extend(
        ["", "Model effects (normal fit):", "", *_markdown_table(["Model", "Mean", "90% interval"], member_rows)]
    )
    group_rows = [[name, summary["mean"], _interval(summary)] for name, summary in pooled["normal"]["groups"].items()]
    lines.extend(["", "Type effects (normal fit):", "", *_markdown_table(["Type", "Mean", "90% interval"], group_rows)])
    compact_rows = []
    fits_by_name = [
        *((f"Model: {name}", fit) for name, fit in analysis["per_model"].items()),
        ("Ensemble", analysis["ensemble"]),
    ]
    for name, fits in fits_by_name:
        for likelihood in ("normal", "bootstrap", "student_t"):
            effect = fits[likelihood]["effect"]
            label = "Student-t (robust location, not the mean)" if likelihood == "student_t" else likelihood
            compact_rows.append([name, label, effect["mean"], _interval(effect), effect["p_above_zero"]])
    lines.extend(
        [
            "",
            "Individual comparisons:",
            "",
            *_markdown_table(["Comparison", "Likelihood", "Mean", "90% interval", "P(effect > 0)"], compact_rows),
        ]
    )
    for name, fits in [("Pooled after release", analysis.get("pooled_by_model_after_release"))]:
        if fits is not None:
            lines.extend(
                [
                    "",
                    f"### {name}",
                    "",
                    *_render_prompt_trim_effect_table(
                        f"{fits['n_units']} questions, {fits['n_clusters']} events", fits
                    ),
                ]
            )
    for name, fits in fits_by_name:
        influential = [[row["unit_id"], row["mean"]] for row in fits["influential_units"]]
        lines.extend(
            [
                "",
                f"### {name}",
                "",
                "Most influential questions:",
                "",
                *_markdown_table(["Question", "Difference"], influential),
            ]
        )
        lines.append(
            f"Fits disagree: {fits['fits_disagree']}. Sampling diagnostics: "
            + "; ".join(
                f"{likelihood} divergences {fits[likelihood]['diagnostics']['divergences']}, "
                f"max r-hat {fits[likelihood]['diagnostics']['max_r_hat']:.3f}, "
                f"min bulk ESS {fits[likelihood]['diagnostics']['min_ess_bulk']:.0f}"
                for likelihood in ("student_t", "normal")
            )
            + "."
        )
    return lines


def _render_prompt_trim_effect_table(name: str, fits: dict[str, Any]) -> list[str]:
    labels = ("Normal fit", "Bayesian bootstrap", "Student-t (robust location, not the mean)")
    effects = (fits["normal"]["effect"], fits["bootstrap"]["effect"], fits["student_t"]["effect"])
    rows = [
        [label, effect["mean"], _interval(effect), effect["p_above_zero"]]
        for label, effect in zip(labels, effects, strict=True)
    ]
    return [
        f"### {name}",
        "",
        *_markdown_table(["Fit", "Mean", "90% interval", "P(effect > 0)"], rows),
        "",
        *member_unit_count_table(fits["bootstrap"]),
        "",
    ]


def member_unit_count_table(bootstrap: dict[str, Any]) -> list[str]:
    """Units per model and question type behind a member-level bootstrap; empty for aggregate-level fits."""
    counts = bootstrap.get("member_unit_counts", {})
    count_rows = [[group, member, count] for group, members in counts.items() for member, count in members.items()]
    return _markdown_table(["Question type", "Model", "Units"], count_rows) if count_rows else []


def _render_tails(tails: dict[str, Any]) -> list[str]:
    rows = []
    for scope, summary in tails.items():
        catastrophic = summary["catastrophic_forecast_rate"]
        swing = summary["large_swing_rate"]
        for arm in ("reference", "treatment"):
            for metric, value in catastrophic[arm].items():
                if metric != "treatment_minus_reference":
                    rows.append([scope, f"{arm} forecasts {metric}", value["count"], value["n"], value["rate"], None])
        for comparison in ("treatment_minus_reference_draw_1", "reference_draw_2_minus_draw_1"):
            for metric, value in swing[comparison].items():
                if metric != "difference_from_reference":
                    rows.append([scope, f"{comparison} {metric}", value["count"], value["n"], value["rate"], None])
        for metric, value in catastrophic["treatment_minus_reference"].items():
            rows.append(
                [
                    scope,
                    f"treatment minus reference forecasts {metric}",
                    "",
                    "",
                    value["rate_difference"],
                    value["interval_90"],
                ]
            )
        for metric, value in swing["difference_from_reference"].items():
            rows.append(
                [scope, f"swing rate minus reference {metric}", "", "", value["rate_difference"], value["interval_90"]]
            )
    return [
        "## Tail behaviour",
        "",
        "Rates count individual scored forecasts or paired questions beyond 30 or 50 peer points. Intervals use an event-level Bayesian bootstrap.",
        "",
        *_markdown_table(["Scope", "Measure", "Count", "N", "Rate or difference", "90% interval"], rows),
        "",
    ]


def write_outputs(run_dir: Path, results: dict[str, Any], analysis: dict[str, Any] | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if analysis is not None:
        (run_dir / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "SUMMARY.md").write_text(render_markdown(results, analysis), encoding="utf-8")
    logger.info("Wrote backtest report to %s", run_dir)
