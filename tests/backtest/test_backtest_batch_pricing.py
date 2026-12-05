from __future__ import annotations

import pytest

from metaculus_bot.backtest.experiments import cross_pollination_report as report
from metaculus_bot.backtest.manifest import Manifest
from metaculus_bot.backtest.models import ALL_CHEAP_AND_SONNET_MODELS, CHEAP_MODELS, model_by_label
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.constants import CROSS_POLLINATION_BENCH_SONNET_MODEL


def test_sonnet_is_available_as_an_opt_in_model() -> None:
    sonnet = model_by_label("sonnet")

    assert sonnet in ALL_CHEAP_AND_SONNET_MODELS
    assert sonnet not in CHEAP_MODELS
    assert sonnet.slug == CROSS_POLLINATION_BENCH_SONNET_MODEL


def test_batch_smoke_cost_and_uncached_summary_use_batch_rates() -> None:
    model = model_by_label("haiku")
    assert model.batch_input_usd_per_m is not None
    assert model.batch_output_usd_per_m is not None
    assert model.batch_cache_read_usd_per_m is not None
    first = CallRow(
        101,
        "binary",
        "production_prompt",
        "haiku",
        1,
        "scored",
        "first-digest",
        prompt_tokens=100,
        reply_text="first reply",
        rung="block",
        upstream_provider="Anthropic",
    )
    batch_cost = (
        10 * model.batch_input_usd_per_m + 90 * model.batch_cache_read_usd_per_m + 10 * model.batch_output_usd_per_m
    ) / 1_000_000
    update = CallRow(
        101,
        "binary",
        "peers_full",
        "haiku",
        1,
        "scored",
        "update-digest",
        prompt_tokens=100,
        cached_tokens=90,
        completion_tokens=10,
        cost_usd=batch_cost,
        reply_text="updated reply",
        rung="block",
        upstream_provider="Anthropic",
    )

    batch_checks = report.smoke_checks([first, update], [model], batch_api=True)
    batch_cost_check = next(check for check in batch_checks if check["check"] == "cached_cost")
    batch_summary = report.cache_summary([update], [model], batch_api=True)["haiku"]
    sync_checks = report.smoke_checks([first, update], [model])
    sync_cost_check = next(check for check in sync_checks if check["check"] == "cached_cost")

    assert batch_cost_check["passed"] is True
    assert batch_cost_check["expected"] == pytest.approx(batch_cost)
    assert batch_summary["uncached_rate_usd"] == pytest.approx(
        (100 * model.batch_input_usd_per_m + 10 * model.batch_output_usd_per_m) / 1_000_000
    )
    assert sync_cost_check["passed"] is False


def test_cache_summary_uses_each_arm_recorded_mode() -> None:
    model = model_by_label("haiku")
    assert model.batch_input_usd_per_m is not None
    first = CallRow(101, "binary", "production_prompt", "haiku", 1, "scored", "x", prompt_tokens=100, reply_text="x")
    update = CallRow(101, "binary", "peers_full", "haiku", 1, "scored", "x", prompt_tokens=100, reply_text="x")
    result = report.cache_summary(
        [first, update],
        [model],
        batch_modes={
            (first.arm, first.model): False,
            (update.arm, update.model): True,
        },
    )
    assert result["haiku"]["uncached_rate_usd"] == pytest.approx(
        100 * (model.input_usd_per_m + model.batch_input_usd_per_m) / 1_000_000
    )


def test_build_results_reads_batch_mode_from_run_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    model = model_by_label("haiku")
    assert model.batch_input_usd_per_m is not None
    assert model.batch_output_usd_per_m is not None
    assert model.batch_cache_read_usd_per_m is not None
    first = CallRow(
        101,
        "binary",
        "production_prompt",
        "haiku",
        1,
        "scored",
        "first-digest",
        prompt_tokens=100,
        reply_text="first reply",
        rung="block",
        upstream_provider="Anthropic",
    )
    update = CallRow(
        101,
        "binary",
        "peers_full",
        "haiku",
        1,
        "scored",
        "update-digest",
        prompt_tokens=100,
        cached_tokens=90,
        completion_tokens=10,
        cost_usd=(
            10 * model.batch_input_usd_per_m + 90 * model.batch_cache_read_usd_per_m + 10 * model.batch_output_usd_per_m
        )
        / 1_000_000,
        reply_text="updated reply",
        rung="block",
        upstream_provider="Anthropic",
    )
    manifest = Manifest("", "", "", "", "", [])
    monkeypatch.setattr(report, "aggregate_scores", lambda rows, manifest: [])
    monkeypatch.setattr(report, "_contrast_tables", lambda scores, manifest, rows, event_map: ({}, {}))
    monkeypatch.setattr(report, "member_paired_rows", lambda *args, **kwargs: [])
    monkeypatch.setattr(report, "median_movement", lambda scores: {})
    monkeypatch.setattr(report, "spread_change", lambda rows, manifest: {})
    monkeypatch.setattr(report, "member_changes", lambda rows, manifest: {})
    monkeypatch.setattr(report, "correction_counts", lambda rows: {})
    monkeypatch.setattr(report, "production_proxy", lambda scores, manifest: {})
    monkeypatch.setattr(report, "_per_question_rows", lambda scores, manifest: [])
    monkeypatch.setattr(report, "failure_counts", lambda rows, manifest: {})

    results = report.build_results(
        [first, update],
        manifest,
        {"models": [{"label": "haiku", "batch_api": True}], "smoke": True},
    )

    cached_cost = next(check for check in results["smoke_checks"] if check["check"] == "cached_cost")
    assert cached_cost["passed"] is True
    assert results["cache"]["haiku"]["uncached_rate_usd"] == pytest.approx(
        (200 * model.batch_input_usd_per_m + 10 * model.batch_output_usd_per_m) / 1_000_000
    )
