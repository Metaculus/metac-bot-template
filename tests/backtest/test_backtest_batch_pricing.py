from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from metaculus_bot.backtest.manifest import Manifest, build_contexts, build_manifest
from metaculus_bot.backtest.models import ALL_BENCH_MODELS, BENCH_MODELS, model_by_label
from metaculus_bot.constants import CROSS_POLLINATION_BENCH_SONNET_MODEL
from scripts.probes.cross_pollination_bench import estimate, report
from scripts.probes.cross_pollination_bench.rows import BenchCallRow
from scripts.probes.cross_pollination_bench.schedule import RunConfig
from tests.cross_pollination_bench_fakes import write_fake_round


def test_sonnet_is_selectable_without_changing_the_default_cross_pollination_roster() -> None:
    sonnet = model_by_label("sonnet")

    assert tuple(model.label for model in BENCH_MODELS) == ("haiku", "deepseek", "glm")
    assert tuple(model.label for model in ALL_BENCH_MODELS) == ("haiku", "deepseek", "glm", "sonnet")
    assert sonnet.slug == CROSS_POLLINATION_BENCH_SONNET_MODEL
    assert (sonnet.provider_only, sonnet.upstream_provider, sonnet.key_route) == ("anthropic", "Anthropic", "shared")
    assert (
        sonnet.input_usd_per_m,
        sonnet.output_usd_per_m,
        sonnet.cache_read_usd_per_m,
        sonnet.cache_write_usd_per_m,
    ) == (2.0, 10.0, 0.10, 2.50)
    assert (
        sonnet.batch_input_usd_per_m,
        sonnet.batch_output_usd_per_m,
        sonnet.batch_cache_read_usd_per_m,
        sonnet.batch_cache_write_usd_per_m,
    ) == (1.0, 5.0, 0.05, 1.25)


@pytest.mark.parametrize(
    ("label", "sync_input", "sync_output", "sync_cache_read", "batch_input", "batch_output", "batch_cache_read"),
    [
        ("haiku", 0.10, 0.50, 0.01, 0.05, 0.25, 0.005),
        ("deepseek", 0.15, 0.60, 0.003, 0.075, 0.30, 0.0015),
        ("glm", 0.15, 0.50, 0.03, 0.075, 0.25, 0.015),
    ],
)
def test_batch_prices_are_pinned_per_model(
    label: str,
    sync_input: float,
    sync_output: float,
    sync_cache_read: float,
    batch_input: float,
    batch_output: float,
    batch_cache_read: float,
) -> None:
    model = model_by_label(label)
    assert (model.input_usd_per_m, model.output_usd_per_m, model.cache_read_usd_per_m) == (
        sync_input,
        sync_output,
        sync_cache_read,
    )
    assert (model.batch_input_usd_per_m, model.batch_output_usd_per_m, model.batch_cache_read_usd_per_m) == (
        batch_input,
        batch_output,
        batch_cache_read,
    )


def test_estimator_selects_batch_prices_and_counts_dependency_waves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_round = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake_round.perf_path,
        fake_round.archive_dir,
        leak_cutoff=date.fromisoformat("2026-09-17"),
        newest_model_release=date.fromisoformat("2026-10-17"),
        event_map=None,
        fetch=fake_round.fetch,
    )
    contexts = build_contexts(manifest, fake_round.archive_dir)[:2]
    model = model_by_label("deepseek")
    config = RunConfig(
        draws=2,
        variants=("peers_full", "peers_forecasts", "second_look"),
        peer_order_seed=0,
        full_answers_first=False,
    )
    monkeypatch.setattr(estimate, "count_tokens", lambda model_slug, prompt: 100)

    sync = estimate.estimate_run(contexts, [model], config, output_tokens=10, answer_tokens=5)
    batch = estimate.estimate_run(contexts, [model], config, output_tokens=10, answer_tokens=5, batch_api=True)

    assert batch.per_model["deepseek"]["uncached_usd"] == pytest.approx(sync.per_model["deepseek"]["uncached_usd"] / 2)
    assert batch.per_model["deepseek"]["cached_usd"] == pytest.approx(sync.per_model["deepseek"]["cached_usd"] / 2)
    assert batch.n_batches == 2
    assert batch.as_dict()["n_batches"] == 2


def test_batch_smoke_cost_and_uncached_summary_use_batch_rates() -> None:
    model = model_by_label("haiku")
    first = BenchCallRow(
        101,
        "binary",
        "haiku",
        1,
        "first",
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
    update = BenchCallRow(
        101,
        "binary",
        "haiku",
        1,
        "peers_full",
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


def test_build_results_reads_batch_mode_from_run_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    model = model_by_label("haiku")
    first = BenchCallRow(
        101,
        "binary",
        "haiku",
        1,
        "first",
        "scored",
        "first-digest",
        prompt_tokens=100,
        reply_text="first reply",
        rung="block",
        upstream_provider="Anthropic",
    )
    update = BenchCallRow(
        101,
        "binary",
        "haiku",
        1,
        "peers_full",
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
