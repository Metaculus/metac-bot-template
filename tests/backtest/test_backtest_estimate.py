from datetime import date
from pathlib import Path

import pytest

from metaculus_bot.backtest.estimate import estimate_plan
from metaculus_bot.backtest.experiment import Arm, ArmRequest
from metaculus_bot.backtest.manifest import build_contexts, build_manifest
from metaculus_bot.backtest.model_call import CallKey, custom_id, first_messages, message_sha256
from metaculus_bot.backtest.models import CHEAP_MODELS
from metaculus_bot.backtest.run_dir import CallRow
from tests.backtest.backtest_fakes import write_fake_round


def test_estimate_prices_only_outstanding_calls(tmp_path: Path) -> None:
    fake = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake.perf_path,
        fake.archive_dir,
        leak_cutoff=date(2026, 9, 17),
        newest_model_release=date(2026, 10, 17),
        fetch=fake.fetch,
    )
    contexts = build_contexts(manifest, fake.archive_dir)
    arm = Arm("first", 1, lambda context, model, draw, parents: ArmRequest(first_messages("test")))
    model = CHEAP_MODELS[0]
    key = CallKey(contexts[0].entry.question_id, "first", model.label, 1)
    row = CallRow(
        key.question_id,
        contexts[0].entry.qtype,
        key.arm,
        key.model,
        key.draw,
        "scored",
        message_sha256(first_messages("test")),
        reply_text="answer",
    )
    estimate = estimate_plan(contexts, [arm], [model], {key: row}, output_tokens=100, answer_tokens=50, batch_api=False)
    assert estimate.n_calls == len(contexts) - 1
    assert estimate.n_reused == 1
    assert estimate.uncached_usd > 0


def test_estimate_uses_batch_prices_and_counts_dependency_rounds(tmp_path: Path, monkeypatch) -> None:
    fake = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake.perf_path,
        fake.archive_dir,
        leak_cutoff=date(2026, 9, 17),
        newest_model_release=date(2026, 10, 17),
        fetch=fake.fetch,
    )
    contexts = build_contexts(manifest, fake.archive_dir)[:2]
    first = Arm("first", 2, lambda context, model, draw, parents: ArmRequest(first_messages("test")))
    second = Arm(
        "second", 2, lambda context, model, draw, parents: ArmRequest(first_messages("update")), depends_on=("first",)
    )
    monkeypatch.setattr("metaculus_bot.backtest.estimate.count_tokens", lambda model, text: 100)
    sync = estimate_plan(
        contexts, [first, second], [CHEAP_MODELS[1]], {}, output_tokens=10, answer_tokens=5, batch_api=False
    )
    batch = estimate_plan(
        contexts, [first, second], [CHEAP_MODELS[1]], {}, output_tokens=10, answer_tokens=5, batch_api=True
    )
    limited = estimate_plan(
        contexts, [first, second], [CHEAP_MODELS[1]], {}, output_tokens=10, answer_tokens=5, batch_api=False, max_draw=1
    )
    oversized = estimate_plan(
        contexts, [first, second], [CHEAP_MODELS[1]], {}, output_tokens=10, answer_tokens=5, batch_api=False, max_draw=9
    )
    assert sync.n_calls == batch.n_calls == 8
    assert limited.n_calls == 4
    assert oversized == sync
    assert batch.n_batches == 2
    assert batch.uncached_usd == pytest.approx(sync.uncached_usd / 2)


def test_estimate_excludes_journaled_recoverable_calls(tmp_path: Path) -> None:
    fake = write_fake_round(tmp_path)
    manifest = build_manifest(
        fake.perf_path,
        fake.archive_dir,
        leak_cutoff=date(2026, 9, 17),
        newest_model_release=date(2026, 10, 17),
        fetch=fake.fetch,
    )
    contexts = build_contexts(manifest, fake.archive_dir)
    messages = first_messages("test")
    arm = Arm("first", 1, lambda context, model, draw, parents: ArmRequest(messages))
    model = CHEAP_MODELS[0]
    key = CallKey(contexts[0].entry.question_id, arm.name, model.label, 1)
    recovered = frozenset({custom_id(key, message_sha256(messages))})
    result = estimate_plan(
        contexts, [arm], [model], {}, output_tokens=10, answer_tokens=5, batch_api=True, recovered_ids=recovered
    )
    assert result.n_calls == len(contexts) - 1
    assert result.n_reused == 1
