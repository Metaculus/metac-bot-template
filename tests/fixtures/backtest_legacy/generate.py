"""Generate these fixtures with the legacy probe-bench code and local fake calls only."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import tempfile
from dataclasses import MISSING, asdict, fields, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.backtest.manifest import (
    QuestionContext,
    build_contexts,
    build_manifest,
    write_manifest,
)
from metaculus_bot.backtest.model_call import BenchReply, SpendMeter
from metaculus_bot.backtest.models import BENCH_MODELS
from scripts.probes.cross_pollination_bench import report as cross_report
from scripts.probes.cross_pollination_bench.rows import BenchCallRow, call_key
from scripts.probes.cross_pollination_bench.schedule import MAIN_RUN, RunConfig, run_questions
from scripts.probes.prompt_trim_bench import report as trim_report
from scripts.probes.prompt_trim_bench.prompts import trimmed_prompt
from tests.cross_pollination_bench_fakes import FakeBenchModel, _question, write_fake_round

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_ROOT = Path(__file__).resolve().parent
QUESTION_IDS = (101, 102, 103, 104, 105, 108)
TYPE_COUNTS = {"binary": 2, "multiple_choice": 2, "numeric": 1, "discrete": 1}
COMPACT_CDF_SIZES = {103: 21, 104: 11}
FIXTURE_TIME = datetime(2026, 12, 3, tzinfo=UTC)


def _rows_file(path: Path, rows: list[BenchCallRow]) -> None:
    serialized_rows = []
    for row in rows:
        values = asdict(row)
        compact = {
            field.name: values[field.name]
            for field in fields(row)
            if values[field.name] is not None and (field.default is MISSING or values[field.name] != field.default)
        }
        serialized_rows.append(json.dumps(compact, separators=(",", ":")))
    path.write_text("\n".join(serialized_rows) + "\n")


def _latest_rows(rows: list[BenchCallRow]) -> list[BenchCallRow]:
    return list({call_key(row): row for row in rows}.values())


def _compact_json(path: Path) -> None:
    payload = json.loads(path.read_text())
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")


def _unit_interval(salt: str, field: str) -> float:
    digest = hashlib.sha256(f"{salt}|{field}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _varied_body(body: dict[str, Any], salt: str) -> dict[str, Any]:
    if body["question_type"] == "binary":
        return {**body, "posterior_prob": round(0.1 + 0.8 * _unit_interval(salt, "probability"), 4)}
    if body["question_type"] == "multiple_choice":
        weights = {option: 0.2 + _unit_interval(salt, option) for option in body["option_probs"]}
        total = sum(weights.values())
        return {**body, "option_probs": {option: weight / total for option, weight in weights.items()}}
    shift = -5.0 + 10.0 * _unit_interval(salt, "shift")
    scale = 0.8 + 0.3 * _unit_interval(salt, "scale")
    declared = {
        percentile: 50.0 + (value - 50.0) * scale + shift for percentile, value in body["declared_percentiles"].items()
    }
    return {**body, "declared_percentiles": declared}


class VariedFakeModel(FakeBenchModel):
    """Varies each reply's forecast by arm, question, model and call, so fixture paired differences are not all zero."""

    def __init__(self, label: str, *, arm_salt: str) -> None:
        super().__init__(label)
        self.arm_salt = arm_salt

    async def __call__(self, messages: list[dict[str, Any]], session: str) -> BenchReply:
        reply = await super().__call__(messages, session)
        prefix, separator, block = reply.reply.text.partition("```json\n")
        if not separator:
            return reply
        salt = f"{self.arm_salt}|{session}|{prefix}"
        body = _varied_body(json.loads(block.removesuffix("\n```")), salt)
        text = f"{prefix}```json\n{json.dumps(body)}\n```"
        return replace(reply, reply=replace(reply.reply, text=text))


async def _run(
    contexts: list[QuestionContext], config: RunConfig, output_dir: Path, *, arm_salt: str
) -> tuple[list[BenchCallRow], float]:
    models = {model.label: VariedFakeModel(model.label, arm_salt=arm_salt) for model in BENCH_MODELS}
    rows: list[BenchCallRow] = []
    meter = SpendMeter(cap_usd=10.0)
    await run_questions(
        contexts,
        models=BENCH_MODELS,
        calls=models,
        parsers={model.label: MagicMock(model="parser") for model in BENCH_MODELS},
        saved={},
        meter=meter,
        config=config,
        on_row=rows.append,
        question_concurrency=1,
    )
    rows = [
        replace(
            row,
            started_utc="2026-12-03T00:00:00+00:00",
            finished_utc="2026-12-03T00:00:00.001+00:00",
            elapsed_s=0.001,
        )
        for row in _latest_rows(rows)
    ]
    _rows_file(output_dir / "calls.jsonl", rows)
    return rows, meter.measured_usd


def _make_fixture() -> None:
    for name in ("archive", "cross_pollination_main", "prompt_trim_trimmed", "variants"):
        (FIXTURE_ROOT / name).mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as temporary_directory:
        fake_round = write_fake_round(Path(temporary_directory))
        performance_rows = json.loads(fake_round.perf_path.read_text())
        for row in performance_rows:
            if row["question_id"] == 105:
                row.update(
                    {
                        "title": "Multiple choice fixture",
                        "type": "multiple_choice",
                        "resolution_raw": "A",
                        "resolution_parsed": "A",
                        "our_prob_yes": None,
                        "our_forecast_values": [0.4, 0.3, 0.3],
                        "options": ["A", "B", "C"],
                    }
                )
        fake_round.perf_path.write_text(json.dumps(performance_rows))

        def fetch(post_id: int, question_id: int) -> MetaculusQuestion | list[MetaculusQuestion]:
            fetched = (
                _question(105, post_id, "multiple_choice", "Multiple choice fixture")
                if question_id == 105
                else fake_round.fetch(post_id, question_id)
            )
            if isinstance(fetched, list):
                return [question.model_copy(update={"date_accessed": FIXTURE_TIME}) for question in fetched]
            question = fetched.model_copy(update={"date_accessed": FIXTURE_TIME})
            if question_id in COMPACT_CDF_SIZES:
                question = question.model_copy(update={"cdf_size": COMPACT_CDF_SIZES[question_id]})
            return question

        manifest = build_manifest(
            fake_round.perf_path,
            fake_round.archive_dir,
            leak_cutoff=date.fromisoformat("2026-09-17"),
            newest_model_release=date.fromisoformat("2026-10-17"),
            event_map=None,
            fetch=fetch,
        )
        manifest = replace(
            manifest,
            created_utc=FIXTURE_TIME.isoformat(),
            perf_json="tests/fixtures/backtest_legacy/perf.json",
            archive_dir="tests/fixtures/backtest_legacy/archive",
            questions=[entry for entry in manifest.questions if entry.question_id in QUESTION_IDS],
            type_quota=TYPE_COUNTS,
        )
        selected_ids = {entry.question_id for entry in manifest.questions}
        if len(selected_ids) != 6:
            raise ValueError(f"fixture manifest contains {len(selected_ids)} questions, expected 6")
        for question_id in selected_ids:
            shutil.copy2(fake_round.archive_dir / f"{question_id}.json", FIXTURE_ROOT / "archive")
        shutil.copy2(fake_round.perf_path, FIXTURE_ROOT / "perf.json")

    cross_dir = FIXTURE_ROOT / "cross_pollination_main"
    trim_dir = FIXTURE_ROOT / "prompt_trim_trimmed"
    for directory in (cross_dir, trim_dir):
        write_manifest(manifest, directory / "manifest.json")
    archive_dir = REPO_ROOT / manifest.archive_dir
    current_contexts = build_contexts(manifest, archive_dir)
    current_rows, measured_usd = asyncio.run(_run(current_contexts, MAIN_RUN, cross_dir, arm_salt="production_prompt"))
    run_meta = {
        "models": [{"label": model.label, "batch_api": False} for model in BENCH_MODELS],
        "measured_usd": measured_usd,
    }
    (cross_dir / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    cross_report.write_outputs(cross_dir, current_rows, manifest, run_meta)

    trimmed_contexts = build_contexts(manifest, archive_dir, render=trimmed_prompt)
    trimmed_rows, trim_measured_usd = asyncio.run(
        _run(trimmed_contexts, RunConfig(1, (), 0, full_answers_first=False), trim_dir, arm_salt="trimmed_prompt")
    )
    trim_meta = {
        "models": {model.label: {"label": model.label, "batch_api": False} for model in BENCH_MODELS},
        "measured_usd": trim_measured_usd,
    }
    (trim_dir / "run.json").write_text(json.dumps(trim_meta, indent=2) + "\n")
    trim_results = trim_report.build_results(
        manifest=manifest,
        current_rows=current_rows,
        trimmed_rows=trimmed_rows,
        models=[model.label for model in BENCH_MODELS],
        seed=20261201,
    )
    trim_report.write_outputs(trim_dir, trim_results)

    for directory in (cross_dir, trim_dir):
        _compact_json(directory / "manifest.json")
        _compact_json(directory / "run.json")
        _compact_json(directory / "results.json")

    variants = FIXTURE_ROOT / "variants"
    manifest_payload = json.loads((cross_dir / "manifest.json").read_text())
    manifest_payload.pop("type_quota")
    (variants / "manifest_without_type_quota.json").write_text(json.dumps(manifest_payload) + "\n")
    run_payload = json.loads((cross_dir / "run.json").read_text())
    for model in run_payload["models"]:
        model.pop("batch_api")
    (variants / "run_without_batch_api.json").write_text(json.dumps(run_payload) + "\n")
    batch_rows = [
        {
            "event": "intent",
            "intent_id": "intent-1",
            "model_label": "deepseek",
            "custom_ids": ["call-1"],
            "estimate": 0.01,
        },
        {"event": "rejected", "intent_id": "intent-2", "model_label": "deepseek"},
        {"event": "failed", "batch_id": "batch-failed", "model_label": "deepseek", "error": "upstream failure"},
        {
            "event": "completed",
            "batch_id": "batch-complete",
            "model_label": "deepseek",
            "custom_ids": ["call-2"],
            "cost": 0.02,
        },
    ]
    (variants / "batches.jsonl").write_text("".join(json.dumps(row) + "\n" for row in batch_rows))


if __name__ == "__main__":
    _make_fixture()
