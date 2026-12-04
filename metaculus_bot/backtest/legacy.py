"""Convert saved legacy bench runs to the shared run directory format."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.cp_benchmarking.benchmark_for_bot import BenchmarkForBot
from forecasting_tools.data_models.numeric_report import NumericDistribution
from forecasting_tools.data_models.questions import DiscreteQuestion, MetaculusQuestion, OutOfBoundsResolution

from metaculus_bot.backtest.ensemble import score_forecast
from metaculus_bot.backtest.manifest import (
    Manifest,
    ManifestQuestion,
    _question_type,
    default_event_key,
    fetch_question,
    prepare_question_for_backtest,
    write_manifest,
)
from metaculus_bot.backtest.model_call import CallKey, custom_id
from metaculus_bot.backtest.models import model_by_label
from metaculus_bot.backtest.reply_scoring import Resolution, resolve_mc_option
from metaculus_bot.backtest.run_dir import CallRow, append_row, write_run_meta
from metaculus_bot.backtest.runner import _model_metadata

LEGACY_REPORT_KEY_RENAMES = {"current": "reference", "trimmed": "treatment"}

LEGACY_STAGE_TO_ARM = {
    "first": "production_prompt",
    "peers_full": "peers_full",
    "peers_forecasts": "peers_forecasts",
    "second_look": "second_look",
}


def _records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _validate_journal(directory: Path, rows: list[dict[str, Any]]) -> None:
    replies = {
        custom_id(CallKey(row["question_id"], row["stage"], row["model"], row["draw"]), row["prompt_sha256"])
        for row in rows
        if row.get("reply_text") is not None
    }
    intents: set[str] = set()
    pending: set[str] = set()
    for record in _records(directory / "batches.jsonl"):
        event = record.get("event")
        if event == "intent":
            intents.add(record["intent_id"])
        elif event == "rejected":
            intents.discard(record["intent_id"])
        elif event == "failed":
            pending.discard(record["batch_id"])
        elif event == "completed":
            pending.discard(record["batch_id"])
            missing = set(record["custom_ids"]) - replies
            if missing:
                raise ValueError(f"completed batch has {len(missing)} unsaved replies: {directory}")
        elif "batch_id" in record and "estimate" in record:
            intents.discard(record["intent_id"])
            pending.add(record["batch_id"])
    if intents or pending:
        raise ValueError(f"unresolved batch journal in {directory}")


def _metadata_models(value: Any) -> dict[str, dict[str, Any]]:
    if isinstance(value, list):
        value = {model["label"]: model for model in value}
    result = {}
    for label, legacy in value.items():
        current = _model_metadata(model_by_label(label), legacy.get("batch_api", False))
        result[label] = {key: legacy.get(key, default) for key, default in current.items()}
    return result


def _forecaster_spend(metadata: list[dict[str, Any]], source_rows: list[list[dict[str, Any]]]) -> dict[str, float]:
    forecaster: dict[str, float] = defaultdict(float)
    for meta, rows in zip(metadata, source_rows, strict=True):
        if "forecaster_usd" in meta:
            for model, amount in meta["forecaster_usd"].items():
                forecaster[model] += amount
        else:
            latest = {(r["question_id"], r["stage"], r["model"], r["draw"]): r for r in rows}
            for row in latest.values():
                forecaster[row["model"]] += row.get("cost_usd") or 0.0
    return dict(forecaster)


def convert_legacy_run(cross_pollination_dir: Path, prompt_trim_dir: Path | None, out_dir: Path) -> None:
    """Write a version 2 copy after checking every legacy batch is recoverable."""
    if out_dir.exists():
        raise FileExistsError(out_dir)
    sources = [cross_pollination_dir] + ([prompt_trim_dir] if prompt_trim_dir is not None else [])
    source_rows = [_records(source / "calls.jsonl") for source in sources]
    metadata = [json.loads((source / "run.json").read_text(encoding="utf-8")) for source in sources]
    for source, rows in zip(sources, source_rows, strict=True):
        _validate_journal(source, rows)
    converted: list[CallRow] = []
    arms: dict[str, dict[str, Any]] = {}
    for index, (rows, meta) in enumerate(zip(source_rows, metadata, strict=True)):
        models = _metadata_models(meta.get("models", {}))
        models.update(_metadata_models(meta.get("prompt_trim_models", {})))
        for original in rows:
            row = dict(original)
            stage = row.pop("stage")
            arm = "trimmed_prompt" if index and stage == "first" else LEGACY_STAGE_TO_ARM[stage]
            extra = {key: row.pop(key, None) for key in ("peer_order", "correction_kind")}
            converted.append(CallRow(**row, arm=arm, extra=extra))
            arm_meta = arms.setdefault(arm, {"draws": 0, "models": {}})
            arm_meta["draws"] = max(arm_meta["draws"], row["draw"])
            arm_meta["models"][row["model"]] = models[row["model"]]
    participants = {
        arm: [
            model for model in ("haiku", "deepseek", "glm") if any(r.arm == arm and r.model == model for r in converted)
        ]
        for arm in ("peers_full", "peers_forecasts", "second_look")
        if arm in arms
    }
    forecaster = _forecaster_spend(metadata, source_rows)
    out_dir.mkdir(parents=True)
    shutil.copyfile(cross_pollination_dir / "manifest.json", out_dir / "manifest.json")
    for row in converted:
        append_row(out_dir / "calls.jsonl", row)
    journals = [source / "batches.jsonl" for source in sources if (source / "batches.jsonl").exists()]
    if journals:
        (out_dir / "legacy_batches.jsonl").write_text(
            "".join(path.read_text(encoding="utf-8") for path in journals), encoding="utf-8"
        )
    write_run_meta(
        out_dir,
        {
            "format_version": 2,
            "label": sources[-1].name,
            "arms": arms,
            "participants": participants,
            "invocations": [],
            "spend": {
                "forecaster_usd": dict(forecaster),
                "parser_usd": sum(meta.get("parser_usd", meta.get("parser_usd_this_process", 0)) for meta in metadata),
            },
            "converted_from": [str(source) for source in sources],
            "legacy_model_metadata": [
                {key: meta[key] for key in ("models", "prompt_trim_models") if key in meta} for meta in metadata
            ],
        },
    )


def cache_benchmarker_question(out_dir: Path, post_id: int, question_id: int) -> dict[str, Any]:
    """Fetch a historical question once and retain its API data for later conversions."""
    path = out_dir / "question_cache" / f"{post_id}_{question_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    question = fetch_question(post_id, question_id)
    result = {"qtype": _question_type(question), "question": question.to_json()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def benchmarker_question_ids(source: Path) -> set[tuple[int, int]]:
    """Collect each distinct post and question pair from Benchmarker JSONL files."""
    paths = sorted(source.glob("*.jsonl")) if source.is_dir() else [source]
    pairs: set[tuple[int, int]] = set()
    for path in paths:
        for record in _records(path):
            for report in record["forecast_reports"]:
                question = report["question"]
                pairs.add((int(question["id_of_post"]), int(question["id_of_question"])))
    return pairs


def cache_benchmarker_questions(source: Path, out_dir: Path) -> None:
    """Cache the current API question for every historical question pair."""
    for post_id, question_id in sorted(benchmarker_question_ids(source)):
        cache_benchmarker_question(out_dir, post_id, question_id)


def benchmarker_forecast(question: MetaculusQuestion, prediction: Any) -> float | list[float]:
    """Convert a saved prediction into a scalar, ordered ballot, or CDF."""
    if isinstance(question, BinaryQuestion):
        return float(prediction)
    if isinstance(question, MultipleChoiceQuestion):
        options = {item["option_name"]: float(item["probability"]) for item in prediction["predicted_options"]}
        return [options[option] for option in question.options]
    if isinstance(question, NumericQuestion):
        distribution = NumericDistribution.model_validate(prediction)
        return [float(point.percentile) for point in distribution.get_cdf()]
    raise TypeError(f"unsupported question class {type(question).__name__}")


def benchmarker_model_name(name: str, config: dict[str, Any]) -> str:
    """Derive the same model label used by the historical benchmark analyzer."""
    simple_name = name.strip()
    if simple_name and "|" not in simple_name and " " not in simple_name and len(simple_name.split("-")) <= 3:
        return simple_name
    llms = config.get("llms", {})
    default = llms.get("default") if isinstance(llms, dict) else None
    if isinstance(default, dict) and "model" in default:
        return default["model"].split("/")[-1].split(":")[0]
    forecasters = llms.get("forecasters") if isinstance(llms, dict) else None
    derived = _benchmarker_forecaster_name(forecasters, config)
    if derived is not None:
        return derived
    parts = name.split(" | ")
    if len(parts) >= 3:
        return parts[2]
    return f"model_{hashlib.sha256(name.encode()).hexdigest()[:12]}"


def _benchmarker_forecaster_name(forecasters: Any, config: dict[str, Any]) -> str | None:
    if not forecasters:
        return None
    if len(forecasters) == 1:
        first = forecasters[0]
        if isinstance(first, dict):
            for key in ("original_model", "model"):
                if key in first:
                    return first[key].split("/")[-1].split(":")[0]
        return None
    return _benchmarker_ensemble_name(forecasters, config)


def _benchmarker_ensemble_name(forecasters: list, config: dict[str, Any]) -> str | None:
    families = (("qwen3", "qwen3"), ("glm", "glm"), ("gpt", "gpt5"), ("claude", "claude"), ("deepseek", "deepseek"))
    tokens = []
    for forecaster in forecasters:
        if not isinstance(forecaster, dict):
            continue
        model = forecaster.get("original_model", forecaster.get("model"))
        if model is not None:
            short = model.split("/")[-1]
            tokens.append(next((token for needle, token in families if needle in short), short.split("-")[0]))
    if not tokens:
        return None
    base = "_".join(sorted(set(tokens)))
    strategy = config.get("aggregation_strategy")
    if isinstance(strategy, Enum):
        strategy = strategy.value
    return f"{base}_{strategy}" if isinstance(strategy, str) else base


def benchmarker_resolution(question: MetaculusQuestion) -> tuple[Resolution | None, str | None]:
    """Identify supported resolutions, leaving missing or ambiguous outcomes unscored."""
    raw = question.resolution_string
    if raw is None:
        return None, "missing resolution"
    if isinstance(question, MultipleChoiceQuestion):
        option = resolve_mc_option(raw, question.options)
        return (option, None) if option is not None else (None, f"ambiguous resolution: {raw}")
    resolved = question.typed_resolution
    if isinstance(question, BinaryQuestion) and isinstance(resolved, bool):
        return resolved, None
    if isinstance(question, NumericQuestion) and not isinstance(resolved, bool):
        if isinstance(resolved, (int, float)):
            return float(resolved), None
        if isinstance(resolved, OutOfBoundsResolution):
            return resolved, None
    return None, f"ambiguous resolution: {raw}"


def benchmarker_manifest_entry(question: MetaculusQuestion) -> ManifestQuestion | None:
    """Build a manifest entry only when the API supplied a usable resolution."""
    outcome, reason = benchmarker_resolution(question)
    if reason is not None:
        return None
    assert outcome is not None
    assert question.id_of_question is not None
    assert question.id_of_post is not None
    parsed = outcome.value if isinstance(outcome, OutOfBoundsResolution) else outcome
    prepared = prepare_question_for_backtest(question)
    return ManifestQuestion(
        question_id=question.id_of_question,
        post_id=question.id_of_post,
        qtype=_question_type(question),
        title=question.question_text,
        event_key=default_event_key(question.question_text),
        archive_timestamp=datetime.now(UTC).isoformat(),
        after_release=False,
        n_options=len(question.options) if isinstance(question, MultipleChoiceQuestion) else None,
        resolution_raw=str(question.resolution_string),
        resolution_parsed=parsed,
        api_resolution_string=question.resolution_string,
        resolution_criteria=question.resolution_criteria or "",
        fine_print=question.fine_print or "",
        question_json=prepared.to_json(),
        research_sha256="",
        research_chars=0,
        production_forecast={},
        production_spot_peer_score=None,
    )


def _cached_question(cache: dict[str, Any]) -> MetaculusQuestion:
    classes = {
        "binary": BinaryQuestion,
        "multiple_choice": MultipleChoiceQuestion,
        "numeric": NumericQuestion,
        "discrete": DiscreteQuestion,
    }
    return classes[cache["qtype"]].from_json(cache["question"])


def convert_benchmarker(source: Path, out_dir: Path) -> dict[str, Any]:
    """Convert historical Benchmarker JSONL files to separate format-2 directories."""
    paths = sorted(source.glob("*.jsonl")) if source.is_dir() else [source]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"files": {}, "score": "resolution log score; no spot-peer anchor"}
    for path in paths:
        try:
            summary["files"][path.name] = _convert_benchmarker_file(path, out_dir)
        except (KeyError, ValueError) as exc:
            summary["files"][path.name] = {"error": f"{type(exc).__name__}: {exc}"}
    (out_dir / "conversion_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _convert_benchmarker_file(path: Path, out_dir: Path) -> dict[str, Any]:
    entries: dict[int, ManifestQuestion] = {}
    rows: list[CallRow] = []
    reasons: list[dict[str, Any]] = []
    models: dict[str, dict[str, Any]] = {}
    draws: dict[tuple[int, str], int] = defaultdict(int)
    for record in _records(path):
        config = record["forecast_bot_config"]
        name = BenchmarkForBot.model_construct(**record).name
        model = benchmarker_model_name(name, config)
        models[model] = {}
        for report in record["forecast_reports"]:
            entry, row, reason = _convert_benchmarker_report(report, out_dir, model)
            if entry is None:
                reasons.append(reason)
                continue
            assert row is not None
            entries[entry.question_id] = entry
            draws[(entry.question_id, model)] += 1
            row.draw = draws[(entry.question_id, model)]
            rows.append(row)
    dest = out_dir / path.stem
    dest.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(
        created_utc=datetime.now(UTC).isoformat(),
        perf_json="",
        archive_dir="",
        leak_cutoff_date="",
        newest_model_release_date="",
        questions=list(entries.values()),
    )
    write_manifest(manifest, dest / "manifest.json")
    (dest / "calls.jsonl").write_text(
        "".join(json.dumps(asdict(row), ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    write_run_meta(
        dest,
        {
            "format_version": 2,
            "label": path.stem,
            "arms": {"benchmarker": {"draws": max(draws.values(), default=1), "models": models}},
        },
    )
    return {"scored_rows": len(rows), "questions": len(entries), "unscored": reasons}


def _convert_benchmarker_report(
    report: dict[str, Any], out_dir: Path, model: str
) -> tuple[ManifestQuestion | None, CallRow | None, dict[str, Any]]:
    source = report["question"]
    post_id, question_id = int(source["id_of_post"]), int(source["id_of_question"])
    question = _cached_question(cache_benchmarker_question(out_dir, post_id, question_id))
    entry = benchmarker_manifest_entry(question)
    if entry is None:
        _, reason = benchmarker_resolution(question)
        return None, None, {"post_id": post_id, "question_id": question_id, "reason": reason}
    forecast = benchmarker_forecast(question, report["prediction"])
    resolution, _ = benchmarker_resolution(question)
    assert resolution is not None
    row = CallRow(
        question_id,
        entry.qtype,
        "benchmarker",
        model,
        0,
        "scored",
        "",
        forecast=forecast,
        score=score_forecast(question, resolution, forecast),
        cost_usd=report.get("price_estimate"),
        reply_text=report.get("explanation"),
    )
    return entry, row, {}
