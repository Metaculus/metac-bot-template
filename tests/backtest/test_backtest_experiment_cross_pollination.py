from dataclasses import replace
from pathlib import Path

from metaculus_bot.backtest.experiments.cross_pollination import PEERS_FORECASTS_ARM, PEERS_FULL_ARM, SECOND_LOOK_ARM
from metaculus_bot.backtest.legacy import convert_legacy_run
from metaculus_bot.backtest.manifest import build_contexts, load_manifest
from metaculus_bot.backtest.models import CHEAP_MODELS
from metaculus_bot.backtest.run_dir import load_rows, row_key
from metaculus_bot.backtest.runner import plan_round


def test_update_requests_match_legacy_digests(tmp_path: Path) -> None:
    fixture = Path("tests/fixtures/backtest_legacy")
    out = tmp_path / "converted"
    convert_legacy_run(fixture / "cross_pollination_main", None, out)
    manifest = load_manifest(out / "manifest.json")
    contexts = build_contexts(manifest, Path(manifest.archive_dir))
    rows = {row_key(row): row for row in load_rows(out / "calls.jsonl")}
    for arm in (PEERS_FULL_ARM, PEERS_FORECASTS_ARM, SECOND_LOOK_ARM):
        result = plan_round(contexts, [arm], CHEAP_MODELS, rows)
        assert not result.calls
        assert result.reused > 0
    for row in list(rows.values()):
        if row.arm == "production_prompt" and row.model == "haiku":
            extra = replace(row, model="sonnet")
            rows[row_key(extra)] = extra
    for arm in (PEERS_FULL_ARM, PEERS_FORECASTS_ARM, SECOND_LOOK_ARM):
        result = plan_round(contexts, [arm], CHEAP_MODELS, rows)
        assert not result.calls
        assert result.reused > 0
