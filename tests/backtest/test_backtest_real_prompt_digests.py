"""Verify the saved draws against prompts rebuilt from each converted real run."""

from pathlib import Path

import pytest

from metaculus_bot.backtest.experiment import ArmRequest
from metaculus_bot.backtest.experiments.cross_pollination import PEERS_FORECASTS_ARM, PEERS_FULL_ARM, SECOND_LOOK_ARM
from metaculus_bot.backtest.experiments.prompt_trim import PROMPT_TRIM
from metaculus_bot.backtest.manifest import build_contexts, load_manifest
from metaculus_bot.backtest.model_call import message_sha256
from metaculus_bot.backtest.models import CHEAP_MODELS, model_by_label
from metaculus_bot.backtest.run_dir import load_rows, row_key
from metaculus_bot.backtest.runner import _request, plan_round


@pytest.mark.parametrize("name", ["november", "july", "bonus"])
def test_real_saved_prompt_digests(name: str) -> None:
    path = Path("scratch/backtest_runs") / f"task_56_7_{name}_converted_v2"
    if not path.exists():
        pytest.skip("converted real run is not on this machine")
    manifest = load_manifest(path / "manifest.json")
    contexts = build_contexts(manifest, Path(manifest.archive_dir))
    by_question = {context.entry.question_id: context for context in contexts}
    saved = {row_key(row): row for row in load_rows(path / "calls.jsonl")}
    arms = {arm.name: arm for arm in PROMPT_TRIM.arms}
    for row in saved.values():
        if row.arm not in arms or row.status != "scored":
            continue
        request = _request(by_question[row.question_id], arms[row.arm], model_by_label(row.model), row.draw, parents={})
        assert isinstance(request, ArmRequest)
        assert message_sha256(request.messages) == row.prompt_sha256
    for arm in (PEERS_FULL_ARM, PEERS_FORECASTS_ARM, SECOND_LOOK_ARM):
        if any(row.arm == arm.name for row in saved.values()):
            result = plan_round(contexts, [arm], CHEAP_MODELS, saved)
            assert not result.calls
