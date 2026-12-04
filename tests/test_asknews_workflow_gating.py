"""AskNews runs only in the main tournament workflow; Mantic and Metaculus Cup have it switched off."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

_WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / ".github" / "workflows"
_ASKNEWS_CREDENTIAL_VARIABLES = ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET")


def _run_bot_environment(workflow_name: str) -> dict[str, Any]:
    workflow = yaml.safe_load((_WORKFLOWS_DIR / workflow_name).read_text())
    run_bot_steps = [step for job in workflow["jobs"].values() for step in job["steps"] if step.get("id") == "run_bot"]
    assert len(run_bot_steps) == 1
    return run_bot_steps[0]["env"]


@pytest.mark.parametrize("workflow_name", ["run_bot_on_mantic.yaml", "run_bot_on_metaculus_cup.yaml"])
def test_asknews_is_off_for_mantic_and_cup(workflow_name: str) -> None:
    environment = _run_bot_environment(workflow_name)

    assert environment["RESEARCH_PROVIDER"] == "none"
    assert not [name for name in environment if name.startswith("ASKNEWS_")]


def test_asknews_stays_on_for_the_tournament() -> None:
    environment = _run_bot_environment("run_bot_on_tournament.yaml")

    assert "RESEARCH_PROVIDER" not in environment
    assert all(variable in environment for variable in _ASKNEWS_CREDENTIAL_VARIABLES)
