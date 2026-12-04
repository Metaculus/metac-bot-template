from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from metaculus_bot.backtest import runner
from metaculus_bot.backtest.experiment import ArmRequest, ArmSkip
from metaculus_bot.backtest.experiments import section_strip as bundle
from metaculus_bot.backtest.experiments.prompt_trim import production_prompt_arm
from metaculus_bot.backtest.manifest import build_contexts, load_manifest
from metaculus_bot.backtest.models import model_by_label

FIRST_PASS = "## News Articles (AskNews)\nFirst-pass evidence.\n\n---\n\n## Native Search\nMore evidence."
V1_BODY = "### Gap 1: What is the latest count?\n*Why it matters:* it decides the bin.\n\n- 4,173 cases as of July 24."
V2_BODY = '### ⚠ Corrections to the briefing\nClaim: none.\n\n### Latest count\n- [fetched] 4,173 cases. "quote"'
SEP, V1H, V2H = bundle.SECTION_SEPARATOR, bundle.V1_SECTION_HEADER, bundle.V2_SECTION_HEADER


def bundle_text(first: str = FIRST_PASS, v1: str = V1_BODY, v2: str = V2_BODY) -> str:
    return f"{first}{SEP}{V1H}\n\n{v1}{SEP}{V2H}\n\n{v2}"


class TestSectionStripping:
    def test_each_arm_loses_exactly_the_named_section(self) -> None:
        sections = bundle.split_bundle(bundle_text())
        arms = bundle.arm_texts(sections)

        assert arms["full"] == bundle_text()
        assert arms["minus_both"] == FIRST_PASS
        assert arms["minus_v1"] == FIRST_PASS + sections.v2_block
        assert arms["minus_v2"] == FIRST_PASS + sections.v1_block
        assert V1H not in arms["minus_v1"]
        assert V1_BODY not in arms["minus_v1"]
        assert V2H not in arms["minus_v2"]
        assert V2_BODY not in arms["minus_v2"]
        # The separator also sits between first-pass providers, so the cut keys on the headers, never on it.
        assert SEP in arms["minus_both"]
        assert list(arms) == list(bundle.ARMS)

    def test_the_blocks_carry_their_own_separator_and_header(self) -> None:
        sections = bundle.split_bundle(bundle_text())

        assert sections.v1_block.startswith(SEP + V1H)
        assert sections.v2_block.startswith(SEP + V2H)
        assert sections.v2_block.endswith(V2_BODY)

    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            (bundle_text(v1=V1_BODY + "\n" + V2H), "exactly one"),
            (FIRST_PASS + SEP + V2H + "\n\n" + V2_BODY, "exactly one"),
            (bundle_text().replace(SEP + V1H, "\n" + V1H), "separator"),
            (f"{FIRST_PASS}{SEP}{V2H}\n\n{V2_BODY}{SEP}{V1H}\n\n{V1_BODY}", "precede"),
        ],
        ids=["duplicate-v2-header", "missing-v1", "v1-without-separator", "v2-before-v1"],
    )
    def test_a_malformed_bundle_is_refused(self, text: str, reason: str) -> None:
        with pytest.raises(ValueError, match=reason):
            bundle.split_bundle(text)


def test_section_strip_requests() -> None:
    manifest = load_manifest(Path("tests/fixtures/backtest_legacy/cross_pollination_main/manifest.json"))
    context = replace(build_contexts(manifest, Path(manifest.archive_dir))[0], research=bundle_text())
    model = model_by_label("haiku")
    arms = bundle.SECTION_STRIP.arms
    full = runner._request(context, arms[0], model, 1, parents={})
    assert full == runner._request(context, production_prompt_arm(3), model, 1, parents={})
    stripped = runner._request(context, arms[1], model, 1, parents={})
    assert isinstance(stripped, ArmRequest)
    assert V1_BODY not in stripped.messages[0]["content"][0]["text"]
    assert V2_BODY in stripped.messages[0]["content"][0]["text"]
    absent = replace(context, research=FIRST_PASS + SEP + V2H + "\n\n" + V2_BODY)
    assert runner._request(absent, arms[1], model, 1, parents={}) == ArmSkip("skipped_not_applicable")
    assert isinstance(runner._request(absent, arms[2], model, 1, parents={}), ArmRequest)


@pytest.mark.parametrize(
    ("research", "expected_skips"),
    [
        (FIRST_PASS, {"minus_gap_fill_v1", "minus_gap_fill_v2", "minus_both_gap_fills"}),
        (FIRST_PASS + SEP + V1H + "\n\nv1", {"minus_gap_fill_v2", "minus_both_gap_fills"}),
        (FIRST_PASS + SEP + V2H + "\n\nv2", {"minus_gap_fill_v1", "minus_both_gap_fills"}),
        (bundle_text(), set()),
    ],
)
def test_arm_applicability(research: str, expected_skips: set[str]) -> None:
    manifest = load_manifest(Path("tests/fixtures/backtest_legacy/cross_pollination_main/manifest.json"))
    context = replace(build_contexts(manifest, Path(manifest.archive_dir))[0], research=research)
    model = model_by_label("haiku")
    skipped = {
        arm.name
        for arm in bundle.SECTION_STRIP.arms
        if runner._request(context, arm, model, 1, parents={}) == ArmSkip("skipped_not_applicable")
    }
    assert skipped == expected_skips


@pytest.mark.parametrize(
    ("arm_name", "expected_research"),
    [
        ("minus_gap_fill_v1", FIRST_PASS + SEP + V2H + "\n\n" + V2_BODY),
        ("minus_gap_fill_v2", FIRST_PASS + SEP + V1H + "\n\n" + V1_BODY),
        ("minus_both_gap_fills", FIRST_PASS),
    ],
)
def test_strip_changes_only_the_selected_sections(arm_name: str, expected_research: str) -> None:
    manifest = load_manifest(Path("tests/fixtures/backtest_legacy/cross_pollination_main/manifest.json"))
    context = replace(build_contexts(manifest, Path(manifest.archive_dir))[0], research=bundle_text())
    model = model_by_label("haiku")
    arm = next(arm for arm in bundle.SECTION_STRIP.arms if arm.name == arm_name)
    actual = runner._request(context, arm, model, 1, parents={})
    expected = runner._request(
        replace(context, research=expected_research), production_prompt_arm(3), model, 1, parents={}
    )
    assert actual == expected
