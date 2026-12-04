from __future__ import annotations

import pytest

from metaculus_bot.backtest.experiments import section_strip as bundle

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
