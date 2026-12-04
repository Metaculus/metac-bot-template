"""The retired first pass must not be available to the research pipeline."""

import importlib

from metaculus_bot.research import targeted
from metaculus_bot.research.gap_fill_stages import GapFillOutcome


class TestGapFillRetirement:
    def test_cli_entry_modules_import(self):
        assert importlib.import_module("metaculus_bot.cli")
        assert importlib.import_module("main")

    def test_targeted_search_remains_for_stacking(self):
        assert callable(targeted.extract_disagreement_crux)
        assert callable(targeted.run_targeted_search)
        assert not hasattr(targeted, "run_gap_fill_pass")

    def test_outcome_has_no_v1_counter(self):
        assert "v1_errors" not in GapFillOutcome.__dataclass_fields__
