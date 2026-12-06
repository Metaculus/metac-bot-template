"""Checks report fields and numeric rows produced from performance records."""

from __future__ import annotations

from typing import Any

import numpy as np

from metaculus_bot import performance_analysis
from tests.performance_analysis_fakes import _binary_record, _numeric_record


def _parse_report(report: str) -> dict[str, dict[str, Any]]:
    sections: dict[str, dict[str, Any]] = {"": {"fields": {}, "tables": []}}
    current = sections[""]

    for line in report.splitlines():
        if line.startswith("## "):
            current = {"fields": {}, "tables": []}
            sections[line[3:]] = current
        elif line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if all(set(cell) <= {"-", ":", " "} for cell in cells):
                continue
            current["tables"].append(cells)
        elif line.startswith("**") and ":**" in line:
            label, value = line[2:].split(":**", maxsplit=1)
            current["fields"][label] = value.strip()
        elif line.startswith("- ") and ":" in line:
            label, value = line[2:].split(":", maxsplit=1)
            current["fields"][label] = value.strip()

    return sections


class TestGenerateReport:
    @staticmethod
    def _mc_record(post_id: int, log_score: float) -> dict:
        return {
            "post_id": post_id,
            "type": "multiple_choice",
            "mc_log_score": log_score,
            "resolution_parsed": "B",
            "options": ["A", "B"],
            "our_forecast_values": [0.3, 0.7],
            "brier_score": None,
            "log_score": None,
            "numeric_log_score": None,
            "per_model_forecasts": {},
            "metadata": {"category": None},
        }

    def test_empty_dataset_has_no_metric_sections(self):
        sections = _parse_report(performance_analysis.generate_report([]))

        assert sections[""]["fields"]["Total questions"] == "0"
        assert set(sections) == {""}

    def test_type_counts_are_preserved_as_data(self):
        data = [
            _binary_record(1, 0.7, True),
            self._mc_record(2, -0.5),
            _numeric_record(3, list(np.linspace(0.0, 1.0, 201)), 50.0),
        ]
        sections = _parse_report(performance_analysis.generate_report(data))
        type_counts = {key: int(value) for key, value in sections[""]["fields"].items() if key != "Total questions"}

        assert int(sections[""]["fields"]["Total questions"]) == len(data)
        assert type_counts == {"binary": 1, "multiple_choice": 1, "numeric": 1}

    def test_binary_summary_and_calibration_rows_preserve_numeric_results(self):
        data = [_binary_record(1, 0.7, True), _binary_record(2, 0.2, False)]
        binary = _parse_report(performance_analysis.generate_report(data))["Binary Questions"]
        fields = binary["fields"]
        tables = binary["tables"]

        assert int(fields["Count"]) == 2
        assert float(fields["Mean Brier"]) == 0.065
        assert float(fields["Direction Accuracy"].removesuffix("%")) == 100.0
        assert float(fields["Base Rate"].removesuffix("%")) == 50.0
        assert sum(int(row[-1]) for row in tables[1:]) == 2

    def test_per_model_table_preserves_each_members_score(self):
        data = [
            _binary_record(1, 0.7, True, per_model={"model-a": "70.0%", "model-b": "60.0%"}),
            _binary_record(2, 0.2, False, per_model={"model-a": "20.0%", "model-b": "30.0%"}),
        ]
        table = _parse_report(performance_analysis.generate_report(data))["Per-Model Binary Scores"]["tables"]
        scores = {row[0]: float(row[1]) for row in table[1:]}

        assert scores["model-a"] == 0.065
        assert scores["model-b"] == 0.125

    def test_numeric_histogram_counts_the_point_reading(self):
        data = [_numeric_record(1, list(np.linspace(0.0, 1.0, 201)), 50.0)]
        table = _parse_report(performance_analysis.generate_report(data))["Numeric Questions"]["tables"]
        counts = [int(row[-1]) for row in table[1:]]

        assert sum(counts) == 1
        assert max(counts) == 1

    def test_mc_summary_preserves_accuracy_probability_and_log_score(self):
        multiple_choice = _parse_report(performance_analysis.generate_report([self._mc_record(1, -0.5)]))[
            "Multiple Choice Questions"
        ]["fields"]

        assert float(multiple_choice["Accuracy (top pick correct)"].removesuffix("%")) == 100.0
        assert float(multiple_choice["Mean Prob on Correct"]) == 0.7
        assert float(multiple_choice["Mean MC Log Score"]) == -0.5
