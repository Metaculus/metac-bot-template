"""Per-member numeric interval coverage grouped by forecast configuration era."""

from __future__ import annotations

import pytest

from metaculus_bot.performance_analysis.width_monitor import compute_member_interval_coverage


def _record(*, resolution: float | str, timestamp: str | None, members: dict[str, list[list[float]]]) -> dict:
    return {
        "type": "numeric",
        "question_id": 123,
        "bot_comment_created_at": timestamp,
        "resolution_parsed": resolution,
        "scaling": {"range_min": 0.0, "range_max": 100.0, "continuous_range": [float(i) / 2 for i in range(201)]},
        "open_lower_bound": False,
        "open_upper_bound": False,
        "our_forecast_values": [float(i) / 200 for i in range(201)],
        "per_model_numeric_percentiles": members,
    }


class TestMemberIntervalCoverage:
    @pytest.mark.parametrize(
        ("resolution", "expected"),
        [(2.0, 1.0), (98.0, 1.0), (1.9, 0.0), (98.1, 0.0)],
    )
    def test_declared_endpoints_are_included(self, resolution: float, expected: float) -> None:
        row = _record(
            resolution=resolution,
            timestamp="2026-08-01T00:00:00Z",
            members={"member-a": [[5, 2], [95, 98]]},
        )
        result = next(result for result in compute_member_interval_coverage([row]) if result.era == "all")
        assert result.coverage == expected

    @pytest.mark.parametrize(
        ("resolution", "percentiles", "expected"),
        [
            ("below_lower_bound", [[0, -10], [10, 0], [100, 110]], 1.0),
            ("below_lower_bound", [[0, -5], [10, 5], [100, 110]], 0.0),
            ("above_upper_bound", [[0, -10], [90, 100], [100, 110]], 1.0),
            ("above_upper_bound", [[0, -10], [90, 95], [100, 105]], 0.0),
        ],
    )
    def test_out_of_range_uses_interpolated_declared_interval(
        self, resolution: str, percentiles: list[list[float]], expected: float
    ) -> None:
        row = _record(resolution=resolution, timestamp="2026-08-01T00:00:00Z", members={"member-a": percentiles})
        result = next(result for result in compute_member_interval_coverage([row]) if result.era == "all")
        assert result.coverage == expected

    def test_coverage_uses_each_members_own_5th_to_95th_interval_and_era(self) -> None:
        data = [
            _record(
                resolution=50.0,
                timestamp="2026-08-01T00:00:00Z",
                members={
                    "member-a": [[5, 10], [50, 50], [95, 90]],
                    "member-b": [[5, 60], [50, 70], [95, 80]],
                },
            ),
            _record(
                resolution=50.0,
                timestamp="2026-08-02T00:00:00Z",
                members={"member-a": [[5, 10], [95, 90]]},
            ),
        ]

        rows = {(row.era, row.model): row for row in compute_member_interval_coverage(data)}

        era = "ts_anchor (sharpen)"
        assert rows[(era, "member-a")].n == 2
        assert rows[(era, "member-a")].coverage == pytest.approx(1.0)
        assert rows[(era, "member-b")].n == 1
        assert rows[(era, "member-b")].coverage == pytest.approx(0.0)
        assert rows[("all", "member-a")].coverage == pytest.approx(1.0)

    def test_out_of_range_resolution_uses_the_pit_interval_intersection_rule(self) -> None:
        row = _record(
            resolution="above_upper_bound",
            timestamp="2026-08-01T00:00:00Z",
            members={"member-a": [[5, 10], [50, 50], [95, 90]]},
        )
        row["open_upper_bound"] = True
        row["our_forecast_values"] = [0.90] * 201

        (coverage,) = [
            result for result in compute_member_interval_coverage([row]) if result.era == "ts_anchor (sharpen)"
        ]
        assert coverage.coverage == pytest.approx(0.0)

    def test_incomplete_interval_anchors_are_not_extrapolated(self) -> None:
        row = _record(
            resolution=50.0,
            timestamp="2026-08-01T00:00:00Z",
            members={"member-a": [[10, 20], [90, 80]]},
        )

        assert compute_member_interval_coverage([row]) == []

    def test_excluded_questions_are_counted_without_entering_coverage(self) -> None:
        rows = [
            _record(
                resolution=50.0,
                timestamp="2026-08-01T00:00:00Z",
                members={"member-a": [[5, 10], [95, 90]]},
            ),
            {
                **_record(
                    resolution=80.0,
                    timestamp="2026-08-01T00:00:00Z",
                    members={"member-a": [[5, 10], [95, 90]]},
                ),
                "question_id": 124,
            },
        ]

        row = next(row for row in compute_member_interval_coverage(rows, frozenset({"123"})) if row.era != "all")
        assert (row.n, row.n_excluded) == (1, 1)
        assert row.coverage == pytest.approx(1.0)
