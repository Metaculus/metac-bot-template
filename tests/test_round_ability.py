"""Round ability uses only the round's Metaculus questions and stays opt-in."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from metaculus_bot.performance_analysis import model_ability, round_ability
from metaculus_bot.performance_analysis.round_dataset import DegradedCohort, RoundDataset, RoundSpec


@pytest.fixture
def dataset(tmp_path: Path) -> RoundDataset:
    spec = RoundSpec(
        tmp_path / "round", "current", tmp_path / "prior", "prior", tmp_path / "telemetry", "cup", (), (), ()
    )
    records = [{"question_id": i, "type": "binary", "config_era": "era"} for i in range(1, 21)]
    return RoundDataset(spec, records, [], DegradedCohort([], set(), set(), set()), {}, [], [], {})


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "index"
    directory.mkdir()
    forecasts = [
        {
            "forecast_key": f"metaculus:{i}",
            "question_id": i,
            "title": str(i),
            "submitted_at": "2026-08-01T00:00:00Z",
            "actual_resolve_time": "2026-09-01T00:00:00Z",
            "config_era": "era",
            "options": None,
        }
        for i in range(1, 22)
    ]
    members = [
        {
            "forecast_key": forecast["forecast_key"],
            "platform": "metaculus",
            "question_type": "binary",
            "model": model,
            "role": "member",
            "rankable": True,
            "own_score": 1.0,
            "prob_on_outcome": probability,
        }
        for forecast in forecasts
        for model, probability in (("first", 0.7), ("second", 0.6))
    ]
    forecasts.append(dict(forecasts[0], forecast_key="mantic:1"))
    members.append(dict(members[0], forecast_key="mantic:1", platform="mantic", model="other"))
    pd.DataFrame(forecasts).to_parquet(directory / "forecasts.parquet")
    pd.DataFrame(members).to_parquet(directory / "members.parquet")
    return directory


class TestRoundAbility:
    def test_loader_excludes_mantic_before_preparation(self, index_dir: Path) -> None:
        rows = model_ability.load_member_rows(index_dir)
        assert set(rows["platform"]) == {"metaculus"}
        assert len(model_ability.prepare_ability_data(rows).scores) == 42

    def test_default_does_not_read_or_fit(self, dataset: RoundDataset, monkeypatch: pytest.MonkeyPatch) -> None:
        load = Mock(side_effect=AssertionError("must not read"))
        monkeypatch.setattr(model_ability, "load_member_rows", load)
        assert round_ability.fit_round_ability(dataset) is None
        assert not dataset.spec.round_dir.exists()

    def test_selected_index_fits_only_round_questions(
        self, dataset: RoundDataset, index_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fit = Mock(return_value=object())
        write = Mock(return_value={"questions": 20})
        monkeypatch.setattr(model_ability, "fit_ability", fit)
        monkeypatch.setattr(model_ability, "write_outputs", write)
        summary = round_ability.fit_round_ability(dataset, index_dir=index_dir, spec=model_ability.Spec.POOLED, draws=4)
        data = fit.call_args.args[0]
        assert len(data.scores) == 40
        assert set(data.rows["question_id"]) == set(range(1, 21))
        assert data.rows.loc[data.rows["model"] == "first", "score"].iloc[0] == pytest.approx(
            model_ability.binary_score_on_outcome(np.array([0.7]))[0] * np.log(2)
        )
        assert fit.call_args.kwargs["draws"] == 4
        assert write.call_args.args[2] == dataset.spec.round_dir / "model_ability"
        assert summary is not None
        assert summary["round_coverage"]["index_questions_outside_round"] == 1
        assert (dataset.spec.round_dir / "model_ability" / "summary.json").is_file()

    def test_mismatched_index_fails_before_sampling(
        self, dataset: RoundDataset, index_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        changed = [dict(record, config_era="different") for record in dataset.records]
        fit = Mock()
        monkeypatch.setattr(model_ability, "fit_ability", fit)
        with pytest.raises(ValueError, match=r".+"):
            round_ability.fit_round_ability(replace(dataset, records=changed), index_dir=index_dir)
        fit.assert_not_called()

    def test_missing_member_coverage_remains_visible(
        self, dataset: RoundDataset, index_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records = [
            *dataset.records,
            {"question_id": 99, "type": "binary", "config_era": "era"},
            {"question_id": 100, "platform": "mantic", "type": "binary", "config_era": "era"},
        ]
        monkeypatch.setattr(model_ability, "fit_ability", Mock(return_value=object()))
        monkeypatch.setattr(model_ability, "write_outputs", Mock(return_value={}))
        summary = round_ability.fit_round_ability(replace(dataset, records=records), index_dir=index_dir)
        assert summary is not None
        coverage = summary["round_coverage"]
        assert coverage["metaculus_round_questions"] == 21
        assert coverage["round_questions_with_rankable_members"] == 20
        assert coverage["round_questions_without_rankable_members"] == ["99"]

    def test_no_matching_members_fails_before_sampling(
        self, dataset: RoundDataset, index_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fit = Mock()
        monkeypatch.setattr(model_ability, "fit_ability", fit)
        with pytest.raises(ValueError, match=r".+"):
            round_ability.fit_round_ability(replace(dataset, records=[]), index_dir=index_dir)
        fit.assert_not_called()
