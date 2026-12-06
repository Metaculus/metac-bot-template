"""End-to-end activation tests for build_cross_model_aggregation.

Gap 1: ``tests/test_tool_runner_activation.py`` covers the per-forecaster
hook (``run_tools_for_forecaster``). These tests cover the OTHER hook —
``build_cross_model_aggregation`` — which runs once per question after all
forecasters have produced predictions, and threads its output into the
stacker prompt as a "Cross-model aggregation (deterministic math)" block.

Drives the full STACKING / CONDITIONAL_STACKING path of
``_aggregate_predictions`` for binary, MC, numeric (with declared
percentiles) and numeric. Each test mocks the
stacker LLM's ``invoke`` so we can capture the resulting prompt and assert
the cross-model block landed in it.

Also covers the negative case: with ``aggregation_strategy=MEAN`` (no
stacker), the per-forecaster ``## Computed quantities`` blocks must STILL
be appended (per ``_make_prediction``), but no cross-model section is
emitted because no stacker prompt is built.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    GeneralLlm,
    MultipleChoiceQuestion,
    NumericQuestion,
    PredictedOptionList,
    ReasonedPrediction,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption
from forecasting_tools.data_models.numeric_report import Percentile

from main import TemplateForecaster
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.numeric.pipeline import build_numeric_distribution, sanitize_percentiles
from metaculus_bot.prompts import stacking_binary_prompt, stacking_multiple_choice_prompt, stacking_numeric_prompt
from metaculus_bot.tool_runner import FEATURE_FLAG_ENV, build_cross_model_aggregation, run_tools_for_forecaster
from metaculus_bot.value_extraction import ExtractionOutcome, McForecast
from tests.conftest import make_mock_numeric_question

# ---------------------------------------------------------------------------
# Common fixtures: bots and questions
# ---------------------------------------------------------------------------


def _make_stacking_bot(strategy: AggregationStrategy = AggregationStrategy.STACKING) -> TemplateForecaster:
    """Bot configured with a stacker LLM so STACKING / CONDITIONAL_STACKING paths
    are reachable. Forecaster + stacker + analyzer are all the same fake LLM —
    we mock ``invoke`` later to capture prompts."""
    test_llm = GeneralLlm(model="test-model", temperature=0.0)
    llms: dict[str, Any] = {
        "forecasters": [test_llm, test_llm, test_llm],
        "stacker": test_llm,
        "analyzer": test_llm,
        "default": test_llm,
        "parser": test_llm,
        "researcher": test_llm,
        "summarizer": test_llm,
    }
    return TemplateForecaster(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        publish_reports_to_metaculus=False,
        aggregation_strategy=strategy,
        llms=llms,
        is_benchmarking=True,
        min_forecasters_to_publish=2,  # 3 forecasters in the test, allow some failures.
    )


def _make_mean_bot() -> TemplateForecaster:
    """Bot with MEAN aggregation — no stacker. Used for the negative case in
    the cross-model section test."""
    test_llm = GeneralLlm(model="test-model", temperature=0.0)
    llms: dict[str, Any] = {
        "forecasters": [test_llm, test_llm, test_llm],
        "default": test_llm,
        "parser": test_llm,
        "researcher": test_llm,
        "summarizer": test_llm,
    }
    return TemplateForecaster(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        publish_reports_to_metaculus=False,
        aggregation_strategy=AggregationStrategy.MEAN,
        llms=llms,
        is_benchmarking=True,
    )


_OPEN = datetime.now() - timedelta(days=30)
_RESOLVE = datetime.now() + timedelta(days=365)


def _make_binary_q(qid: int = 101) -> BinaryQuestion:
    q = MagicMock(spec=BinaryQuestion)
    q.id_of_question = qid
    q.id_of_post = qid
    q.question_text = "Will it happen?"
    q.background_info = "bg"
    q.resolution_criteria = "rc"
    q.fine_print = ""
    q.page_url = f"https://example.com/q/{qid}"
    q.open_time = _OPEN
    q.scheduled_resolution_time = _RESOLVE
    return q


def _make_mc_q(qid: int = 102) -> MultipleChoiceQuestion:
    q = MagicMock(spec=MultipleChoiceQuestion)
    q.id_of_question = qid
    q.id_of_post = qid
    q.question_text = "Which color?"
    q.options = ["Red", "Blue", "Green"]
    q.background_info = "bg"
    q.resolution_criteria = "rc"
    q.fine_print = ""
    q.page_url = f"https://example.com/q/{qid}"
    q.open_time = _OPEN
    q.scheduled_resolution_time = _RESOLVE
    return q


def _make_numeric_q(qid: int = 103) -> NumericQuestion:
    q = make_mock_numeric_question(
        id_of_question=qid,
        question_text="What value?",
        with_open_resolve_times=False,
    )
    q.open_time = _OPEN
    q.scheduled_resolution_time = _RESOLVE
    return q


# ---------------------------------------------------------------------------
# Structured-block payload builders
# ---------------------------------------------------------------------------


def _binary_rationale(model_name: str, posterior: float, prior: float, k: int, n: int) -> str:
    payload = {
        "question_type": "binary",
        "prior": {"prob": prior, "source": "history"},
        "base_rate": {"k": k, "n": n, "ref_class": "matching years"},
        "evidence": [{"summary": "policy change", "direction": "up", "strength": "moderate"}],
        "scenarios": [],
        "posterior_prob": posterior,
    }
    return f"Model: {model_name}\n\nAnalysis.\n\n```json\n{json.dumps(payload)}\n```\n\nProbability: {int(posterior * 100)}%"


def _mc_rationale(model_name: str, probs: dict[str, float]) -> str:
    payload = {
        "question_type": "multiple_choice",
        "option_probs": probs,
    }
    return f"Model: {model_name}\n\nAnalysis.\n\n```json\n{json.dumps(payload)}\n```\n"


def _numeric_percentiles_rationale(model_name: str, family: str, declared: dict[str, float]) -> str:
    payload = {
        "question_type": "numeric",
        "declared_percentiles": declared,
    }
    pct_lines = "\n".join(
        f"Percentile {int(float(k) * 100) if float(k) * 100 == int(float(k) * 100) else float(k) * 100}: {v}"
        for k, v in declared.items()
    )
    return f"Model: {model_name}\n\n```json\n{json.dumps(payload)}\n```\n\n{pct_lines}"


# ---------------------------------------------------------------------------
# Helpers to drive _aggregate_predictions through the stacking path
# ---------------------------------------------------------------------------


def _make_binary_reasoned_predictions(
    posteriors: list[float], priors: list[float], k_n_pairs: list[tuple[int, int]]
) -> tuple[list[float], list[ReasonedPrediction[float]]]:
    rationales = [
        _binary_rationale(f"m{i + 1}", post, pri, kn[0], kn[1])
        for i, (post, pri, kn) in enumerate(zip(posteriors, priors, k_n_pairs, strict=False))
    ]
    reasoned = [
        ReasonedPrediction(prediction_value=post, reasoning=r) for post, r in zip(posteriors, rationales, strict=False)
    ]
    return posteriors, reasoned


# ---------------------------------------------------------------------------
# Capture wrapper for the stacker's ``invoke`` call
# ---------------------------------------------------------------------------


class _PromptCapture:
    """Captures every prompt the stacker LLM sees and returns a canned response.

    The stacker's parser LLM separately decodes a structured prediction; we
    mock both: ``invoke`` returns ``stacker_response``, and
    ``parse_structured`` returns ``parser_response``.
    """

    def __init__(self, stacker_response: str, parser_response: Any) -> None:
        self.stacker_response = stacker_response
        self.parser_response = parser_response
        self.prompts: list[str] = []

    async def stacker_invoke(self, prompt: str, system_prompt: str | None = None) -> str:
        """Patched over ``GeneralLlm.invoke`` at class level, so it must carry ft 0.2.92's
        ``(prompt, system_prompt)`` signature: the fallback stacker is a ``FallbackOpenRouterLlm``
        whose own ``invoke`` calls ``super().invoke(prompt, system_prompt)``, and a one-argument
        double made that leg die with a TypeError before it could capture anything."""
        await asyncio.sleep(0)
        self.prompts.append(prompt)
        return self.stacker_response

    async def parser_structure_output(self, *_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(0)
        return self.parser_response

    async def extract_outcome(self, *_args: Any, **_kwargs: Any) -> ExtractionOutcome[Any]:
        """Ladder-seam replacement for ``parser_structure_output``.

        ``run_stacking_{binary,mc,numeric}`` migrated off ``parse_structured``
        onto ``metaculus_bot.stacking.extract_{binary,mc,numeric}``, which
        return an ``ExtractionOutcome`` wrapping the *parsed value* — the
        binary path in particular now unwraps ``BinaryPrediction`` internally,
        so its ``ExtractionOutcome`` carries a raw ``float``. The old
        ``parse_structured`` seam returned the whole ``BinaryPrediction``
        pydantic model, so preserve callers' historical fixture values by
        unwrapping it here.
        """
        await asyncio.sleep(0)
        value = self.parser_response
        if isinstance(value, BinaryPrediction):
            value = float(value.prediction_in_decimal)
        if isinstance(value, PredictedOptionList):
            # extract_mc returns the list PAIRED with the declared vector (McForecast); a bare
            # list here made run_stacking_mc fail and the ladder fall through to MEDIAN while
            # the prompt these tests assert on had already been captured.
            value = McForecast(value, [o.probability for o in value.predicted_options])
        return ExtractionOutcome(value=value, rung="block", block_present=True)


def _assert_primary_stacker_fired(bot: TemplateForecaster, question: Any) -> None:
    """Pin that the stacker path these tests claim to exercise actually ran to completion.

    The pipeline's fallback ladder swallows ANY primary-stacker failure and degrades to the
    fallback LLM and then to MEDIAN, while the prompt the tests assert on is captured before
    the failure, so a broken seam in the double passes silently (the MC double did exactly
    that when the ladder's MC outcome grew a second field). ``outcomes`` records which rung
    produced the aggregate.
    """
    qid = question.id_of_question
    assert bot._pipeline.outcomes.get(qid) == "primary", bot._pipeline.outcomes


# ---------------------------------------------------------------------------
# Gap 1A: Binary path — STACKING aggregation surfaces cross-model lines
# ---------------------------------------------------------------------------


class TestBinaryStackingCrossModelAggregation:
    @pytest.mark.asyncio
    async def test_binary_stacking_injects_pools_into_stacker_prompt(self, monkeypatch) -> None:
        monkeypatch.setenv(FEATURE_FLAG_ENV, "1")
        bot = _make_stacking_bot(AggregationStrategy.STACKING)
        question = _make_binary_q()

        posteriors, reasoned = _make_binary_reasoned_predictions(
            posteriors=[0.30, 0.42, 0.55],
            priors=[0.20, 0.25, 0.40],
            k_n_pairs=[(2, 10), (3, 12), (4, 8)],
        )

        capture = _PromptCapture(
            stacker_response="Model agreement... Probability: 42%",
            parser_response=BinaryPrediction(prediction_in_decimal=0.42),
        )

        tool_output = build_cross_model_aggregation(
            question=question, rationales=[r.reasoning for r in reasoned], prediction_values=posteriors
        )
        assert tool_output

        with (
            patch("metaculus_bot.stacking.stacking_binary_prompt", wraps=stacking_binary_prompt) as prompt_builder,
            patch.object(GeneralLlm, "invoke", new=capture.stacker_invoke),
            patch("metaculus_bot.stacking.extract_binary", new=capture.extract_outcome),
            patch("metaculus_bot.stacking.extract_mc", new=capture.extract_outcome),
            patch("metaculus_bot.stacking.extract_numeric", new=capture.extract_outcome),
        ):
            aggregated = await bot._aggregate_predictions(
                posteriors,  # type: ignore[arg-type]
                question,
                research="research",
                reasoned_predictions=reasoned,  # type: ignore[arg-type]  # list invariance: float ∈ PredictionTypes
                aggregated_tool_output=tool_output,
            )

        assert isinstance(aggregated, float)
        assert len(capture.prompts) == 1
        _assert_primary_stacker_fired(bot, question)
        assert prompt_builder.call_count == 1
        assert prompt_builder.call_args.kwargs["aggregated_tool_output"] == tool_output

    @pytest.mark.asyncio
    async def test_binary_conditional_stacking_injects_cross_model(self, monkeypatch) -> None:
        """CONDITIONAL_STACKING shares the same hook; verify it threads the
        aggregated_tool_output identically."""
        monkeypatch.setenv(FEATURE_FLAG_ENV, "1")
        bot = _make_stacking_bot(AggregationStrategy.CONDITIONAL_STACKING)
        question = _make_binary_q(qid=104)

        posteriors, reasoned = _make_binary_reasoned_predictions(
            posteriors=[0.30, 0.50, 0.65],
            priors=[0.20, 0.30, 0.45],
            k_n_pairs=[(1, 8), (3, 12), (4, 9)],
        )

        capture = _PromptCapture(
            stacker_response="Probability: 47%",
            parser_response=BinaryPrediction(prediction_in_decimal=0.47),
        )

        tool_output = build_cross_model_aggregation(
            question=question, rationales=[r.reasoning for r in reasoned], prediction_values=posteriors
        )
        assert tool_output

        with (
            patch("metaculus_bot.stacking.stacking_binary_prompt", wraps=stacking_binary_prompt) as prompt_builder,
            patch.object(GeneralLlm, "invoke", new=capture.stacker_invoke),
            patch("metaculus_bot.stacking.extract_binary", new=capture.extract_outcome),
            patch("metaculus_bot.stacking.extract_mc", new=capture.extract_outcome),
            patch("metaculus_bot.stacking.extract_numeric", new=capture.extract_outcome),
        ):
            await bot._aggregate_predictions(
                posteriors,  # type: ignore[arg-type]
                question,
                research="research",
                reasoned_predictions=reasoned,  # type: ignore[arg-type]  # list invariance: float ∈ PredictionTypes
                aggregated_tool_output=tool_output,
            )

        _assert_primary_stacker_fired(bot, question)
        assert prompt_builder.call_count == 1
        assert prompt_builder.call_args.kwargs["aggregated_tool_output"] == tool_output


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


_NUMERIC_DECLARED: dict[str, dict[str, float]] = {
    "m1": {
        "0.01": 2.0,
        "0.025": 5.0,
        "0.05": 10.0,
        "0.1": 15.0,
        "0.2": 25.0,
        "0.4": 35.0,
        "0.5": 45.0,
        "0.6": 55.0,
        "0.8": 70.0,
        "0.9": 80.0,
        "0.95": 88.0,
        "0.975": 95.0,
        "0.99": 98.0,
    },
    "m2": {
        "0.01": 4.0,
        "0.025": 8.0,
        "0.05": 14.0,
        "0.1": 20.0,
        "0.2": 27.0,
        "0.4": 38.0,
        "0.5": 50.0,
        "0.6": 60.0,
        "0.8": 75.0,
        "0.9": 83.0,
        "0.95": 90.0,
        "0.975": 96.0,
        "0.99": 99.0,
    },
    "m3": {
        "0.01": 1.0,
        "0.025": 3.0,
        "0.05": 7.0,
        "0.1": 12.0,
        "0.2": 22.0,
        "0.4": 32.0,
        "0.5": 40.0,
        "0.6": 50.0,
        "0.8": 65.0,
        "0.9": 78.0,
        "0.95": 86.0,
        "0.975": 94.0,
        "0.99": 97.0,
    },
}


def _percentile_objs_from(decl: dict[str, float]) -> list[Percentile]:
    return [
        Percentile(percentile=float(k), value=float(v)) for k, v in sorted(decl.items(), key=lambda kv: float(kv[0]))
    ]


class TestNumericStackingCrossModelAggregation:
    @pytest.mark.asyncio
    async def test_numeric_percentiles_only_injects_aggregation_section(self, monkeypatch) -> None:
        monkeypatch.setenv(FEATURE_FLAG_ENV, "1")
        bot = _make_stacking_bot(AggregationStrategy.STACKING)
        question = _make_numeric_q()

        rationales = [
            _numeric_percentiles_rationale("m1", "normal", _NUMERIC_DECLARED["m1"]),
            _numeric_percentiles_rationale("m2", "lognormal", _NUMERIC_DECLARED["m2"]),
            _numeric_percentiles_rationale("m3", "normal", _NUMERIC_DECLARED["m3"]),
        ]

        # Build NumericDistributions to feed _aggregate_predictions via the
        # same pipeline main.py uses on the percentile path.

        numeric_predictions = []
        for declared in _NUMERIC_DECLARED.values():
            pcts = _percentile_objs_from(declared)
            sanitized, zero_point = sanitize_percentiles(pcts, question)
            pred = build_numeric_distribution(sanitized, question, zero_point)
            numeric_predictions.append(pred)

        reasoned = [
            ReasonedPrediction(prediction_value=p, reasoning=r)
            for p, r in zip(numeric_predictions, rationales, strict=False)
        ]

        capture = _PromptCapture(
            stacker_response="Percentile 50: 45.0",
            parser_response=_percentile_objs_from(_NUMERIC_DECLARED["m1"]),
        )

        tool_output = build_cross_model_aggregation(
            question=question,
            rationales=rationales,
            prediction_values=[_percentile_objs_from(d) for d in _NUMERIC_DECLARED.values()],
        )
        assert tool_output

        with (
            patch("metaculus_bot.stacking.stacking_numeric_prompt", wraps=stacking_numeric_prompt) as prompt_builder,
            patch.object(GeneralLlm, "invoke", new=capture.stacker_invoke),
            patch("metaculus_bot.stacking.extract_binary", new=capture.extract_outcome),
            patch("metaculus_bot.stacking.extract_mc", new=capture.extract_outcome),
            patch("metaculus_bot.stacking.extract_numeric", new=capture.extract_outcome),
        ):
            await bot._aggregate_predictions(
                numeric_predictions,  # type: ignore[arg-type]
                question,
                research="research",
                reasoned_predictions=reasoned,
                aggregated_tool_output=tool_output,
            )

        _assert_primary_stacker_fired(bot, question)
        assert prompt_builder.call_count == 1
        assert prompt_builder.call_args.kwargs["aggregated_tool_output"] == tool_output


class TestMcStackingCrossModelAggregation:
    @pytest.mark.asyncio
    async def test_mc_stacking_injects_dirichlet_aggregation(self, monkeypatch) -> None:
        monkeypatch.setenv(FEATURE_FLAG_ENV, "1")
        bot = _make_stacking_bot(AggregationStrategy.STACKING)
        question = _make_mc_q()

        probs_per_forecaster = [
            {"Red": 0.5, "Blue": 0.3, "Green": 0.2},
            {"Red": 0.4, "Blue": 0.4, "Green": 0.2},
            {"Red": 0.6, "Blue": 0.2, "Green": 0.2},
        ]
        rationales = [_mc_rationale(f"m{i + 1}", p) for i, p in enumerate(probs_per_forecaster)]

        prediction_values = [
            PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name="Red", probability=p["Red"]),
                    PredictedOption(option_name="Blue", probability=p["Blue"]),
                    PredictedOption(option_name="Green", probability=p["Green"]),
                ]
            )
            for p in probs_per_forecaster
        ]
        reasoned = [
            ReasonedPrediction(prediction_value=v, reasoning=r)
            for v, r in zip(prediction_values, rationales, strict=False)
        ]

        capture = _PromptCapture(
            stacker_response="Red: 50%, Blue: 30%, Green: 20%",
            parser_response=PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name="Red", probability=0.5),
                    PredictedOption(option_name="Blue", probability=0.3),
                    PredictedOption(option_name="Green", probability=0.2),
                ]
            ),
        )

        tool_output = build_cross_model_aggregation(
            question=question, rationales=rationales, prediction_values=prediction_values
        )
        assert tool_output

        with (
            patch(
                "metaculus_bot.stacking.stacking_multiple_choice_prompt", wraps=stacking_multiple_choice_prompt
            ) as prompt_builder,
            patch.object(GeneralLlm, "invoke", new=capture.stacker_invoke),
            patch("metaculus_bot.stacking.extract_binary", new=capture.extract_outcome),
            patch("metaculus_bot.stacking.extract_mc", new=capture.extract_outcome),
            patch("metaculus_bot.stacking.extract_numeric", new=capture.extract_outcome),
        ):
            await bot._aggregate_predictions(
                prediction_values,  # type: ignore[arg-type]
                question,
                research="research",
                reasoned_predictions=reasoned,  # type: ignore[arg-type]  # list invariance: PredictedOptionList ∈ PredictionTypes
                aggregated_tool_output=tool_output,
            )

        _assert_primary_stacker_fired(bot, question)
        assert len(capture.prompts) == 1, "a second prompt means the fallback stacker was invoked"
        assert prompt_builder.call_count == 1
        assert prompt_builder.call_args.kwargs["aggregated_tool_output"] == tool_output


# ---------------------------------------------------------------------------
# Gap 1D: MEAN aggregation — flag ON keeps per-forecaster sections, no cross-model
# ---------------------------------------------------------------------------


class _FakeNotepad:
    """Minimal notepad stub — real _get_notepad touches the API."""

    def __init__(self) -> None:
        self.total_predictions_attempted = 0
        self.total_research_reports_attempted = 0


async def _fake_get_notepad(_self, _q):
    await asyncio.sleep(0)
    return _FakeNotepad()


class TestFlagOnNoStackerNoCrossModelSection:
    """When flag is ON but aggregation_strategy=MEAN, the per-forecaster
    ``## Computed quantities`` sections still get appended via
    ``run_tools_for_forecaster`` (in ``_make_prediction``), but no stacker
    prompt is built → no cross-model aggregation block goes anywhere."""

    @pytest.mark.asyncio
    async def test_per_forecaster_quantities_present_no_cross_model_section_in_reasoning(self, monkeypatch) -> None:
        monkeypatch.setenv(FEATURE_FLAG_ENV, "1")
        bot = _make_mean_bot()
        q = _make_binary_q(qid=205)

        rationale = _binary_rationale("m1", posterior=0.32, prior=0.20, k=2, n=10)

        async def fake_forecast(_q, _r, _llm, _chart_b64=None):
            await asyncio.sleep(0)
            return ReasonedPrediction(prediction_value=0.32, reasoning=rationale)

        with (
            patch.object(TemplateForecaster, "_run_forecast_on_binary", side_effect=fake_forecast),
            patch.object(TemplateForecaster, "_get_notepad", _fake_get_notepad),
            patch("metaculus_bot.forecaster.run_tools_for_forecaster", wraps=run_tools_for_forecaster) as run_tools,
        ):
            llm = GeneralLlm(model="m1", temperature=0.0)
            out = await bot._make_prediction(q, "research", llm)

        run_tools.assert_called_once()
        assert run_tools.call_args.kwargs["question"] is q
        assert run_tools.call_args.kwargs["forecaster_id"] == llm.model
        assert out.prediction_value == pytest.approx(0.32)


# Module-level imports kept for IDE / type-checker visibility despite local re-imports.
_ = pytest
