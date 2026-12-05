"""Benchmark mode replays resolved questions, so research prompts must not send the model to live market odds."""

from metaculus_bot.prompts import (
    _OUTSIDE_VENUE_MARKET_ODDS_BULLET,
    _benchmarking_warning,
    targeted_search_prompt,
    web_research_prompt,
)


class TestBenchmarkingLeakageGuard:
    def test_web_research_prompt_drops_market_odds_and_adds_the_warning_only_when_benchmarking(self) -> None:
        question = "Will the agency publish at least one report during 2027?"
        live = web_research_prompt(question, resolution_criteria="Any report counts.", fine_print="")
        replay = web_research_prompt(
            question, resolution_criteria="Any report counts.", fine_print="", is_benchmarking=True
        )

        assert _OUTSIDE_VENUE_MARKET_ODDS_BULLET in live
        assert _OUTSIDE_VENUE_MARKET_ODDS_BULLET not in replay
        assert _benchmarking_warning("search") in replay
        assert _benchmarking_warning("search") not in live

    def test_targeted_search_prompt_warns_only_when_benchmarking(self) -> None:
        crux = "Whether the agency's budget was approved"
        question = "Will the agency publish at least one report during 2027?"

        assert _benchmarking_warning("targeted_search") in targeted_search_prompt(crux, question, is_benchmarking=True)
        assert _benchmarking_warning("targeted_search") not in targeted_search_prompt(crux, question)
