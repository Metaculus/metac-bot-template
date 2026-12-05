"""Tests for the extracted ResearchOrchestrator.

Verifies that the orchestrator:
1. Delegates to providers correctly
2. Handles caching (benchmarking mode)
3. Runs gap-fill when enabled
4. Combines parallel provider results with headers
5. Falls back gracefully on provider failure
6. Exposes provider_failure_count for alerting
"""

import asyncio
import logging
import re
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import litellm.exceptions as litellm_exc
import pytest
from forecasting_tools import GeneralLlm

from main import TemplateForecaster
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.llm_retry import TRANSIENT_RETRY_MAX_ELAPSED_S
from metaculus_bot.prompts import SUMMARIZER_SOFT_FAIL_BANNER
from metaculus_bot.research.agentic_gap_fill import GapFillResult
from metaculus_bot.research.asknews_summarization import summarize_asknews
from metaculus_bot.research.gap_fill_stages import run_gap_fill_passes
from metaculus_bot.research.orchestrator import ResearchOrchestrator, _demote_inner_headings
from metaculus_bot.research.provider_diagnostics import (
    PROVIDER_DIAGNOSTICS_HEADER,
    format_provider_diagnostics_block,
    pop_provider_detail,
    record_provider_detail,
)
from metaculus_bot.research.section_format import detect_providers, provider_header
from scripts.telemetry.markers import MARKER_SPECS


@pytest.fixture
def mock_llm() -> GeneralLlm:
    return GeneralLlm(model="test/model", temperature=0.0)


@pytest.fixture
def question() -> MagicMock:
    q = MagicMock()
    q.id_of_question = 42
    q.question_text = "Will X happen by 2027?"
    q.page_url = "https://metaculus.com/questions/42"
    q.resolution_criteria = "Resolves YES if X happens"
    q.fine_print = ""
    q.open_time = datetime(2026, 3, 15)
    return q


@pytest.fixture
def orchestrator(mock_llm: GeneralLlm) -> ResearchOrchestrator:
    return ResearchOrchestrator(
        default_llm=mock_llm,
        summarizer_llm=mock_llm,
    )


class TestRunResearch:
    @pytest.mark.asyncio
    async def test_calls_providers_and_returns_combined_result(self, orchestrator, question):
        asknews_payload = "asknews-payload:9a48"
        native_payload = "native-search-payload:3d21"
        briefing = "summary-payload:814c"
        provider_a = AsyncMock(return_value=asknews_payload)
        provider_b = AsyncMock(return_value=native_payload)

        with (
            patch.object(
                orchestrator,
                "_select_research_providers",
                return_value=[(provider_a, "asknews"), (provider_b, "native_search")],
            ),
            # AskNews is summarized inline; the briefing replaces the raw articles.
            patch.object(
                orchestrator._summarizer_llm,
                "invoke",
                new_callable=AsyncMock,
                return_value=briefing,
            ),
        ):
            result = await orchestrator.run_research(question)

        assert briefing in result
        assert asknews_payload not in result
        assert native_payload in result
        assert detect_providers(result) == ["asknews", "native_search"]

    @pytest.mark.asyncio
    async def test_uses_cache_in_benchmarking_mode(self, mock_llm, question):
        cache = {42: "cached research"}
        orch = ResearchOrchestrator(
            default_llm=mock_llm,
            summarizer_llm=mock_llm,
            is_benchmarking=True,
            research_cache=cache,
        )

        result = await orch.run_research(question)
        assert result == "cached research"

    @pytest.mark.asyncio
    async def test_stores_to_cache_in_benchmarking_mode(self, mock_llm, question):
        cache: dict[int, str] = {}
        orch = ResearchOrchestrator(
            default_llm=mock_llm,
            summarizer_llm=mock_llm,
            is_benchmarking=True,
            research_cache=cache,
        )

        provider = AsyncMock(return_value="fresh research")

        with patch.object(orch, "_select_research_providers", return_value=[(provider, "custom")]):
            result = await orch.run_research(question)

        assert result  # non-empty
        assert cache[42]  # stored

    @pytest.mark.asyncio
    async def test_provider_failure_count_incremented_on_non_timeout_failure(self, orchestrator, question):
        """The counter means "provider failures", NOT timeouts.

        The 2026-07-26 run reported ``research_provider_timeouts=1`` for a hard 403
        that failed in 137ms, while the provider-diagnostics line in the same log
        correctly said ``errored | APIError``. The generic failure branch never
        inspected the exception type, so the identifier was always a misnomer.
        """
        failing = AsyncMock(side_effect=RuntimeError('APIError: {"code":403} Key limit exceeded (total limit)'))
        working_payload = "provider-payload:working"
        working = AsyncMock(return_value=working_payload)

        with patch.object(
            orchestrator,
            "_select_research_providers",
            return_value=[(failing, "native_search"), (working, "custom")],
        ):
            result = await orchestrator.run_research(question)

        assert orchestrator.provider_failure_count == 1
        assert working_payload in result

    @pytest.mark.asyncio
    async def test_provider_failure_count_also_counts_genuine_timeouts(self, orchestrator, question):
        """A real timeout is a provider failure too — the rename widens the name, not the set."""
        failing = AsyncMock(side_effect=TimeoutError())
        working = AsyncMock(return_value="provider-payload:working")

        with patch.object(
            orchestrator,
            "_select_research_providers",
            return_value=[(failing, "native_search"), (working, "custom")],
        ):
            await orchestrator.run_research(question)

        assert orchestrator.provider_failure_count == 1


class TestAskNewsSummarization:
    @pytest.mark.asyncio
    async def test_invokes_summarizer_llm(self, orchestrator, question):
        with patch.object(orchestrator._summarizer_llm, "invoke", new_callable=AsyncMock, return_value="summary"):
            result = await orchestrator._summarize_asknews(question, "raw asknews articles")

        assert result == "summary"

    @pytest.mark.asyncio
    async def test_prompt_includes_question_open_time(self, orchestrator, question):
        with patch.object(
            orchestrator._summarizer_llm, "invoke", new_callable=AsyncMock, return_value="summary"
        ) as invoke:
            await orchestrator._summarize_asknews(question, "raw asknews articles")

        assert invoke.await_args is not None
        prompt = invoke.await_args.args[0]
        assert question.open_time.strftime("%Y-%m-%d") in prompt

    @pytest.mark.asyncio
    async def test_prompt_includes_each_multiple_choice_option(self, orchestrator, question):
        """The summarizer's relevance screen needs the candidate names: on q44952 (World
        Yo-Yo champion, MC) no research stage ever saw the ballot, and AskNews returned
        zero mentions of the eventual winner even though the options named him."""
        question.options = ["Mir Kim", "Hunter Feuerstein", "Other"]
        with patch.object(
            orchestrator._summarizer_llm, "invoke", new_callable=AsyncMock, return_value="summary"
        ) as invoke:
            await orchestrator._summarize_asknews(question, "raw asknews articles")

        assert invoke.await_args is not None
        prompt = invoke.await_args.args[0]
        assert all(option in prompt for option in question.options)

    @pytest.mark.asyncio
    async def test_missing_open_time_asserts(self, orchestrator, question):
        """Missing open_time is a data bug — fail loudly (matches the
        _forecasting_window_str contract), never silently skip stamping."""
        question.open_time = None
        with pytest.raises(AssertionError):
            await orchestrator._summarize_asknews(question, "raw asknews articles")

    @pytest.mark.asyncio
    async def test_empty_research_skips_summarizer(self, orchestrator, question):
        with patch.object(orchestrator._summarizer_llm, "invoke", new_callable=AsyncMock) as invoke:
            result = await orchestrator._summarize_asknews(question, "   ")

        assert result == "   "
        invoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_soft_falls_back_to_raw_on_transient_summarizer_error(self, orchestrator, question):
        """Transient LLM-provider errors (timeouts, API hiccups) soft-fail to the raw articles.

        Round-2: the summarizer invoke is wrapped in the broad 30s-gated retry, which
        retries this fast asyncio.TimeoutError the full backoff schedule before it
        surfaces and is caught by _SUMMARIZER_TRANSIENT_EXCEPTIONS → raw articles.
        asyncio.sleep is patched so the backoffs are instant.
        """
        raw_payload = "asknews-payload:transient-fallback"
        with (
            patch("metaculus_bot.llm_retry.asyncio.sleep", new=AsyncMock()),
            patch.object(
                orchestrator._summarizer_llm,
                "invoke",
                new_callable=AsyncMock,
                side_effect=TimeoutError("summarizer timed out"),
            ),
        ):
            result = await orchestrator._summarize_asknews(question, raw_payload)

        assert result.endswith(raw_payload)
        assert SUMMARIZER_SOFT_FAIL_BANNER in result

    @pytest.mark.asyncio
    async def test_non_transient_summarizer_error_propagates(self, orchestrator, question):
        """A genuine bug must ultimately crash, not silently degrade.

        Round-2: the summarizer invoke is now wrapped in the broad 30s-gated retry,
        which retries an AttributeError (not in PERMANENT_NO_RETRY_EXCEPTIONS) a few
        times before exhausting and propagating. The key contract is unchanged —
        the bug surfaces rather than being swallowed into a soft-fall-back to raw
        articles (which the _SUMMARIZER_TRANSIENT_EXCEPTIONS catch would NOT do for
        AttributeError anyway). asyncio.sleep is patched so the backoffs are instant.
        """
        with (
            patch("metaculus_bot.llm_retry.asyncio.sleep", new=AsyncMock()),
            patch.object(
                orchestrator._summarizer_llm,
                "invoke",
                new_callable=AsyncMock,
                side_effect=AttributeError("prompt builder bug"),
            ),
            pytest.raises(AttributeError),
        ):
            await orchestrator._summarize_asknews(question, "raw asknews articles")

    @pytest.mark.asyncio
    async def test_fast_blip_on_summarizer_invoke_retries_then_succeeds(self, orchestrator, question):
        """A fast litellm.Timeout on the summarizer invoke is retried; the next call wins.

        Locks the Round-2 broad-retry wiring: SUMMARIZER_LLM is allowed_tries=1, so
        this gated wrapper is its sole retry layer.
        """

        expected_summary = "summary-payload:retry-succeeded"
        invoke = AsyncMock(
            side_effect=[litellm_exc.Timeout("blip", model="m", llm_provider="openrouter"), expected_summary]
        )
        with (
            patch("metaculus_bot.llm_retry.asyncio.sleep", new=AsyncMock()),
            patch.object(orchestrator._summarizer_llm, "invoke", new=invoke),
        ):
            result = await orchestrator._summarize_asknews(question, "raw asknews articles")

        assert result == expected_summary
        assert invoke.await_count == 2

    @pytest.mark.asyncio
    async def test_slow_summarizer_failure_not_retried_soft_falls_to_raw(self, orchestrator, question):
        """A summarizer failure past the 30s gate is NOT retried; it soft-falls to raw articles.

        A slow litellm.Timeout is a transient-type exception that _SUMMARIZER_TRANSIENT_
        EXCEPTIONS catches, so after the gate blocks the retry the orchestrator returns
        the raw articles (one invoke, no deadline-risking re-fire).
        """

        raw_payload = "asknews-payload:slow-fallback"
        invoke = AsyncMock(side_effect=litellm_exc.Timeout("stall", model="m", llm_provider="openrouter"))
        clock = iter([0.0] + [TRANSIENT_RETRY_MAX_ELAPSED_S + 5.0] * 20)

        with (
            patch("metaculus_bot.llm_retry.time.monotonic", lambda: next(clock)),
            patch.object(orchestrator._summarizer_llm, "invoke", new=invoke),
        ):
            result = await orchestrator._summarize_asknews(question, raw_payload)

        assert result.endswith(raw_payload)
        assert SUMMARIZER_SOFT_FAIL_BANNER in result
        assert invoke.await_count == 1

    @pytest.mark.asyncio
    async def test_soft_fail_banners_the_bundle_and_counts(self, orchestrator, question):
        """A summarizer soft-fail must be VISIBLE to the forecaster and to CI.

        The 2026-07-26 run shipped 12 raw unsummarized AskNews articles with none of
        the 2026-07-18 audit rules applied (per-article relevance gate, recency-first
        ordering, supersession arithmetic, evidence-age opener, [PRE-WINDOW] labeling)
        and nothing anywhere said so: no counter, and AskNews still reported
        ``status=ok`` because provider status is computed from POST-summarizer text.
        """
        raw_payload = "asknews-payload:soft-failure"
        with (
            patch("metaculus_bot.llm_retry.asyncio.sleep", new=AsyncMock()),
            patch.object(
                orchestrator._summarizer_llm,
                "invoke",
                new_callable=AsyncMock,
                side_effect=TimeoutError("summarizer timed out"),
            ),
        ):
            result = await orchestrator._summarize_asknews(question, raw_payload)

        assert orchestrator.summarizer_failure_count == 1
        # Banner leads the section so it is read before the ungated articles.
        assert result.startswith(SUMMARIZER_SOFT_FAIL_BANNER)
        assert result.endswith(raw_payload)
        # Not a markdown h1/h2: _demote_inner_headings would shift it and the
        # framework's section renormalization would mangle the provider header.
        assert not result.lstrip().startswith("#")

    @pytest.mark.asyncio
    async def test_blank_summary_also_banners_and_counts(self, orchestrator, question):
        """A blank summary degrades the briefing exactly as an exception does."""
        raw_payload = "asknews-payload:blank-summary"
        with patch.object(orchestrator._summarizer_llm, "invoke", new_callable=AsyncMock, return_value="   "):
            result = await orchestrator._summarize_asknews(question, raw_payload)

        assert orchestrator.summarizer_failure_count == 1
        assert SUMMARIZER_SOFT_FAIL_BANNER in result
        assert result.endswith(raw_payload)

    @pytest.mark.asyncio
    async def test_successful_summary_has_no_banner_and_no_count(self, orchestrator, question):
        expected_summary = "summary-payload:success"
        with patch.object(
            orchestrator._summarizer_llm, "invoke", new_callable=AsyncMock, return_value=expected_summary
        ):
            result = await orchestrator._summarize_asknews(question, "asknews-payload:success")

        assert result == expected_summary
        assert orchestrator.summarizer_failure_count == 0

    @pytest.mark.asyncio
    async def test_empty_research_does_not_count_as_summarizer_failure(self, orchestrator, question):
        """No articles to summarize is not a summarizer failure — nothing was lost."""
        with patch.object(orchestrator._summarizer_llm, "invoke", new_callable=AsyncMock):
            await orchestrator._summarize_asknews(question, "   ")

        assert orchestrator.summarizer_failure_count == 0

    @pytest.mark.asyncio
    async def test_soft_fail_records_asknews_source_loss(self, mock_llm, question):
        """AskNews reads ``ok`` (post-summarizer text is non-empty), so the loss has to
        ride the per-source details seam or it stays invisible in comment + archive."""
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)
        asknews = AsyncMock(return_value="asknews-payload:source-loss")

        with (
            patch("metaculus_bot.llm_retry.asyncio.sleep", new=AsyncMock()),
            patch.object(
                orch._summarizer_llm,
                "invoke",
                new_callable=AsyncMock,
                side_effect=TimeoutError("summarizer timed out"),
            ),
        ):
            _, results, _ = await orch._run_providers_parallel(question, [(asknews, "asknews")])

        assert results[0].status == "ok"
        assert results[0].details["sources"]["summarizer"].startswith("error(")

    @pytest.mark.asyncio
    async def test_only_asknews_is_summarized(self, orchestrator, question):
        """AskNews output is summarized; every other provider passes through raw."""
        asknews_payload = "asknews-payload:only-summary"
        native_payload = "native-search-payload:raw"
        summary_payload = "summary-payload:asknews"
        asknews = AsyncMock(return_value=asknews_payload)
        native = AsyncMock(return_value=native_payload)

        with (
            patch.object(
                orchestrator,
                "_select_research_providers",
                return_value=[(asknews, "asknews"), (native, "native_search")],
            ),
            patch.object(
                orchestrator._summarizer_llm,
                "invoke",
                new_callable=AsyncMock,
                return_value=summary_payload,
            ) as invoke,
        ):
            result = await orchestrator.run_research(question)

        # Summarizer ran exactly once, and on the AskNews payload specifically.
        invoke.assert_awaited_once()
        assert invoke.await_args is not None
        assert asknews_payload in invoke.await_args.args[0]
        assert summary_payload in result
        assert asknews_payload not in result
        assert native_payload in result
        assert detect_providers(result) == ["asknews", "native_search"]

    @pytest.mark.asyncio
    async def test_asknews_failure_keeps_other_research_without_fallback(self, mock_llm, question, monkeypatch):
        for key in ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "OPENROUTER_API_KEY", "PERPLEXITY_API_KEY", "EXA_API_KEY"):
            monkeypatch.setenv(key, "fake-key")
        for key in (
            "NATIVE_SEARCH_ENABLED",
            "GEMINI_SEARCH_ENABLED",
            "PREDICTION_MARKETS_ENABLED",
            "GAP_FILL_V2_ENABLED",
        ):
            monkeypatch.setenv(key, "true")
        for key in ("FINANCIAL_DATA_ENABLED", "TS_ANCHOR_ENABLED", "RESOLUTION_SOURCE_ENABLED"):
            monkeypatch.setenv(key, "false")

        captured: dict = {}
        orch = ResearchOrchestrator(
            default_llm=mock_llm, summarizer_llm=mock_llm, research_sink=lambda **kw: captured.update(kw)
        )
        asknews = AsyncMock(side_effect=RuntimeError("asknews down"))
        native_payload = "native-search-payload:survives" * 20
        gemini_payload = "gemini-search-payload:survives"
        market_payload = "market-payload:survives"
        agentic_payload = "agentic-payload:survives"
        native = AsyncMock(return_value=native_payload)
        gemini = AsyncMock(return_value=gemini_payload)
        markets = AsyncMock(return_value=market_payload)
        with (
            patch("metaculus_bot.research.providers._asknews_provider", return_value=asknews),
            patch("metaculus_bot.research.orchestrator.native_search_provider", return_value=native),
            patch("metaculus_bot.research.gemini_search.gemini_search_provider", return_value=gemini),
            patch("metaculus_bot.research.prediction_market.prediction_market_provider", return_value=markets),
            patch(
                "metaculus_bot.research.agentic_gap_fill.run_gap_fill_v2",
                new_callable=AsyncMock,
                return_value=GapFillResult(f"## Agentic Research Findings\n\n{agentic_payload}"),
            ) as agentic,
            patch.object(mock_llm, "invoke", new_callable=AsyncMock) as summarize,
        ):
            text = await orch.run_research(question)

        assert captured["providers_attempted"] == ["asknews", "native_search", "gemini_search", "prediction_market"]
        assert captured["providers_succeeded"] == ["native_search", "gemini_search", "prediction_market"]
        assert {result["name"]: result["status"] for result in captured["provider_results"]} == {
            "asknews": "errored",
            "native_search": "ok",
            "gemini_search": "ok",
            "prediction_market": "ok",
        }
        for expected in (native_payload, gemini_payload, market_payload, agentic_payload):
            assert expected in text
        assert detect_providers(text) == ["native_search", "gemini_search", "prediction_market"]
        assert orch.provider_failure_count == 1
        assert captured["provider_diagnostics_block"]
        assert captured["asknews_raw"] == ""
        assert not hasattr(orch, "_attempt_research_fallback")
        asknews.assert_awaited_once()
        agentic.assert_awaited_once()
        summarize.assert_not_awaited()


class TestProviderSelection:
    def test_returns_empty_stub_when_no_providers_configured(self, mock_llm, monkeypatch):
        monkeypatch.delenv("ASKNEWS_CLIENT_ID", raising=False)
        monkeypatch.delenv("ASKNEWS_SECRET", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.setenv("NATIVE_SEARCH_ENABLED", "false")
        monkeypatch.setenv("GEMINI_SEARCH_ENABLED", "false")
        monkeypatch.setenv("FINANCIAL_DATA_ENABLED", "false")
        monkeypatch.setenv("PREDICTION_MARKETS_ENABLED", "false")
        monkeypatch.delenv("RESOLUTION_SOURCE_ENABLED", raising=False)
        monkeypatch.delenv("RESEARCH_PROVIDER", raising=False)

        orch = ResearchOrchestrator(
            default_llm=mock_llm,
            summarizer_llm=mock_llm,
        )
        providers = orch._select_research_providers()
        assert len(providers) == 1
        assert providers[0][1] == "none"

    def test_includes_resolution_source_when_enabled(self, mock_llm, monkeypatch):
        monkeypatch.setenv("RESOLUTION_SOURCE_ENABLED", "true")
        monkeypatch.setenv("NATIVE_SEARCH_ENABLED", "false")
        monkeypatch.setenv("GEMINI_SEARCH_ENABLED", "false")
        monkeypatch.setenv("FINANCIAL_DATA_ENABLED", "false")
        monkeypatch.setenv("PREDICTION_MARKETS_ENABLED", "false")
        monkeypatch.delenv("ASKNEWS_CLIENT_ID", raising=False)
        monkeypatch.delenv("ASKNEWS_SECRET", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("RESEARCH_PROVIDER", raising=False)

        orch = ResearchOrchestrator(
            default_llm=mock_llm,
            summarizer_llm=mock_llm,
        )
        providers = orch._select_research_providers()
        names = [n for _, n in providers]
        assert "resolution_source" in names

    @pytest.mark.parametrize("fast_path", [True, False])
    def test_resolution_source_learns_about_the_fast_path(self, mock_llm, monkeypatch, fast_path):
        """The provider's two EXPENSIVE rungs (the browser, the paid reader) decline on the fast
        path, and the factory call here is the only place the flag can reach it."""
        monkeypatch.setenv("RESOLUTION_SOURCE_ENABLED", "true")
        monkeypatch.setenv("NATIVE_SEARCH_ENABLED", "false")
        monkeypatch.setenv("GEMINI_SEARCH_ENABLED", "false")
        monkeypatch.setenv("FINANCIAL_DATA_ENABLED", "false")
        monkeypatch.setenv("PREDICTION_MARKETS_ENABLED", "false")
        monkeypatch.delenv("ASKNEWS_CLIENT_ID", raising=False)
        monkeypatch.delenv("ASKNEWS_SECRET", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("RESEARCH_PROVIDER", raising=False)
        factory = MagicMock(return_value=AsyncMock(return_value=""))

        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)
        with patch("metaculus_bot.research.resolution_source.resolution_source_provider", factory):
            providers = orch._select_research_providers(fast_path=fast_path)

        assert "resolution_source" in [n for _, n in providers]
        factory.assert_called_once_with(is_benchmarking=False, fast_path=fast_path)

    def test_excludes_resolution_source_when_flag_unset(self, mock_llm, monkeypatch):
        monkeypatch.delenv("RESOLUTION_SOURCE_ENABLED", raising=False)
        monkeypatch.setenv("NATIVE_SEARCH_ENABLED", "false")
        monkeypatch.setenv("GEMINI_SEARCH_ENABLED", "false")
        monkeypatch.setenv("FINANCIAL_DATA_ENABLED", "false")
        monkeypatch.setenv("PREDICTION_MARKETS_ENABLED", "false")
        monkeypatch.delenv("ASKNEWS_CLIENT_ID", raising=False)
        monkeypatch.delenv("ASKNEWS_SECRET", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("RESEARCH_PROVIDER", raising=False)

        orch = ResearchOrchestrator(
            default_llm=mock_llm,
            summarizer_llm=mock_llm,
        )
        providers = orch._select_research_providers()
        names = [n for _, n in providers]
        assert "resolution_source" not in names

    def test_resolution_source_body_composes_with_header_and_demoted_headings(self):
        """Body written by the resolution_source provider composes with the
        orchestrator header machinery: h2 provider header sits above the body,
        and any in-body h1/h2 subheadings are demoted so the whole snapshot is
        a well-formed section within the combined research doc.
        """

        source_url = "https://example.com/data"
        body = f"provider-payload:resolution-source\n\n### {source_url}\nsource-payload:extracted\n"
        # Simulate assemble_provider_sections' composition step (section_format.py).
        header = provider_header("resolution_source")
        composed = f"{header}\n{_demote_inner_headings(body)}"

        headings = re.findall(r"^(#+)\s+(.*)$", composed, re.MULTILINE)
        assert detect_providers(composed) == ["resolution_source"]
        assert [len(level) for level, _ in headings] == [2, 3]
        assert [title for _, title in headings][1] == source_url

    def test_includes_native_search_when_enabled(self, mock_llm, monkeypatch):
        monkeypatch.setenv("NATIVE_SEARCH_ENABLED", "true")
        monkeypatch.setenv("NATIVE_SEARCH_MODEL", "openai/gpt-5.5")
        monkeypatch.setenv("FINANCIAL_DATA_ENABLED", "false")
        monkeypatch.setenv("GEMINI_SEARCH_ENABLED", "false")
        monkeypatch.setenv("PREDICTION_MARKETS_ENABLED", "false")
        monkeypatch.delenv("ASKNEWS_CLIENT_ID", raising=False)
        monkeypatch.delenv("ASKNEWS_SECRET", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("RESEARCH_PROVIDER", raising=False)

        orch = ResearchOrchestrator(
            default_llm=mock_llm,
            summarizer_llm=mock_llm,
        )
        providers = orch._select_research_providers()
        names = [n for _, n in providers]
        assert "native_search" in names


class TestConcurrencyLimiter:
    @pytest.mark.asyncio
    async def test_limits_concurrent_research_calls(self, mock_llm, question):
        max_concurrent = 2
        orch = ResearchOrchestrator(
            default_llm=mock_llm,
            summarizer_llm=mock_llm,
            max_concurrent_research=max_concurrent,
        )
        active = {"count": 0, "max_seen": 0}
        lock = asyncio.Lock()

        async def slow_provider(q):
            async with lock:
                active["count"] += 1
                active["max_seen"] = max(active["max_seen"], active["count"])
            await asyncio.sleep(0.05)
            async with lock:
                active["count"] -= 1
            return "done"

        with patch.object(orch, "_select_research_providers", return_value=[(slow_provider, "custom")]):
            results = await asyncio.gather(
                orch.run_research(question),
                orch.run_research(question),
                orch.run_research(question),
                orch.run_research(question),
            )

        assert all("done" in r for r in results)
        assert active["max_seen"] <= max_concurrent


class TestIntegrationWithTemplateForecaster:
    """Verify that TemplateForecaster delegates to ResearchOrchestrator correctly."""

    @pytest.mark.asyncio
    async def test_bot_run_research_delegates_to_orchestrator(self, question):

        sentinel = GeneralLlm(model="test/sentinel", temperature=0.0)
        bot = TemplateForecaster(
            llms={"default": sentinel, "parser": sentinel, "researcher": sentinel, "summarizer": sentinel},
            aggregation_strategy=AggregationStrategy.MEAN,
        )

        delegated_payload = "research-payload:delegated"
        mock_provider = AsyncMock(return_value=delegated_payload)

        with patch.object(bot._research, "_select_research_providers", return_value=[(mock_provider, "custom")]):
            result = await bot.run_research(question)

        assert delegated_payload in result

    @pytest.mark.asyncio
    async def test_bot_run_research_patchable_at_bot_level(self, question):
        """Existing tests patch bot.run_research directly; this must still work."""

        sentinel = GeneralLlm(model="test/sentinel", temperature=0.0)
        bot = TemplateForecaster(
            llms={"default": sentinel, "parser": sentinel, "researcher": sentinel, "summarizer": sentinel},
            aggregation_strategy=AggregationStrategy.MEAN,
        )
        bot.run_research = AsyncMock(return_value="patched result")  # ty: ignore[invalid-assignment]
        result = await bot.run_research(question)
        assert result == "patched result"

    def test_provider_failure_count_exposed_via_bot(self, question):
        """Bot exposes the provider-failure count from the orchestrator for alerting."""

        sentinel = GeneralLlm(model="test/sentinel", temperature=0.0)
        bot = TemplateForecaster(
            llms={"default": sentinel, "parser": sentinel, "researcher": sentinel, "summarizer": sentinel},
            aggregation_strategy=AggregationStrategy.MEAN,
        )
        bot._research.provider_failure_count = 5
        assert bot._research_provider_failure_count == 5

    @pytest.mark.asyncio
    async def test_summarizer_soft_fail_reaches_bot_alertable_count(self, question):
        """End-to-end wiring for the summarizer counter: a real soft-fail inside the
        orchestrator has to reach the number cli.py exits on."""

        sentinel = GeneralLlm(model="test/sentinel", temperature=0.0)
        bot = TemplateForecaster(
            llms={"default": sentinel, "parser": sentinel, "researcher": sentinel, "summarizer": sentinel},
            aggregation_strategy=AggregationStrategy.MEAN,
        )
        assert bot.alertable_count == 0

        with (
            patch("metaculus_bot.llm_retry.asyncio.sleep", new=AsyncMock()),
            patch.object(
                bot._research._summarizer_llm,
                "invoke",
                new_callable=AsyncMock,
                side_effect=TimeoutError("summarizer timed out"),
            ),
        ):
            await bot._research._summarize_asknews(question, "raw asknews articles")

        assert bot._summarizer_failure_count == 1
        assert bot.alertable_count == 1


class TestProviderDiagnosticsCapture:
    """Per-provider observability: _run_providers_parallel returns a ProviderResult list
    alongside the combined text, and run_research appends a diagnostics block."""

    @pytest.mark.asyncio
    async def test_status_ok_for_nonempty_provider(self, mock_llm, question):
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)
        provider = AsyncMock(return_value="some research prose")

        _, results, _ = await orch._run_providers_parallel(question, [(provider, "native_search")])

        assert len(results) == 1
        assert results[0].name == "native_search"
        assert results[0].status == "ok"
        assert results[0].chars == len("some research prose")
        assert isinstance(results[0].latency_ms, int)
        assert results[0].latency_ms >= 0
        assert results[0].error_type is None
        assert results[0].error_message is None
        assert results[0].details == {}

    @pytest.mark.asyncio
    async def test_provider_detail_drained_into_result(self, mock_llm, question):
        """A provider's recorded per-source detail is drained into its ProviderResult.

        This is the seam that makes partial degradation visible: the provider knows
        its per-source outcome but can only return a str, so it records to the
        (qid, provider) registry and _run_one pops it into details."""
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)

        async def provider(q):
            record_provider_detail(
                q.id_of_question,
                "prediction_market",
                {"sources": {"kalshi": "dropped(size_cap)", "polymarket": "ok(2)"}},
            )
            return "prediction market snapshot prose"

        _, results, _ = await orch._run_providers_parallel(question, [(provider, "prediction_market")])

        assert results[0].status == "ok"
        assert results[0].details == {"sources": {"kalshi": "dropped(size_cap)", "polymarket": "ok(2)"}}
        # Registry drained — nothing leaks into a subsequent same-key call.
        assert pop_provider_detail(question.id_of_question, "prediction_market") == {}

    @pytest.mark.asyncio
    async def test_registry_drained_even_when_provider_errors(self, mock_llm, question):
        """If a provider records detail then raises, _run_one still drains the registry
        (so it can't leak into a later call) — the errored result carries the error, not details."""
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)

        async def provider(q):
            record_provider_detail(q.id_of_question, "resolution_source", {"sources": {"a.gov": "blocked"}})
            raise RuntimeError("boom after recording")

        _, results, _ = await orch._run_providers_parallel(question, [(provider, "resolution_source")])

        assert results[0].status == "errored"
        assert pop_provider_detail(question.id_of_question, "resolution_source") == {}

    @pytest.mark.asyncio
    async def test_partial_loss_reaches_comment_block_not_research_text(self, mock_llm, question):
        """The partial-loss signal rides the stashed diagnostics block (comment path) only —
        it must never reach the forecaster-facing research text. The diagnostics seam that
        withholds the whole block from research holds for the per-source detail too."""
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)

        source_details = {"sources": {"kalshi": "dropped(size_cap)", "polymarket": "ok(1)"}}

        async def provider(q):
            record_provider_detail(
                q.id_of_question,
                "prediction_market",
                source_details,
            )
            return "prediction-market-payload:partial"

        with (
            patch.object(orch, "_select_research_providers", return_value=[(provider, "prediction_market")]),
            patch(
                "metaculus_bot.research.orchestrator.format_provider_diagnostics_block",
                wraps=format_provider_diagnostics_block,
            ) as format_diagnostics,
        ):
            research = await orch.run_research(question)

        (provider_result,) = format_diagnostics.call_args.args[0]
        assert provider_result.details == source_details
        assert "dropped(size_cap)" not in research
        block = orch.pop_provider_diagnostics(question.id_of_question)
        assert block

    @pytest.mark.asyncio
    async def test_status_empty_for_blank_provider(self, mock_llm, question):
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)
        provider = AsyncMock(return_value="   ")

        _, results, _ = await orch._run_providers_parallel(question, [(provider, "native_search")])

        assert results[0].status == "empty"
        assert results[0].chars == 0

    @pytest.mark.asyncio
    async def test_status_errored_for_raising_provider(self, mock_llm, question):
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)
        provider = AsyncMock(side_effect=RuntimeError("boom"))

        _, results, _ = await orch._run_providers_parallel(question, [(provider, "native_search")])

        assert results[0].status == "errored"
        assert results[0].chars == 0
        assert results[0].error_type == "RuntimeError"
        assert results[0].error_message is not None
        assert "boom" in results[0].error_message
        assert orch.provider_failure_count == 1

    @pytest.mark.asyncio
    async def test_raising_provider_emits_a_parseable_failure_marker(self, mock_llm, question, caplog):
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)
        overloaded = litellm_exc.APIError(
            status_code=502, message="overloaded", llm_provider="openrouter", model="openai/gpt-6.1-sol"
        )
        provider = AsyncMock(side_effect=overloaded)

        with caplog.at_level(logging.WARNING, logger="metaculus_bot.research.orchestrator"):
            await orch._run_providers_parallel(question, [(provider, "native_search")])

        (line,) = [r.message for r in caplog.records if r.message.startswith("RESEARCH_PROVIDER_FAILED:")]
        spec = next(spec for spec in MARKER_SPECS if spec.name == "research_provider_failed")
        match = spec.regex.search(line)
        assert match is not None, line
        assert match["question"] == "42"
        assert match["provider"] == "native_search"
        assert match["error"] == "APIError"
        assert match["status"] == "502"

    @pytest.mark.asyncio
    async def test_status_inactive_for_asknews_subscription_error(self, mock_llm, question):
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)

        class ForbiddenError(Exception):
            pass

        provider = AsyncMock(side_effect=ForbiddenError("403011 - subscription is not currently active"))

        _, results, _ = await orch._run_providers_parallel(question, [(provider, "asknews")])

        assert results[0].status == "inactive"
        assert results[0].chars == 0
        assert results[0].error_type == "ForbiddenError"
        # Off-season is expected, not an alertable failure.
        assert orch.provider_failure_count == 0

    @pytest.mark.asyncio
    async def test_fallback_provider_is_none_on_the_normal_path(self, mock_llm, question):
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)
        provider = AsyncMock(return_value="native prose")

        _, results, _ = await orch._run_providers_parallel(question, [(provider, "native_search")])

        assert results[0].status == "ok"
        assert results[0].fallback_provider is None

    @pytest.mark.asyncio
    async def test_one_result_per_provider_mixed_statuses(self, mock_llm, question):
        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)
        ok = AsyncMock(return_value="native prose")
        failing = AsyncMock(side_effect=RuntimeError("timeout"))

        _, results, _ = await orch._run_providers_parallel(
            question, [(ok, "native_search"), (failing, "gemini_search")]
        )

        by_name = {r.name: r for r in results}
        assert by_name["native_search"].status == "ok"
        assert by_name["gemini_search"].status == "errored"

    @pytest.mark.asyncio
    async def test_diagnostics_block_withheld_from_research_but_logged_and_poppable(self, mock_llm, question, caplog):
        """Diagnostics seam: run_research output (the forecaster-facing text) must NOT
        carry the block, but it must still be (a) logged at INFO and (b) stashed for the
        comment path via pop_provider_diagnostics."""

        orch = ResearchOrchestrator(default_llm=mock_llm, summarizer_llm=mock_llm)
        native_payload = "native-search-payload:diagnostics"
        ok = AsyncMock(return_value=native_payload)
        failing = AsyncMock(side_effect=RuntimeError("timeout"))

        with (
            patch.object(
                orch,
                "_select_research_providers",
                return_value=[(ok, "native_search"), (failing, "gemini_search")],
            ),
            caplog.at_level(logging.INFO),
        ):
            research = await orch.run_research(question)

        # Forecaster-facing research is clean.
        assert PROVIDER_DIAGNOSTICS_HEADER not in research
        assert native_payload in research

        # Logged at INFO for run-log triage.
        block = orch.pop_provider_diagnostics(question.id_of_question)
        diag_log = next(rec.message for rec in caplog.records if PROVIDER_DIAGNOSTICS_HEADER in rec.message)
        assert block in diag_log

        # Stashed for the comment path, keyed by qid.
        assert PROVIDER_DIAGNOSTICS_HEADER in block
        diag_lines = [line for line in block.splitlines() if line.startswith("- ")]
        assert [line[2:].split(":", 1)[0] for line in diag_lines] == ["native_search", "gemini_search"]
        statuses = [line.split(":", 1)[1].split("|", 1)[0].strip() for line in diag_lines]
        assert statuses == ["ok", "errored"]
        assert "RuntimeError" in diag_lines[1]

        # Pop semantics: a second pop returns empty (stash must not grow across a batch).
        assert orch.pop_provider_diagnostics(question.id_of_question) == ""
        assert orch.pop_provider_diagnostics(None) == ""

    @pytest.mark.asyncio
    async def test_sink_receives_attempted_and_succeeded_excluding_failures(self, mock_llm, question, monkeypatch):
        """End-to-end guard for the schema-v2 derivation feeding the research sink.

        ``providers_attempted`` is every selected provider in order; ``providers_succeeded``
        is ONLY the ok/fallback ones. This pins the exclusion of ``empty``, ``errored``, AND —
        most importantly — ``inactive`` (AskNews off-season), so a regression that derived
        ``providers_succeeded`` from the attempted list, or included ``inactive``, would fail here.
        The AskNews subscription error is classified as ``inactive``.
        """

        captured: dict = {}

        def sink(**kwargs) -> None:
            captured.update(kwargs)

        orch = ResearchOrchestrator(
            default_llm=mock_llm,
            summarizer_llm=mock_llm,
            research_sink=sink,
        )

        class ForbiddenError(Exception):
            pass

        ok = AsyncMock(return_value="real research prose")
        empty = AsyncMock(return_value="")
        errored = AsyncMock(side_effect=RuntimeError("provider blew up"))
        inactive = AsyncMock(side_effect=ForbiddenError("403011 - subscription is not currently active"))

        selected = [
            (ok, "native_search"),
            (empty, "gemini_search"),
            (errored, "financial_data"),
            (inactive, "asknews"),
        ]

        with patch.object(orch, "_select_research_providers", return_value=selected):
            await orch.run_research(question)

        # Sink fired (question fixture id_of_question=42 satisfies the qid gate).
        assert captured, "research_sink was never called"
        assert captured["providers_attempted"] == ["native_search", "gemini_search", "financial_data", "asknews"]
        # Only the ok provider succeeded — empty, errored, AND inactive are all excluded.
        assert captured["providers_succeeded"] == ["native_search"]
        assert "gemini_search" not in captured["providers_succeeded"]  # empty
        assert "financial_data" not in captured["providers_succeeded"]  # errored
        assert "asknews" not in captured["providers_succeeded"]  # inactive (off-season)

        # provider_results round-trips each per-provider status as a list of dicts.
        statuses = {r["name"]: r["status"] for r in captured["provider_results"]}
        assert statuses == {
            "native_search": "ok",
            "gemini_search": "empty",
            "financial_data": "errored",
            "asknews": "inactive",
        }

    @pytest.mark.asyncio
    async def test_sink_receives_raw_asknews_text_pre_summarization(self, mock_llm, question, monkeypatch):
        """2026-07-18 audit hygiene: the archive stores only the post-summarization
        briefing, so the sink must also receive the raw pre-summarization AskNews
        article text — otherwise FETCH-vs-SUMMARIZE attribution and summarizer
        replays require fresh paid pulls."""

        captured: dict = {}

        def sink(**kwargs) -> None:
            captured.update(kwargs)

        orch = ResearchOrchestrator(
            default_llm=mock_llm,
            summarizer_llm=mock_llm,
            research_sink=sink,
        )
        asknews_payload = "asknews-payload:archived-raw"
        native_payload = "native-search-payload:archive-neighbor"
        summary_payload = "summary-payload:archive-result"
        asknews = AsyncMock(return_value=asknews_payload)
        native = AsyncMock(return_value=native_payload)

        with (
            patch.object(
                orch,
                "_select_research_providers",
                return_value=[(asknews, "asknews"), (native, "native_search")],
            ),
            patch.object(
                orch._summarizer_llm,
                "invoke",
                new_callable=AsyncMock,
                return_value=summary_payload,
            ),
        ):
            research = await orch.run_research(question)

        assert summary_payload in research
        assert asknews_payload not in research
        assert captured["asknews_raw"] == asknews_payload
        assert asknews_payload not in captured["research_text"]


class TestDemoteInnerHeadings:
    """Provider bodies must not carry headings at/above the h2 provider header.

    Otherwise the framework's report_sections_to_markdown raises ("First section
    must be at the highest heading level") and degrades to the [Hashtag] fallback.
    """

    def test_demotes_h1_and_h2_to_at_least_h3(self) -> None:

        body = "# section-a\npayload-a\n## section-b\npayload-b\n### section-c\npayload-c"
        out = _demote_inner_headings(body)
        heading_levels = [len(match.group(1)) for match in re.finditer(r"^(#+)\s", out, re.MULTILINE)]
        original_payloads = [line for line in body.splitlines() if not line.startswith("#")]
        rendered_payloads = [line for line in out.splitlines() if not line.startswith("#")]
        assert heading_levels == [3, 4, 3]
        assert rendered_payloads == original_payloads

    def test_inline_hash_not_treated_as_heading(self) -> None:

        body = "ticket-id #42\n# section-a"
        out = _demote_inner_headings(body)
        assert out.splitlines()[0] == body.splitlines()[0]
        assert [len(match.group(1)) for match in re.finditer(r"^(#+)\s", out, re.MULTILINE)] == [3]

    def test_combined_research_first_section_is_minimum_level(self) -> None:
        """After normalization, every provider's h2 header outranks its body.

        The first section of the combined string must be the minimum heading
        level so the framework wouldn't raise on it.
        """

        # Simulate the assembly: h2 provider header + a body that had its own h1.
        provider_body = "# section-a\npayload-a\n## section-b\npayload-b"
        combined = f"## provider-a\n{_demote_inner_headings(provider_body)}"

        heading_levels = [len(m.group(1)) for m in re.finditer(r"^(#+)\s", combined, re.MULTILINE)]
        assert heading_levels, "precondition: combined must contain headings"
        # The first heading (provider header, h2) must be the minimum.
        assert heading_levels[0] == min(heading_levels)
        assert heading_levels[0] == 2


class TestStagesReportTheirAccountingInsteadOfCounting:
    """The split stages RETURN what happened; the orchestrator owns the counters.

    This is the contract that replaced the mixin inheritance: ``summarize_asknews``
    and ``run_gap_fill_passes`` are callable with no orchestrator at all, and they
    touch no counter. If a future edit moves a ``+= 1`` back inside either module,
    the orchestrator's own bump makes it a DOUBLE count — which reads as two
    degradations where one happened, on exactly the counters that redden CI.
    """

    @pytest.mark.asyncio
    async def test_summarize_asknews_reports_the_soft_fail_reason_without_a_counter(self, mock_llm, question) -> None:
        with patch.object(mock_llm, "invoke", new_callable=AsyncMock, return_value="   "):
            text, reason = await summarize_asknews(question, "raw asknews articles", summarizer_llm=mock_llm)

        assert reason == "blank_output"
        assert text.startswith(SUMMARIZER_SOFT_FAIL_BANNER)

    @pytest.mark.asyncio
    async def test_a_clean_summary_reports_no_reason(self, mock_llm, question) -> None:
        expected_summary = "summary-payload:clean"
        with patch.object(mock_llm, "invoke", new_callable=AsyncMock, return_value=expected_summary):
            text, reason = await summarize_asknews(question, "asknews-payload:clean", summarizer_llm=mock_llm)

        assert (text, reason) == (expected_summary, None)

    @pytest.mark.asyncio
    async def test_run_gap_fill_passes_reports_a_budget_cut_without_a_counter(self, question, monkeypatch) -> None:
        """The fast path skips agentic research and reports the budget cut."""
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")

        research_payload = "research-payload:budget-cut"
        outcome = await run_gap_fill_passes(
            question, research_payload, fast_path=True, is_benchmarking=False, time_budget=None
        )

        assert outcome.budget_cut is True
        assert outcome.research == research_payload
        assert (outcome.v2_payload, outcome.v2_errors) == (None, 0)

    @pytest.mark.asyncio
    async def test_run_gap_fill_passes_reports_a_v2_crash_without_a_counter(self, question, monkeypatch) -> None:
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")

        with patch(
            "metaculus_bot.research.agentic_gap_fill.run_gap_fill_v2",
            new_callable=AsyncMock,
            side_effect=RuntimeError("v2 escaped its own soft-fail"),
        ):
            research_payload = "research-payload:v2-error"
            outcome = await run_gap_fill_passes(
                question, research_payload, fast_path=False, is_benchmarking=False, time_budget=None
            )

        assert outcome.v2_errors == 1
        assert outcome.budget_cut is False
        assert outcome.research == research_payload
