"""The research-side prompts, the clauses gated on what the research actually carries, and the
benchmarking leakage guards.

Critical for the benchmarking carve-out: the higher-level gap-fill tests mock ``_run_analyzer``
entirely, so without these the benchmarking warning could be deleted from a prompt and no test
would catch it, and backtest scores would silently get polluted with prediction-market data.
"""

from datetime import datetime
from typing import ClassVar

import pytest

from metaculus_bot import prompts
from metaculus_bot.prompts import (
    _OUTSIDE_VENUE_MARKET_ODDS_BULLET,
    _SEARCH_LINK_CITATION_CLAUSE,
    _SOURCE_TIER_TAG_INSTRUCTION,
    EVENT_WINDOW_RULE,
    MARKET_SNAPSHOT_SECTION_HEADER,
    TS_ANCHOR_SECTION_HEADER,
    binary_prompt,
    multiple_choice_prompt,
    numeric_prompt,
    stacking_binary_prompt,
    stacking_multiple_choice_prompt,
    stacking_numeric_prompt,
    web_research_prompt,
)
from metaculus_bot.research.agentic.driver_prompt import build_system_prompt
from metaculus_bot.research.section_format import PROVIDER_SECTION_HEADERS
from tests.prompt_builders import (
    _RESEARCH_WITH_MARKETS,
    _binary_q,
    _mc_q,
    _numeric_q,
    _summarizer_prompt,
)


class TestRetiredGapFillPrompts:
    def test_analyzer_resolver_and_section_header_are_absent(self) -> None:
        assert not hasattr(prompts, "gap_fill_analyzer_prompt")
        assert not hasattr(prompts, "gap_fill_search_prompt")
        assert not hasattr(prompts, "GAP_FILL_V1_SECTION_HEADER")


class TestDriverSystemPromptSourceAttribution:
    def test_cross_source_evidence_uses_delivered_refs_and_keeps_each_source(self) -> None:
        collapsed = " ".join(build_system_prompt("2026-09-11").split())
        assert "one or more evidence_refs from numbered passages delivered by research tools" in collapsed
        assert "Do not retype quotes or source URLs" in collapsed
        assert "One text finding may cite multiple sources" in collapsed
        assert "each source keeps its own passage, retrieval method, and origin" in collapsed
        assert "set replaces_finding_id" in collapsed
        assert "verbatim quote from that source" not in collapsed
        assert "supersede the corresponding briefing content" not in collapsed

    def test_visual_evidence_names_delivery_fields_and_interpretation_limit(self) -> None:
        collapsed = " ".join(build_system_prompt("2026-09-11").split())
        assert "set evidence_kind=image" in collapsed
        assert "delivered image_id, its exact source or final URL, and visual_observation" in collapsed
        assert "label numerical readings as transcribed or estimated" in collapsed
        assert "delivery proves which source pixels you saw, not that your interpretation is correct" in collapsed


class TestTsAnchorClause:
    """The numeric prompt surfaces the time-series-anchor pointer ONLY when the
    research actually carries the anchor section header. Binary/MC never mention
    it (the anchor routes to numeric questions only in v1).

    The clause is deliberately NEUTRAL: it describes precisely what the section
    contains and leaves the forecaster to decide how to use it. The old directive
    framing ("CALIBRATED REFERENCE EVIDENCE", "keep your interval close", "do NOT
    widen") was removed 2026-07-18 — the operator chose to state the facts and
    trust the forecasters rather than prescribe usage on an untested feature."""

    _MARKER = "## Time Series Anchor"
    # Directive phrases that must NOT reappear in the neutral clause.
    _BANNED = ("CALIBRATED", "keep your interval", "do not widen", "sharpen your distribution")

    def _assert_no_directives(self, text: str) -> None:
        lowered = text.lower()
        for phrase in self._BANNED:
            assert phrase.lower() not in lowered, f"directive phrase leaked back in: {phrase!r}"

    def test_clause_present_when_section_in_research(self) -> None:
        research = f"Some news.\n\n{TS_ANCHOR_SECTION_HEADER}\n**DGS10** — latest 4.20\n- band ..."
        result = numeric_prompt(_numeric_q(), research=research, lower_bound_message="lbm", upper_bound_message="ubm")
        # Neutral: it points at the section and says what the band is, not how to weigh it.
        assert self._MARKER in result
        lowered = result.lower()
        assert "empirical distribution of the series' own past changes" in lowered
        assert "independent" in lowered
        self._assert_no_directives(result)

    def test_clause_absent_when_section_missing(self) -> None:
        result = numeric_prompt(
            _numeric_q(), research="Just some news, no anchor.", lower_bound_message="lbm", upper_bound_message="ubm"
        )
        # No anchor section -> neither the pointer nor any directive language appears.
        assert "empirical distribution of the series' own past changes" not in result.lower()
        self._assert_no_directives(result)

    def test_clause_not_in_binary_or_mc_even_with_section(self) -> None:
        research = f"{TS_ANCHOR_SECTION_HEADER}\n**DGS10** — latest 4.20"
        assert (
            "empirical distribution of the series' own past changes"
            not in binary_prompt(_binary_q(), research=research).lower()
        )
        assert (
            "empirical distribution of the series' own past changes"
            not in multiple_choice_prompt(_mc_q(), research=research).lower()
        )

    def test_stacking_binary_injects_window(self) -> None:
        q = _binary_q(
            open_time=datetime(2026, 2, 2),
            resolve_time=datetime(2028, 2, 2),
        )
        result = stacking_binary_prompt(q, research="r", base_predictions=["a1", "a2"])
        assert "2026-02-02" in result
        assert "2028-02-02" in result
        assert "Forecasting window" in result

    def test_stacking_multiple_choice_injects_window(self) -> None:
        q = _mc_q(
            open_time=datetime(2026, 4, 4),
            resolve_time=datetime(2028, 4, 4),
        )
        result = stacking_multiple_choice_prompt(q, research="r", base_predictions=["a1", "a2"])
        assert "2026-04-04" in result
        assert "2028-04-04" in result
        assert "Forecasting window" in result

    def test_stacking_numeric_injects_window(self) -> None:
        q = _numeric_q(
            open_time=datetime(2026, 5, 5),
            resolve_time=datetime(2028, 5, 5),
        )
        result = stacking_numeric_prompt(
            q,
            research="r",
            base_predictions=["a1", "a2"],
            lower_bound_message="lbm",
            upper_bound_message="ubm",
        )
        assert "2026-05-05" in result
        assert "2028-05-05" in result
        assert "Forecasting window" in result

    def test_stacking_binary_asserts_on_missing_timestamps(self) -> None:
        q = _binary_q()
        q.open_time = None
        with pytest.raises(AssertionError):
            stacking_binary_prompt(q, research="r", base_predictions=["a"])


class TestWebResearchPromptPrimarySources:
    """The first-pass web-research prompt must steer the model toward primary
    sources (government stats, SEC filings, official docs, scientific
    registries, central banks) — the pattern observed in Preseen-Atlas's
    winning spring-AIB-2026 comments. Matches the primary-source hints
    already present in targeted_search_prompt."""

    # At least 3 of the 4, so the prompt's domain list can evolve without a rename breaking this.
    _EXAMPLE_DOMAINS = (".gov", "sec.gov", "docs.", "who.int")

    def _assert_primary_sources_block_present(self, prompt: str) -> None:
        upper = prompt.upper()
        assert "PRIMARY SOURCES" in upper, "expected a PRIMARY SOURCES block header"
        hits = sum(1 for d in self._EXAMPLE_DOMAINS if d in prompt)
        assert hits >= 3, f"expected ≥3 of {self._EXAMPLE_DOMAINS} in prompt; got {hits}"

    def test_non_benchmarking_contains_primary_sources_block(self) -> None:
        result = web_research_prompt("Will X happen?", resolution_criteria="rc", fine_print="fp", is_benchmarking=False)
        self._assert_primary_sources_block_present(result)

    def test_benchmarking_also_contains_primary_sources_block(self) -> None:
        """The primary-source steer is orthogonal to the benchmarking carve-out
        — it must apply during backtests too (Atlas-style sourcing helps
        regardless of whether prediction markets are banned)."""
        result = web_research_prompt("Will X happen?", resolution_criteria="rc", fine_print="fp", is_benchmarking=True)
        self._assert_primary_sources_block_present(result)

    def test_benchmarking_warning_still_present_when_benchmarking(self) -> None:
        """Regression: adding the primary-sources block must not displace the
        benchmarking warning."""
        result = web_research_prompt("Will X happen?", resolution_criteria="rc", fine_print="fp", is_benchmarking=True)
        lowered = result.lower()
        assert "benchmarking run" in lowered
        assert "data leakage" in lowered

    def test_market_odds_bullet_only_when_not_benchmarking(self) -> None:
        """Regression: the FOCUS AREAS market-odds bullet must still appear only when
        is_benchmarking=False (backtests must not see market data at all)."""
        non_bench = web_research_prompt("Q?", resolution_criteria="rc", fine_print="fp", is_benchmarking=False)
        bench = web_research_prompt("Q?", resolution_criteria="rc", fine_print="fp", is_benchmarking=True)

        assert _OUTSIDE_VENUE_MARKET_ODDS_BULLET in non_bench
        assert _OUTSIDE_VENUE_MARKET_ODDS_BULLET not in bench
        assert "Market-implied or crowd odds" not in bench

    def test_market_odds_bullet_points_away_from_the_covered_venues(self) -> None:
        """Across 42 ranked-era bundles the bullet's covered-venue half produced one
        content-redundant retrieval and three stale prices that contradicted correct
        live snapshot rows, while every realized instance of decisive market evidence
        came from a venue OUTSIDE the four the live snapshot covers (GJO q44869, CME
        FedWatch q45401, Metaculus q20683). So the bullet is narrowed, not removed:
        the outside venues stay named, the four covered ones are ruled out, and the
        price must carry an observation date."""
        prompt = web_research_prompt("Q?", resolution_criteria="rc", fine_print="fp", is_benchmarking=False)
        collapsed = " ".join(prompt.split())

        for outside_venue in ("Metaculus", "Good Judgment Open", "CME FedWatch", "bookmakers"):
            assert outside_venue in collapsed
        assert "Do NOT report Polymarket/Kalshi/Manifold/PredictIt prices from search results" in collapsed
        # The item-2 vintage rule landing on this surface too.
        assert "always name the market and the date you observed the price" in collapsed
        assert "usually days stale" in collapsed

    def test_search_link_style_requires_verbatim_tool_urls(self) -> None:
        """Gemini must emit the exact redirect URLs that the formatter resolves."""
        search_links = web_research_prompt(
            "Q?", resolution_criteria="rc", fine_print="fp", citation_style="search_links"
        )
        markdown = web_research_prompt("Q?", resolution_criteria="rc", fine_print="fp", citation_style="markdown")

        expected_clause = (
            "Cite every factual claim inline as a markdown link [source name](url), copying the url EXACTLY and in "
            "full as the search tool gave it to you (search results come as vertexaisearch.cloud.google.com/"
            "grounding-api-redirect/... links; copy those verbatim, never shorten, rewrite, or reconstruct them). "
            "Only cite urls a tool returned. Do not write numeric citation markers like [1] or [1.2.3]. The SOURCE "
            "TIER TAGS instruction below still applies alongside each link"
        )

        assert expected_clause == _SEARCH_LINK_CITATION_CLAUSE
        assert expected_clause in search_links
        assert "the tool will auto-annotate" not in search_links
        assert "[1.2.3]" not in markdown
        assert "the tool will auto-annotate" not in markdown

    def test_search_link_clause_keeps_source_tier_tags(self) -> None:
        """The search-link clause and tier-tag block are both present in Gemini's prompt."""
        search_links = web_research_prompt(
            "Q?", resolution_criteria="rc", fine_print="fp", citation_style="search_links"
        )
        collapsed = " ".join(search_links.split())

        assert "The SOURCE TIER TAGS instruction below still applies alongside each link" in collapsed
        assert collapsed.index("SOURCE TIER TAGS instruction below") < collapsed.index(
            "SOURCE TIER TAGS: annotate each factual claim"
        )
        assert '"[B: Reuters]"' in collapsed
        assert "otherwise leave the claim untagged" in collapsed
        assert "the tool will auto-annotate" not in collapsed

    def test_vintage_clause_present_for_both_citation_styles(self) -> None:
        """qid 44872: gemini searched correctly, Google attached no grounding, and it
        answered from memory of 2021/2022 OCEARCH press releases restamped as 2026
        plans. The prompt had "say so explicitly" and "DO NOT hallucinate sources"
        and no date discipline at all, so nothing in it made an undated recollection
        look wrong. Shared by both consumers (native search + gemini) on purpose."""
        for citation_style in ("markdown", "search_links"):
            for is_benchmarking in (False, True):
                result = web_research_prompt(
                    "Will X happen?",
                    resolution_criteria="rc",
                    fine_print="fp",
                    citation_style=citation_style,
                    is_benchmarking=is_benchmarking,
                )
                lowered = " ".join(result.lower().split())
                assert "publication date" in lowered
                assert "state when and where it was announced" in lowered
                assert "never present an undated recollection as a current fact" in lowered

    def test_reference_class_frequency_instruction_present(self) -> None:
        """The prompt must ask for historical frequencies (with source and
        denominator) on reference-class questions — prioritizing niche,
        regional, or conditional rates and skipping common knowledge."""
        for is_benchmarking in (False, True):
            result = web_research_prompt(
                "Will X happen?", resolution_criteria="rc", fine_print="fp", is_benchmarking=is_benchmarking
            )
            assert "reference-class reasoning" in result
            assert "historical frequency with its source and denominator" in result
            assert "niche, regional, or conditional" in result
            assert "common knowledge" in result


class TestPredictionMarketFraming:
    """The market clause: its strong-evidence framing, its conditional adjustment, and its gate.

    Anchor when the market's criteria AND resolution date match, discount proportionally to a named
    mismatch, extrapolate across a date-only one, and never carry a "you may deviate from a market"
    carve-out. The clause renders only when the research carries ``MARKET_SNAPSHOT_SECTION_HEADER``.
    The notation-versus-policy split and every receipt are in docs/prompts.md "Test pins".
    """

    def _assert_strong_evidence_framing(self, prompt: str) -> None:
        """Assert the framing, the three reading rules, and the phrases that must be gone.

        Whitespace is collapsed first so no check depends on where ``clean_indents`` wraps a line.
        """
        lowered = " ".join(prompt.lower().split())
        assert "prediction markets are serious evidence, as strong as their liquidity allows" in lowered
        assert "weight them heavily" not in lowered
        assert "its `signal` is strong or deep, it is extremely strong evidence" in lowered
        # The conditional adjustment: match anchors, mismatch discounts.
        assert "resolution date" in lowered
        assert "match" in lowered
        assert "discount" in lowered
        # Date-only mismatch must trigger an explicit extrapolation, not a vague haircut.
        assert "extrapolate" in lowered
        assert "constant-hazard" in lowered or "base-rate-over-time" in lowered
        assert "show the arithmetic" in lowered
        # Rule 1: an other-cut market is the same quantity, so extrapolate rather than haircut.
        assert "`same_quantity_other_cut`" in lowered
        assert "extrapolate from it rather than discount it vaguely" in lowered
        # Rule 2: a matched market's weight follows its liquidity tier; thin never anchors (q45189, Mantic 718).
        assert "weigh a matched market by its `signal`" in lowered
        assert "deep is close to the best estimate available" in lowered
        assert "thin is weak evidence, a noisy hint and never an anchor, however tight its relation" in lowered
        assert "widen around the market's implied value rather than transplant its price" in lowered
        assert "a wide range means the price says little" in lowered
        assert "the liquidity warning governs" not in lowered
        # Rule 3: a ladder is a distribution, never an equality constraint on a tail (q45189).
        assert "is a distribution over that market's own question" in lowered
        assert "read the whole ladder" in lowered
        assert "never treat one outcome's price as an equality constraint" in lowered
        assert "cut the resolving bucket below the forecaster's own prior" in lowered
        # NOTATION is the legend's job; these are the phrases the pre-2026-09 clause duplicated.
        assert "weight each market/crowd signal by its stated liquidity/participation label" not in lowered
        assert "listed in order of evidential value" not in lowered
        assert "realized outcome rather than a forecast" not in lowered
        assert "a market with several outcomes has no single price" not in lowered
        assert "[remaining n]" not in lowered
        assert "inside a counted group with its summed price" not in lowered
        # The old "not beholden" footnote must be gone.
        assert "not beholden" not in lowered
        # The mis-scoped "you may deviate from a market" carve-out undercut the framing.
        assert "deviate from a market" not in lowered

    def _assert_market_clause_absent(self, prompt: str) -> None:
        lowered = " ".join(prompt.lower().split())
        assert "prediction markets are serious evidence" not in lowered
        assert "equality constraint" not in lowered
        assert "weigh a matched market by its `signal`" not in lowered

    def _assert_general_expertise_principle(self, prompt: str) -> None:
        """The prompt-wide directive that a forecaster may draw on its own training
        knowledge to fill research gaps — distinct from any market-specific clause."""
        lowered = " ".join(prompt.lower().split())
        assert "use your own expertise and knowledge, not only the provided research" in lowered
        assert "label the basis of every number or fact your forecast leans on" in lowered

    def test_binary_prompt_frames_markets_as_strong_evidence(self) -> None:
        self._assert_strong_evidence_framing(binary_prompt(_binary_q(), research=_RESEARCH_WITH_MARKETS))

    def test_multiple_choice_prompt_frames_markets_as_strong_evidence(self) -> None:
        self._assert_strong_evidence_framing(multiple_choice_prompt(_mc_q(), research=_RESEARCH_WITH_MARKETS))

    def test_numeric_prompt_frames_markets_as_strong_evidence(self) -> None:
        result = numeric_prompt(
            _numeric_q(), research=_RESEARCH_WITH_MARKETS, lower_bound_message="lbm", upper_bound_message="ubm"
        )
        self._assert_strong_evidence_framing(result)

    def test_market_clause_absent_when_research_carries_no_snapshot(self) -> None:
        """No snapshot section, no market policy: the clause is ~1.5k chars of instruction about
        a table the forecaster does not have, and before the gate every benchmarking, flag-off and
        soft-failed prompt paid for it."""
        self._assert_market_clause_absent(binary_prompt(_binary_q(), research="Just some news."))
        self._assert_market_clause_absent(multiple_choice_prompt(_mc_q(), research="Just some news."))
        self._assert_market_clause_absent(
            numeric_prompt(
                _numeric_q(), research="Just some news.", lower_bound_message="lbm", upper_bound_message="ubm"
            )
        )

    def test_market_clause_not_triggered_by_another_providers_header(self) -> None:
        research = f"{TS_ANCHOR_SECTION_HEADER}\n**DGS10** — latest 4.20"
        self._assert_market_clause_absent(
            numeric_prompt(_numeric_q(), research=research, lower_bound_message="lbm", upper_bound_message="ubm")
        )

    def test_gate_header_is_the_one_the_provider_actually_renders(self) -> None:
        """Pinned against the provider-to-header map rather than a copied string: if the market
        provider's section header ever changes, the gate has to move with it or every prod prompt
        silently loses the clause."""
        assert PROVIDER_SECTION_HEADERS["prediction_market"] is MARKET_SNAPSHOT_SECTION_HEADER
        assert MARKET_SNAPSHOT_SECTION_HEADER == "## Prediction Market Snapshot"

    def test_binary_prompt_carries_general_expertise_principle(self) -> None:
        self._assert_general_expertise_principle(binary_prompt(_binary_q(), research="r"))

    def test_multiple_choice_prompt_carries_general_expertise_principle(self) -> None:
        self._assert_general_expertise_principle(multiple_choice_prompt(_mc_q(), research="r"))

    def test_numeric_prompt_carries_general_expertise_principle(self) -> None:
        result = numeric_prompt(_numeric_q(), research="r", lower_bound_message="lbm", upper_bound_message="ubm")
        self._assert_general_expertise_principle(result)

    def test_market_ask_present_non_benchmarking_absent_benchmarking(self) -> None:
        """Leakage guard: the market/crowd-odds ask in the research prompt is present
        only when NOT benchmarking. This is the mode-dependent surface — the
        forecaster prompts above are mode-agnostic because the provider data is
        suppressed upstream during backtests. Since the bullet was narrowed (it now
        names venues on both sides of the line), a benchmarking prompt must name
        none of them."""
        non_bench = web_research_prompt(
            "Will X happen?", resolution_criteria="rc", fine_print="fp", is_benchmarking=False
        )
        bench = web_research_prompt("Will X happen?", resolution_criteria="rc", fine_print="fp", is_benchmarking=True)

        assert "crowd odds" in non_bench
        assert "crowd odds" not in bench
        for venue in ("Polymarket", "Kalshi", "Manifold", "PredictIt", "Metaculus", "CME FedWatch"):
            assert venue in non_bench, f"expected {venue} named in the narrowed bullet"
            assert venue not in bench, f"{venue} leaked into a benchmarking prompt"


class TestResearchPromptsCarryMcOptions:
    """Every research-side prompt that shows the question must show an MC ballot with it.

    On q44952 (World Yo-Yo champion, MC) no research stage ever saw the candidate list —
    the prompts carried only question_text — and AskNews returned zero mentions of the
    eventual winner even though the ballot named him. A searching model can only query
    names it has been shown, and a summarizer can only relevance-gate articles against
    candidates it knows exist.
    """

    _BALLOT: ClassVar[list[str]] = ["Mir Kim", "Hunter Feuerstein", "Other"]
    _LINE = "Options (in resolution order): Mir Kim | Hunter Feuerstein | Other"

    def test_web_research_prompt_names_the_ballot(self) -> None:
        assert self._LINE in web_research_prompt(
            "Who wins?", resolution_criteria="rc", fine_print="fp", options=self._BALLOT
        )

    def test_summarizer_prompt_names_the_ballot(self) -> None:
        assert self._LINE in _summarizer_prompt(options=self._BALLOT)

    @pytest.mark.parametrize("options", [None, [], ()])
    def test_non_mc_questions_carry_no_options_line(self, options) -> None:
        """Binary and numeric questions have no ballot, and an empty "Options" header invites one."""
        assert "Options (in resolution order)" not in web_research_prompt(
            "Will X happen?", resolution_criteria="rc", fine_print="fp", options=options
        )
        assert "Options (in resolution order)" not in _summarizer_prompt(options=options)


class TestSourceTierTagging:
    """Both TRADITIONAL research prompts (web research + AskNews summarizer)
    must instruct the model to tag factual claims with the A-D source-tier
    vocabulary — otherwise a C-tier aggregator claim arrives in the briefing
    looking identical to a B-tier wire fact and the forecaster prompts'
    provenance ladder has nothing left to weight."""

    def _assert_tier_tag_instruction(self, prompt: str) -> None:
        """Assert the shared source-tier instruction, whitespace collapsed so wrapping cannot matter."""
        collapsed = " ".join(prompt.split())
        assert "SOURCE TIER TAGS" in collapsed
        # Named-outlet examples: the old category examples ("[A: official]", "[C: aggregator]")
        # taught class tags the attribution check cannot verify (Q14333 smoke, 2026-09-24:
        # 10 of 12 Gemini tags were class descriptions).
        for example in (
            '"[A: BLS]"',
            '"[A: Guinness World Records]"',
            '"[B: Reuters]"',
            '"[C: Wikipedia]"',
            '"[D: Reddit]"',
        ):
            assert example in collapsed, f"missing tag example {example}"
        for category_example in ('"[A: official]"', '"[C: aggregator]"', '"[D: social]"'):
            assert category_example not in collapsed, f"category example {category_example} is back"
        lowered = collapsed.lower()
        assert "the specific outlet or publisher" in lowered
        assert "a category is not a name" in lowered
        assert "for a d-tier claim, name the platform or account where it appeared" in lowered
        # The condensed A-D definitions mirror the forecaster ladder's vocabulary.
        assert "official / primary" in lowered
        assert "wire services and papers of record" in lowered
        assert "aggregators, advocacy or partisan outlets" in lowered
        assert "anonymous, social, rumor" in lowered
        # Tag only when the outlet is nameable and the tier clear; never drop a low-tier fact.
        assert "tag only when you can name the outlet and the tier is reasonably clear" in lowered
        assert "otherwise leave the claim untagged" in lowered
        assert "tag only when the tier is reasonably clear" not in lowered
        assert "never discard a fact because its tier is low" in lowered

    def test_web_research_prompt_carries_tier_tag_instruction(self) -> None:
        self._assert_tier_tag_instruction(
            web_research_prompt("Will X happen?", resolution_criteria="rc", fine_print="fp", is_benchmarking=False)
        )

    def test_web_research_prompt_carries_tier_tag_instruction_when_benchmarking(self) -> None:
        """The tier-tag steer is orthogonal to the benchmarking carve-out."""
        self._assert_tier_tag_instruction(
            web_research_prompt("Will X happen?", resolution_criteria="rc", fine_print="fp", is_benchmarking=True)
        )

    def test_search_link_prompt_carries_tier_tag_instruction(self) -> None:
        """Gemini's self-cited search-link prompt is the one whose tags get checked."""
        self._assert_tier_tag_instruction(
            web_research_prompt(
                "Will X happen?", resolution_criteria="rc", fine_print="fp", citation_style="search_links"
            )
        )

    def test_summarizer_prompt_carries_tier_tag_instruction(self) -> None:
        self._assert_tier_tag_instruction(_summarizer_prompt())

    def test_instruction_is_shared_constant_verbatim(self) -> None:
        """Both prompts must interpolate the SAME module-level constant — a
        drift between the two vocabularies would let the summarizer emit tags
        the forecaster ladder doesn't recognize."""
        collapsed_instruction = " ".join(_SOURCE_TIER_TAG_INSTRUCTION.split())
        for prompt in (
            web_research_prompt("Q?", resolution_criteria="rc", fine_print="fp", is_benchmarking=False),
            _summarizer_prompt(),
        ):
            assert collapsed_instruction in " ".join(prompt.split())


class TestAskNewsSummarizerPrompt:
    """The summarizer prompt moved from ResearchOrchestrator._summarize_asknews
    to prompts.py (2026-07). These lock the load-bearing content that
    tests/test_research_orchestrator.py asserts through the orchestrator, plus
    argument threading now that the text is a standalone function."""

    def test_threads_all_arguments(self) -> None:
        prompt = _summarizer_prompt(
            question_text="Will the treaty be in force by 2027?",
            resolution_criteria="Resolves YES if in force.",
            fine_print="Per the depositary's records.",
            open_date="2026-01-02",
            research="ARTICLE BODY HERE",
        )
        assert "Will the treaty be in force by 2027?" in prompt
        assert "Resolves YES if in force." in prompt
        assert "Per the depositary's records." in prompt
        assert "opened on 2026-01-02" in " ".join(prompt.split())
        assert "<research>\nARTICLE BODY HERE\n</research>" in prompt

    def test_retains_window_stamping_and_no_forecast_rules(self) -> None:
        """Regression: the move + tier-tag insertion must not displace the
        summarizer's existing critical rules."""
        collapsed = " ".join(_summarizer_prompt().split())
        assert "Date every fact precisely" in collapsed
        # Display compression only: the pre-window warning semantics must stay intact.
        assert "[PRE-WINDOW — occurred before question open, cannot itself satisfy the criteria]" in collapsed
        assert "FIRST time such a flag appears in the briefing, use the full tag" in collapsed
        assert 'for every subsequent occurrence use the short tag "[PRE-WINDOW]"' in collapsed
        assert "[SINGLE-SOURCE]" in collapsed
        assert "NEVER promote a single-source claim to a confirmed or factual statement" in collapsed
        assert "NEVER include your own forecast, probability estimate, or probability distribution" in collapsed

    def test_preserves_conditionality_rule(self) -> None:
        """BTF-2 lesson: research found a crucial hedge and synthesis dropped the
        conditionality. The summarizer must keep a condition attached to its
        claim, never flattening 'X if Y' into an unconditional 'X'."""
        collapsed = " ".join(_summarizer_prompt().split())
        assert "Preserve conditionality" in collapsed
        assert "keep the condition attached to the claim" in collapsed
        assert "never report a conditional statement as an unconditional one" in collapsed

    def test_supersession_and_deadline_arithmetic_rule(self) -> None:
        """2026-07-18 AskNews audit R2: newer facts govern, superseded ones are
        compressed, and deadline questions must surface the arithmetic inputs
        rather than an unsupported conclusion (the q44255 failure — briefing
        had every input to 'Jun 29 + 10 non-Sundays > Jul 4', did no math, and
        asserted Yes anyway)."""
        collapsed = " ".join(_summarizer_prompt().split())
        assert "state which version governs" in collapsed
        assert "compress the superseded version to one line" in collapsed
        assert "QUOTE the relevant inputs explicitly" in collapsed
        assert "verify the arithmetic" in collapsed
        assert "do not assert a deadline conclusion without showing the facts it rests on" in collapsed

    def test_evidence_age_disclosure_opens_briefing(self) -> None:
        """2026-07-18 AskNews audit R4: the briefing must open with the age of
        the newest directly-relevant evidence, or say no article directly
        reports the resolution quantity (the q44219 failure — a 67-day-old
        leaderboard read as current)."""
        collapsed = " ".join(_summarizer_prompt().split())
        assert "Newest directly-relevant article" in collapsed
        assert "DIRECTLY bears on the resolution" in collapsed
        assert "background rather than signal" in collapsed
        # The disclosure is requirement #1, ahead of the extraction bullets.
        assert collapsed.index("Newest directly-relevant article") < collapsed.index("Extracts ALL facts")

    def test_proportionality_rule_scopes_comprehensiveness(self) -> None:
        """2026-07-18 AskNews audit (operator-designed proportionality rule):
        length tracks decision-relevant content; tangential-only article sets
        yield a short briefing with a screened-out list, and the
        comprehensiveness mandate is scoped to decision-relevant material so
        the two rules can't be read as contradicting."""
        collapsed = " ".join(_summarizer_prompt().split())
        assert "Length must track decision-relevant content, not article count" in collapsed
        assert "Screened out as not decision-relevant" in collapsed
        assert "do not pad with tangential material to appear thorough" in collapsed
        # Comprehensiveness survives, but scoped to decision-relevant material.
        assert "Be COMPREHENSIVE about DECISION-RELEVANT material" in collapsed
        assert "Be COMPREHENSIVE — do not omit relevant details" not in collapsed

    def test_hard_relevance_gate_drops_offtopic_articles(self) -> None:
        """2026-07-18 AskNews audit R3: a hard per-article screen against the
        resolution criteria (the semantic-drift padding class — Microsoft
        surveys and crypto incidents extracted in full for unrelated
        questions). Off-topic articles are DROPPED to a one-line list, not
        summarized 'briefly'."""
        collapsed = " ".join(_summarizer_prompt().split())
        assert "screen each article for relevance to the resolution criteria" in collapsed
        assert "NO direct bearing on how this question resolves" in collapsed
        assert "must be DROPPED entirely" in collapsed
        assert "plausibly affect a forecaster's reasoning on THIS question" in collapsed

    def test_recency_first_ordering_replaces_input_mirroring(self) -> None:
        """2026-07-18 AskNews audit R1: the briefing leads with the newest,
        most resolution-relevant facts instead of mirroring AskNews's
        Historical/Recent input structure (the q44555 failure — obsolete
        chronology buried the live matchup)."""
        collapsed = " ".join(_summarizer_prompt().split())
        assert "lead with the most recent and most resolution-relevant facts" in collapsed
        assert "Do not mirror the raw input's section structure" in collapsed
        assert "organize by recency and relevance to the question" in collapsed
        # The old input-mirroring instruction it replaced must be gone.
        assert "Maintains the section structure" not in collapsed


class TestWebResearchPromptCarriesCriteria:
    """The first-pass search prompt carries the resolution criteria and fine print. From the title
    alone, native search on Mantic 717 answered the previous election's coalition question, and on
    Mantic 718 called the qualifying authorities unspecified when the criteria named them."""

    def test_criteria_and_fine_print_are_in_the_prompt_after_the_question(self) -> None:
        prompt = web_research_prompt(
            "How many launches will the log list?",
            resolution_criteria="Count entries in the Spaceflight Now launch log for 2026.",
            fine_print="Failed and suborbital flights listed in the log count.",
        )
        assert "Count entries in the Spaceflight Now launch log for 2026." in prompt
        assert "Failed and suborbital flights listed in the log count." in prompt
        assert prompt.index("How many launches will the log list?") < prompt.index("RESOLUTION CRITERIA")
        assert "research the exact event, period, units and sources defined here" in prompt
        assert "Fine print (often contains resolution sources):\nFailed and suborbital flights" in prompt

    def test_empty_criteria_and_fine_print_say_none_provided(self) -> None:
        prompt = web_research_prompt("Q?", resolution_criteria="", fine_print="")
        assert prompt.count("(none provided)") == 2

    def test_criteria_present_in_both_citation_styles_and_when_benchmarking(self) -> None:
        for citation_style in ("markdown", "search_links"):
            for is_benchmarking in (False, True):
                prompt = web_research_prompt(
                    "Q?",
                    resolution_criteria="RC-SENTINEL",
                    fine_print="FP-SENTINEL",
                    citation_style=citation_style,
                    is_benchmarking=is_benchmarking,
                )
                assert "RC-SENTINEL" in prompt
                assert "FP-SENTINEL" in prompt


class TestEventWindowRule:
    """Whether pre-open events count depends on what the question measures, and the resolution
    criteria always govern. The summarizer used to say only events after the open date count,
    which is wrong for a cumulative or full-year total (Mantic 718's cumulative plague count, the
    Bundibugyo 2026 case total)."""

    def test_rule_states_criteria_override_and_both_question_shapes(self) -> None:
        collapsed = " ".join(EVENT_WINDOW_RULE.split())
        assert "the resolution criteria always govern" in collapsed
        assert "only occurrences after the question's open date count" in collapsed
        assert "cumulative total or a value over a stated period" in collapsed
        assert "including anything before the open date" in collapsed

    def test_summarizer_carries_the_rule_and_not_the_old_blanket_cutoff(self) -> None:
        prompt = _summarizer_prompt()
        collapsed = " ".join(prompt.split())
        assert EVENT_WINDOW_RULE in collapsed
        assert "only events occurring AFTER" not in collapsed
        assert "can trigger resolution" not in collapsed

    def test_summarizer_pre_window_flag_excludes_events_the_criteria_count(self) -> None:
        collapsed = " ".join(_summarizer_prompt().split())
        assert "Explicitly flag any event from before 2026-03-15 that does NOT count under the rule above" in collapsed
        assert "never flag an event the criteria count, such as a case inside a cumulative period" in collapsed
