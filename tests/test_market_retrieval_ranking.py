"""The ranking stage: the prompt, the parser, and the deterministic fail-open.

``test_order_is_preserved_exactly`` is the regression guard for the whole port. The defect
being fixed is that four per-venue keep/drop calls cannot say which kept row matters most, so
something downstream invented an order — a round-robin venue-fairness pass — and that
invention evicted 43 of 58 wanted rows. Any code that re-sorts, re-scores or "improves" the
model's output re-introduces it.

Second in importance is the ``[]``-versus-fail-open distinction. An empty array is the model
saying nothing here bears on the question, which it did on the two true negatives; conflating
it with a failed call would render 8 rows of near-misses on exactly the questions where the
right answer is silence, and would delete the adaptive-width mechanism the design rests on.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime, timedelta

import pytest

from metaculus_bot.research.market_retrieval.generation import RETRIEVAL_WIDTH
from metaculus_bot.research.market_retrieval.ranking import (
    FP_CHARS,
    MARKET_STALENESS_TIER_CAP_DAYS,
    RANKER_PLACEHOLDERS,
    RANKER_PROMPT,
    RC_CHARS,
    RENDER_BUDGET,
    RULES_CHARS,
    SETTLEMENT_SOURCE_CHARS,
    SETTLEMENT_SOURCES_RENDERED,
    STRONG_TIERS,
    TIER_UNSPECIFIED,
    TIERS,
    WHY_CHARS,
    Pick,
    RankerQuestion,
    RankingShapeRegression,
    RankingUnusable,
    apply_picks,
    build_ranker_prompt,
    cap_stale_top_tier,
    fail_open_slate,
    parse_ranking,
    render_candidate_line,
)
from metaculus_bot.research.market_retrieval.types import MarketMatch, ScalarEstimate, SettlementSource
from metaculus_bot.research.market_retrieval.venues import (
    MANIFOLD_ANSWER_TEXT_MAX_CHARS,
    MANIFOLD_TOP_ANSWERS_RENDERED,
)
from tests.test_market_retrieval_generation import Platform

# Chars per token, the measured calibration for this prompt shape. Used instead of a tokenizer
# so the budget test stays dependency-free and deterministic.
CHARS_PER_TOKEN = 3.88

# Ceiling on the ranker prompt at the pool scale the design was MEASURED at: ~100 Kalshi + ~30
# Polymarket + ~15 Manifold (the venue searches return ~10 rows per query and dedup hard, so
# their width-60 ceilings are rarely approached) + the full 197-market PredictIt universe. That
# pool measures 35,875 estimated tokens (2026-08-05, was 35,760 before the multi-outcome answers
# segment: 5 of the 15 Manifold rows now carry one, for +84 tokens), which lands inside the spec's
# own 36.3k-median / 39.4k-worst arithmetic — so 50,000 is ~39% headroom and catches silent
# line-format growth.
#
# For scale, not as the binding constraint: luna's context window is 1,050,000 tokens (verified
# live 2026-08-04), so this prompt is ~3% of it. The ceiling guards OUR line format, not the
# model's limits.
MARKET_RANKER_PROMPT_TOKEN_CEILING = 50_000

# Ceiling on the degenerate case: every per-venue width saturated (100/60/60) AND every field at
# its cap simultaneously. That measures 86,316 estimated tokens — 2.4x the measured-scale pool —
# because the caps sit well above the real distributions on purpose (Kalshi `rules_primary` is
# p50=134 / p90=174 against a 700 cap, so the cap "truncates nothing real" rather than describing
# a typical row). This bound pins the CAPS and the widths themselves, which the measured-scale
# assertion above cannot see.
#
# 90,000 is now only ~4% headroom, down from ~8%: the multi-outcome answers segment costs 3,294
# tokens here (all 60 Manifold rows multi-outcome, 3 answers each at the 60-char cap) against 84
# at measured scale, because the saturation assumption is 20x the real 30% multi-outcome share and
# 5x the real 10-13-char answer texts. The bound was left at 90,000 deliberately rather than
# nudged, so it stays a live tripwire — but it is close enough now that the next raised cap or
# width has to RE-DERIVE it from a measurement, not add slack to clear itself.
#
# Worth knowing before either number is edited: the two assertions catch different regressions. A
# new candidate-line segment moves both. Raising a rules cap or a retrieval width moves only this
# one. And a fully-saturated pool does NOT fit the 50,000 ceiling — that ceiling was sized
# against the measured (unsaturated) pools, which is why it is asserted against one.
MARKET_RANKER_PROMPT_SATURATED_TOKEN_CEILING = 90_000

QUESTION = RankerQuestion(
    title="Will US unemployment exceed 4.5% in June 2026?",
    qtype="binary",
    unit="percent",
    resolution_criteria="Resolves per the BLS U-3 release.",
    fine_print="Revisions do not count.",
)


def _row(
    platform: Platform = "kalshi",
    *,
    title: str = "A market",
    market_id: str = "M-1",
    rules: str = "",
    sub_title: str = "",
    resolved: bool = False,
    sources: tuple[SettlementSource, ...] = (),
    volume: float | None = None,
    bettors: int | None = None,
    answers: tuple[tuple[str, float], ...] = (),
    close: datetime | None = None,
) -> MarketMatch:
    return MarketMatch(
        platform=platform,
        market_title=title,
        market_url=f"https://example.test/{market_id}",
        implied_prob_yes=None if answers else 0.5,
        bid=None,
        ask=None,
        spread=None,
        volume_24h=None,
        close_time=close,
        is_resolved=resolved,
        match_confidence=1.0,
        raw_rules=rules,
        total_volume=volume,
        num_bettors=bettors,
        venue_market_id=market_id,
        sub_title=sub_title,
        settlement_sources=sources,
        top_answers=answers,
    )


def _pool(n: int, platform: Platform = "kalshi") -> list[MarketMatch]:
    return [_row(platform, title=f"Market {i}", market_id=f"{platform}-{i}") for i in range(n)]


class TestParseRanking:
    def test_an_empty_array_is_a_valid_answer(self) -> None:
        """The whole adaptive-width mechanism. It must NOT raise, because raising is what
        triggers fail-open, and a fail-open on a true negative renders 8 near-misses."""
        assert parse_ranking("[]", 10) == []

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "   ",
            "I could not find any relevant markets.",
            '{"i": 0}',
            "[unclosed",
        ],
    )
    def test_unreadable_output_fails_open(self, text: str) -> None:
        with pytest.raises(RankingUnusable):
            parse_ranking(text, 10)

    def test_an_array_wrapped_in_an_object_is_still_read(self) -> None:
        """Leniently, and on purpose: the first array of ranking objects is decoded, so a model
        that wraps its answer does not cost the question its whole ranking."""
        assert [pick.index for pick in parse_ranking('{"picks": [{"i": 0}, {"i": 2}]}', 10)] == [0, 2]

    def test_a_bracket_inside_a_narrated_string_does_not_shadow_the_real_array(self) -> None:
        """The array scan walks candidates instead of taking the first `[` it sees, because a
        bracket inside a JSON string literal is a `[` like any other. `[3]` decodes to a list of
        ints, which cannot be a ranking, so the scan advances to the array that holds picks."""
        assert [pick.index for pick in parse_ranking('{"note": "see [3]", "picks": [{"i": 1}]}', 10)] == [1]

    @pytest.mark.parametrize(
        "text",
        [
            '{"excluded": [], "picks": [{"i": 1}, {"i": 4}]}',
            '{"picks": [{"i": 1}, {"i": 4}], "excluded": []}',
        ],
    )
    def test_an_empty_helper_array_does_not_shadow_the_real_picks(self, text: str) -> None:
        """An empty array is a valid ANSWER but it is not evidence there is no better one.

        The scan used to return the first empty array the moment it decoded one, so a wrapped
        completion carrying a helper key rendered ZERO markets whenever that key happened to sort
        before the picks — the two orderings here returned `[]` and `[1, 4]` respectively off the
        same content. Silent, total, and decided by nothing but JSON key order, which is why both
        orderings are pinned rather than just the broken one.
        """
        assert [pick.index for pick in parse_ranking(text, 10)] == [1, 4]

    @pytest.mark.parametrize(
        "text",
        [
            '{"excluded": [{"reason": "different country"}], "picks": [{"i": 1, "tier": "weak"}, {"i": 4}]}',
            '{"picks": [{"i": 1, "tier": "weak"}, {"i": 4}], "excluded": [{"reason": "different country"}]}',
        ],
    )
    def test_a_dict_bearing_helper_array_does_not_shadow_the_real_picks(self, text: str) -> None:
        """The dict-bearing sibling of the empty-helper bug, and the worse of the two.

        A helper array of REASON objects satisfies any "holds a dict" test, so the old scan
        returned it the moment it decoded one and `parse_ranking` then skipped every entry for
        want of an `"i"` key: the question reached the caller as `ranked` with zero rows and lost
        its whole market snapshot, with only the "yielded no usable pick" WARN as a trace. An
        `"i"` key is what makes an array unambiguously the picks, so the scan holds a dict-bearing
        array as a mere fallback and keeps looking. Both key orders are pinned because key order
        is the only thing that decided the outcome.
        """
        assert [pick.index for pick in parse_ranking(text, 10)] == [1, 4]

    def test_a_dict_bearing_array_without_an_index_key_is_still_the_fallback(self) -> None:
        """Deferring the dict-bearing array must not DISCARD it either. When nothing carrying
        `"i"` turns up, the remembered one has to reach the shape-regression raise — a renamed
        index key is a genuine defect and must not pass silently as the valid empty answer, which
        is what returning `[]` from here would look like downstream."""
        with pytest.raises(RankingShapeRegression, match="yielded no usable pick"):
            parse_ranking('{"picks": [{"index": 0}, {"index": 1}]}', 10)

    @pytest.mark.parametrize("text", ["[]", '{"picks": []}', '{"excluded": [], "picks": []}'])
    def test_a_completion_whose_arrays_are_all_empty_is_the_valid_empty_answer(self, text: str) -> None:
        """The other half of the contract, and the reason the fix cannot simply skip empties.

        Deferring an empty array must not DISCARD it: when no dict-bearing array turns up, the
        remembered empty one is the model's "nothing bears on this" and has to parse rather than
        raise, because raising is what triggers fail-open and a fail-open on a true negative
        renders 8 near-misses.
        """
        assert parse_ranking(text, 10) == []

    @pytest.mark.parametrize("literal", ["Infinity", "-Infinity", "1e400"])
    def test_a_non_finite_index_skips_that_entry_and_keeps_its_siblings(self, literal: str) -> None:
        """`json.loads` accepts the bare literals `Infinity` / `-Infinity` and overflowing float
        literals, and `int(inf)` raises OverflowError — which is neither TypeError nor ValueError,
        so it escaped `_rank_pool`'s `except RankingUnusable`, reached the snapshot-level net and
        discarded the WHOLE prediction-market snapshot. One bad entry must cost that entry."""
        picks = parse_ranking(f'[{{"i": {literal}}}, {{"i": 2}}]', 10)

        assert [pick.index for pick in picks] == [2]

    def test_an_index_past_the_int_conversion_cap_fails_open_rather_than_raising_valueerror(self) -> None:
        """CPython caps int-from-string conversion at 4300 digits and raises a BARE ValueError
        from `json.loads` itself — which `json.JSONDecodeError` does not cover, so a narrower
        catch on the decode rung would let it escape exactly as the OverflowError above did.
        Fail-open is the correct outcome: the array never decoded, so there are no picks."""
        with pytest.raises(RankingUnusable):
            parse_ranking('[{"i": ' + "9" * 5000 + "}]", 10)

    def test_a_well_formed_array_followed_by_bracket_bearing_prose_still_parses(self) -> None:
        """The measured weakness of the retired widest-bracket slice: it ran from the first `[`
        to the LAST `]` anywhere in the output, so ordinary narration citing indices made a
        perfectly good ranking unreadable and cost the question its whole snapshot."""
        text = '[{"i": 1}, {"i": 4}]\nExcluded: [3] and [7] as off-topic.'

        assert [pick.index for pick in parse_ranking(text, 10)] == [1, 4]

    def test_an_array_of_bare_indices_is_unusable_rather_than_an_empty_answer(self) -> None:
        """A shape regression, and one the "usable array" rule catches outright: bare ints carry
        no tier and no `i`, so the scan finds no array of ranking objects and fails open to the
        deterministic slate. That is strictly better than the old behaviour, where it returned
        `[]` and was indistinguishable from the model's valid "nothing bears on this"."""
        with pytest.raises(RankingUnusable):
            parse_ranking("[0, 1, 2]", 10)

    def test_a_renamed_index_key_fails_open_instead_of_passing_as_an_empty_answer(self) -> None:
        """An array of OBJECTS with the wrong key is a usable ARRAY, so it parses and yields no
        pick — and while that returned `[]`, it reached the caller as `ok(0)`, byte-identical to a
        genuine `[]` in the token, the telemetry line and the render. Since the render gained its
        deliberate-empty sentence, that identity put "none was judged to bear on it" in front of a
        forecaster on output whose shape we could not read. Raising routes it to the fail-open
        slate and the `[ranking unavailable]` marker instead."""
        with pytest.raises(RankingShapeRegression, match="renamed index key"):
            parse_ranking('[{"index": 0}, {"index": 1}]', 10)

    def test_every_index_hallucinated_past_the_pool_is_a_shape_regression(self) -> None:
        """The other half of the same class: the model named rows, none of which exist. It clearly
        did not mean "nothing here bears on the question", so the honest outcome is the degraded
        slate rather than the deliberate-empty sentence."""
        with pytest.raises(RankingShapeRegression):
            parse_ranking('[{"i": 41}, {"i": 42}]', 10)

    def test_a_shape_regression_is_catchable_as_the_base_class(self) -> None:
        """`_rank_pool` catches `RankingUnusable` and nothing narrower, so the subclass exists for
        telemetry only. If it stopped being a subclass, the exception would sail past the fail-open
        to the snapshot-level net and discard the WHOLE prediction-market snapshot."""
        assert issubclass(RankingShapeRegression, RankingUnusable)
        with pytest.raises(RankingUnusable):
            parse_ranking('[{"index": 0}]', 10)

    def test_unreadable_output_is_not_labelled_a_shape_regression(self) -> None:
        """The two failures get different `reason=` values in the caller's WARN, and they mean
        different things: prose means the model answered badly, a shape regression means OUR
        prompt/parser contract broke. Only the base class may be raised for prose."""
        with pytest.raises(RankingUnusable) as excinfo:
            parse_ranking("I could not decide.", 10)
        assert not isinstance(excinfo.value, RankingShapeRegression)

    def test_a_genuinely_empty_array_neither_raises_nor_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        """The control. `[]` is the adaptive-width mechanism working, so it must stay silent AND
        keep parsing — a fail-open on a true negative renders 8 near-misses, and a WARN on every
        true negative is how an operator learns to ignore the channel."""
        with caplog.at_level(logging.WARNING):
            assert parse_ranking("[]", 10) == []
        assert caplog.messages == []

    def test_order_is_preserved_exactly(self) -> None:
        """THE regression guard: nothing may re-sort the model's ranking, not by tier, not by
        index, not by venue."""
        text = """[
          {"i": 7, "tier": "weak", "why": "loose correlate"},
          {"i": 0, "tier": "same_quantity_same_date", "why": "same series, same month"},
          {"i": 3, "tier": "driver_or_consequence", "why": "a driver"}
        ]"""

        picks = parse_ranking(text, 10)

        assert [pick.index for pick in picks] == [7, 0, 3]
        assert [pick.tier for pick in picks] == ["weak", "same_quantity_same_date", "driver_or_consequence"]

    def test_out_of_range_indices_drop(self) -> None:
        """A hallucinated index names no real market, so there is nothing to render for it."""
        picks = parse_ranking('[{"i": 0}, {"i": 99}, {"i": -1}, {"i": 2}]', 3)

        assert [pick.index for pick in picks] == [0, 2]

    def test_duplicate_indices_collapse_to_the_first_occurrence(self) -> None:
        """First occurrence is the best-ranked one, so keeping the later duplicate would
        silently demote the row."""
        text = '[{"i": 1, "why": "first"}, {"i": 1, "why": "second"}]'

        picks = parse_ranking(text, 5)

        assert [(pick.index, pick.why) for pick in picks] == [(1, "first")]

    def test_an_unknown_tier_becomes_unspecified_without_dropping_the_row(self) -> None:
        """Recall-first: a typo in a label is not evidence the market is irrelevant."""
        picks = parse_ranking('[{"i": 0, "tier": "sort_of_related", "why": "x"}, {"i": 1}]', 5)

        assert [pick.tier for pick in picks] == [TIER_UNSPECIFIED, TIER_UNSPECIFIED]
        assert [pick.index for pick in picks] == [0, 1]

    def test_every_documented_tier_survives_verbatim(self) -> None:
        text = "[" + ", ".join(f'{{"i": {i}, "tier": "{tier}"}}' for i, tier in enumerate(TIERS)) + "]"

        assert [pick.tier for pick in parse_ranking(text, len(TIERS))] == list(TIERS)

    def test_output_truncates_at_the_budget(self) -> None:
        text = "[" + ", ".join(f'{{"i": {i}}}' for i in range(20)) + "]"

        picks = parse_ranking(text, 20)

        assert len(picks) == RENDER_BUDGET
        assert [pick.index for pick in picks] == list(range(RENDER_BUDGET))

    def test_a_fenced_array_parses(self) -> None:
        assert [pick.index for pick in parse_ranking('```json\n[{"i": 2}]\n```', 5)] == [2]

    def test_prose_around_the_array_is_tolerated(self) -> None:
        assert [pick.index for pick in parse_ranking('Here you go:\n[{"i": 1}]\nHope that helps.', 5)] == [1]

    def test_the_why_phrase_is_capped(self) -> None:
        picks = parse_ranking('[{"i": 0, "why": "' + "x" * 400 + '"}]', 1)

        assert len(picks[0].why) == WHY_CHARS

    def test_entries_without_a_usable_index_are_skipped(self) -> None:
        picks = parse_ranking('[{"tier": "weak"}, "not an object", {"i": "abc"}, {"i": 1}]', 5)

        assert [pick.index for pick in picks] == [1]

    def test_an_empty_pool_makes_every_index_out_of_range(self) -> None:
        """Structurally the all-indices-out-of-range regression, so it raises — and harmlessly:
        `_rank_pool` short-circuits an empty pool before the ranking call ever runs, and
        `fail_open_slate([])` is `[]` anyway, so the fail-open renders nothing either way."""
        with pytest.raises(RankingShapeRegression):
            parse_ranking('[{"i": 0}]', 0)


class TestApplyPicks:
    def test_rows_are_stamped_in_the_models_order(self) -> None:
        pool = _pool(5)
        picks = [Pick(index=3, tier="weak", why="third"), Pick(index=0, tier="same_quantity_same_date", why="best")]

        rows = apply_picks(pool, picks)

        assert [row.venue_market_id for row in rows] == ["kalshi-3", "kalshi-0"]
        assert [row.rank for row in rows] == [0, 1]
        assert [row.relation_tier for row in rows] == ["weak", "same_quantity_same_date"]
        assert [row.relevance_label for row in rows] == ["third", "best"]

    def test_the_pool_rows_are_not_mutated(self) -> None:
        """Provider-health reads field presence off the POOL after ranking, and a rendered row
        is also a pool row."""
        pool = _pool(2)

        apply_picks(pool, [Pick(index=0, tier="weak", why="w")])

        assert pool[0].rank is None
        assert pool[0].relation_tier == ""


class TestCapStaleTopTier:
    """The deterministic staleness backstop on the top relation tier.

    Dates taken from the measured case, q45163: the question opened 2026-08-09 and its
    best-ranked market had stopped trading on 2026-02-27, roughly five months earlier, while still
    rendering `status=open` because Manifold's soft close dates leave `is_resolved` false. What the
    cap asserts is narrow — a market that closed long before the question was askable is not
    resolving on the question's date — and everything else about the row is left alone, because the
    pipeline's measured stance is that a wrongly excluded market is evidence the forecaster never
    sees. (These fixture instants give 163 days; the archived row's own close is 23:59 that day, so
    prod would have recorded 162.)
    """

    QUESTION_OPENED = datetime(2026, 8, 9, 9, 0, tzinfo=UTC)
    STALE_CLOSE = datetime(2026, 2, 27, tzinfo=UTC)

    def _capped_row(self) -> MarketMatch:
        picks = [Pick(index=0, tier=TIERS[0], why="conditional country market")]
        pool = [_row("manifold", close=self.STALE_CLOSE)]
        return cap_stale_top_tier(apply_picks(pool, picks), question_open_time=self.QUESTION_OPENED)[0]

    def test_a_market_closed_five_months_before_the_question_opened_loses_the_top_tier(self) -> None:
        row = self._capped_row()

        assert row.relation_tier == "same_quantity_other_cut"
        assert row.tier_cap_note == "demoted from same-date: closed 163d before the question opened"

    def test_the_note_states_the_demotion_once_and_not_the_withdrawn_grade(self) -> None:
        """The note used to close with "(ranker said same_quantity_same_date)", which restated the
        vocabulary word the cap had just withdrawn at the end of a rendered cell — in a table whose
        preamble tells the forecaster to anchor on a same-date market's price, and directly ahead of
        the ranker's own same-date phrase in the same cell. The grade stays recoverable without it:
        only the top tier is ever capped, so a note at all means the ranker said tier 1."""
        note = self._capped_row().tier_cap_note

        assert TIERS[0] not in note
        assert "ranker said" not in note
        assert note.startswith("demoted from same-date:"), "the shape the rendered legend defines"

    def test_the_demoted_row_keeps_its_rank_price_and_the_rankers_own_phrase(self) -> None:
        """Disclosure, not a drop: the note is additive and nothing else about the row moves. The
        ranker's phrase in particular stays verbatim, so the archive still records what the model
        said about a row our arithmetic overruled."""
        row = self._capped_row()

        assert row.rank == 0
        assert row.implied_prob_yes == 0.5
        assert row.relevance_label == "conditional country market"
        assert row.close_time == self.STALE_CLOSE

    def test_exactly_one_rung_down_never_two(self) -> None:
        """`driver_or_consequence` is what the forecaster prompt calls context rather than an
        anchor, and a resolved market on an adjacent cut of the same quantity is genuinely
        valuable — it says what happened. So the cap stops at tier 2."""
        assert self._capped_row().relation_tier == TIERS[1]

    @pytest.mark.parametrize("tier", [TIERS[1], TIERS[2], TIERS[3], TIER_UNSPECIFIED])
    def test_only_the_top_tier_is_capped(self, tier: str) -> None:
        """q45163's own offender was graded tier 2, so this pass would not have touched it. That is
        deliberate: the render's `(Nd ago)` disclosure on the close cell and the prompt's recency
        bullet are what cover the sub-top-tier case."""
        rows = cap_stale_top_tier(
            apply_picks([_row(close=self.STALE_CLOSE)], [Pick(index=0, tier=tier, why="w")]),
            question_open_time=self.QUESTION_OPENED,
        )

        assert rows[0].relation_tier == tier
        assert rows[0].tier_cap_note == ""

    @pytest.mark.parametrize(
        ("close", "reason"),
        [
            (datetime(2026, 8, 8, tzinfo=UTC), "closed the day before the question opened"),
            (datetime(2026, 6, 10, tzinfo=UTC), "60 days before, exactly at the threshold"),
            (datetime(2026, 12, 31, tzinfo=UTC), "closes well after the question opened"),
            (None, "the venue published no close date"),
        ],
    )
    def test_a_market_that_is_not_egregiously_stale_keeps_its_grade(self, close: datetime | None, reason: str) -> None:
        rows = cap_stale_top_tier(
            apply_picks([_row(close=close)], [Pick(index=0, tier=TIERS[0], why="same series, same month")]),
            question_open_time=self.QUESTION_OPENED,
        )

        assert rows[0].relation_tier == TIERS[0], reason
        assert rows[0].tier_cap_note == "", reason

    def test_one_day_past_the_threshold_fires(self) -> None:
        """Pinned beside the exactly-at-threshold case above so the boundary is a decision rather
        than an accident of arithmetic."""
        rows = cap_stale_top_tier(
            apply_picks(
                [_row(close=self.QUESTION_OPENED - timedelta(days=MARKET_STALENESS_TIER_CAP_DAYS + 1))],
                [Pick(index=0, tier=TIERS[0], why="w")],
            ),
            question_open_time=self.QUESTION_OPENED,
        )

        assert rows[0].relation_tier == TIERS[1]

    def test_a_question_with_no_open_time_caps_nothing(self) -> None:
        """Nothing to compare against, so the ranker's grade stands. Metaculus does publish
        `open_time`, but the pipeline reads the question duck-typed and a replay tool may not."""
        rows = cap_stale_top_tier(
            apply_picks([_row(close=self.STALE_CLOSE)], [Pick(index=0, tier=TIERS[0], why="w")]),
            question_open_time=None,
        )

        assert rows[0].relation_tier == TIERS[0]
        assert rows[0].tier_cap_note == ""

    def test_a_naive_question_open_time_does_not_raise(self) -> None:
        """Venue close times are UTC-aware by construction (`http.parse_iso`); a naive open time
        from a caller would otherwise raise inside the ranking stage, where the snapshot-level net
        turns it into an empty snapshot for the whole question."""
        rows = cap_stale_top_tier(
            apply_picks([_row(close=self.STALE_CLOSE)], [Pick(index=0, tier=TIERS[0], why="w")]),
            question_open_time=datetime(2026, 8, 9, 9, 0),
        )

        assert rows[0].relation_tier == TIERS[1]

    def test_the_input_rows_are_not_mutated(self) -> None:
        """Same reason `apply_picks` returns copies: provider-health reads field presence off the
        pool after ranking, and a rendered row is also a pool row."""
        ranked = apply_picks([_row(close=self.STALE_CLOSE)], [Pick(index=0, tier=TIERS[0], why="w")])

        cap_stale_top_tier(ranked, question_open_time=self.QUESTION_OPENED)

        assert ranked[0].relation_tier == TIERS[0]
        assert ranked[0].tier_cap_note == ""

    def test_an_empty_slate_is_returned_unchanged(self) -> None:
        assert cap_stale_top_tier([], question_open_time=self.QUESTION_OPENED) == []

    def test_the_capped_tier_stays_in_the_vocabulary(self) -> None:
        """The load-bearing shape constraint: `STRONG_TIERS` membership picks the rendered
        preamble and every tier-conditioned residual cut tests the cell by equality, so the
        demotion has to move the tier to another vocabulary word and put its prose somewhere
        else."""
        row = self._capped_row()

        assert row.relation_tier in TIERS
        assert row.relation_tier in STRONG_TIERS


class TestFailOpenSlate:
    def test_the_slate_is_the_head_of_what_the_model_was_shown(self) -> None:
        """A fail-open must be a TRUNCATION of the input, not a different pipeline — which is
        also why the prompt presents candidates in pool order."""
        pool = _pool(20)

        slate = fail_open_slate(pool)

        assert [row.venue_market_id for row in slate] == [f"kalshi-{i}" for i in range(RENDER_BUDGET)]
        assert [row.rank for row in slate] == list(range(RENDER_BUDGET))

    def test_the_slate_carries_no_tier_or_label(self) -> None:
        """An unranked slate must not present as a confident ranking: the empty tier is what
        selects the neutral preamble and suppresses the strong header downstream."""
        slate = fail_open_slate(_pool(3))

        assert {row.relation_tier for row in slate} == {""}
        assert {row.relevance_label for row in slate} == {""}

    def test_an_empty_pool_yields_an_empty_slate(self) -> None:
        assert fail_open_slate([]) == []


class TestCandidateLine:
    def test_the_segments_appear_in_the_documented_order(self) -> None:
        row = _row(
            title="US unemployment rate",
            sub_title="Above 4.5%",
            rules="Resolves per BLS U-3.",
            resolved=True,
            sources=(SettlementSource(name="Bureau of Labor Statistics", url="https://bls.gov"),),
            volume=100_000.0,
        )
        row.close_time = __import__("datetime").datetime(2026, 6, 30, tzinfo=__import__("datetime").timezone.utc)

        line = render_candidate_line(4, row)

        assert line.startswith("[4] (kalshi) US unemployment rate | Above 4.5% | closes: 2026-06-30 | RESOLVED |")
        segments = [segment.strip() for segment in line.split("|")]
        assert segments[4].startswith("liquidity: deep")
        assert segments[5] == "settles via: Bureau of Labor Statistics"
        assert segments[6] == "rules: Resolves per BLS U-3."

    def test_empty_segments_are_omitted(self) -> None:
        line = render_candidate_line(0, _row(title="Bare row"))

        assert line == "[0] (kalshi) Bare row | liquidity: no-liquidity-data"

    def test_a_sub_title_equal_to_the_title_is_omitted(self) -> None:
        line = render_candidate_line(0, _row(title="Same", sub_title="Same"))

        assert line.count("Same") == 1

    def test_only_the_first_three_settlement_sources_render(self) -> None:
        """Kalshi lists as many as a dozen and the tail is boilerplate."""
        sources = tuple(SettlementSource(name=f"Source {i}", url=f"https://s{i}.test") for i in range(10))

        line = render_candidate_line(0, _row(sources=sources))

        assert "settles via: Source 0; Source 1; Source 2 |" in line + " |"
        assert "Source 3" not in line

    def test_a_long_settlement_source_name_is_capped(self) -> None:
        sources = (SettlementSource(name="N" * 500, url="https://s.test"),)

        line = render_candidate_line(0, _row(sources=sources))

        assert "N" * 90 in line
        assert "N" * 91 not in line

    def test_rules_are_capped_per_venue(self) -> None:
        """Set at measured distributions: Kalshi's p90 is 174 chars so 700 truncates nothing
        real, while Polymarket's median description is 900 and is the biggest token lever."""
        for platform in ("kalshi", "polymarket", "manifold"):
            line = render_candidate_line(0, _row(platform, rules="r" * 5000))  # type: ignore[arg-type]
            rendered = line.split("rules: ", 1)[1]
            assert len(rendered) == RULES_CHARS[platform]

    def test_predictit_omits_the_constant_liquidity_segment(self) -> None:
        """The label is a constant for this venue, so repeating it on ~197 candidate lines
        spends prompt tokens carrying zero information. The venue-block header says it once."""
        line = render_candidate_line(0, _row("predictit", rules="contracts: A, B"))

        assert "liquidity:" not in line
        assert "no-liquidity-data" not in line

    def test_a_manifold_row_still_carries_its_liquidity_label(self) -> None:
        line = render_candidate_line(0, _row("manifold", bettors=5))

        assert "liquidity: thin" in line

    def test_a_multi_outcome_row_carries_its_leading_answers(self) -> None:
        """The one segment on this line that quotes a price, and the only thing a multi-outcome
        row has to offer beyond its title: Manifold publishes no market-level probability for one,
        so without this the ranker sees a bare question and no evidence of what it measures."""
        row = _row(
            "manifold",
            title="How high will the US gas price get in 2026?",
            bettors=47,
            rules="Per AAA.",
            answers=(("Over $4.60", 0.4992), ("Over $4.65", 0.3723), ("Over $4.70", 0.2765)),
        )

        line = render_candidate_line(0, row)

        assert "answers: Over $4.60 50% | Over $4.65 37% | Over $4.70 28%" in line
        segments = [segment.strip() for segment in line.split("|")]
        assert segments.index("answers: Over $4.60 50%") < segments.index("rules: Per AAA.")

    def test_a_binary_row_gains_no_answers_segment(self) -> None:
        """The flip must be invisible on the ~97% of the pool that is not multi-outcome, or every
        Kalshi, Polymarket and PredictIt line pays for it."""
        for platform in ("kalshi", "polymarket", "manifold", "predictit"):
            line = render_candidate_line(0, _row(platform, rules="r"))  # type: ignore[arg-type]

            assert "answers:" not in line

    def test_an_integral_answer_probability_renders_without_a_decimal_tail(self) -> None:
        """A resolved ladder rung prices at exactly 1.0, which is most of the answers on a real
        threshold market — `100%`, not `100.0%`, so the segment stays one glanceable phrase."""
        row = _row("manifold", bettors=47, answers=(("Over $4.00", 1.0), ("Over $4.60", 0.4992)))

        assert "answers: Over $4.00 100% | Over $4.60 50%" in render_candidate_line(0, row)

    def test_a_scalar_row_names_its_scale_and_never_its_value(self) -> None:
        """A scalar market's BOUNDS are a relevance signal the way answer labels are — "0 to 250" on
        a market titled for an age confirms it trades years, and it is the only hint that this
        candidate is scalar at all rather than a binary whose price went missing. Its VALUE is a
        price, and this line quotes no venue's price, so the value stays out.
        """
        row = _row("manifold", title="Age of the oldest person alive in 2100?", bettors=12, rules="Per Wikipedia.")
        row.scalar_estimate = ScalarEstimate(value=120.96691732988944, minimum=0.0, maximum=250.0)

        line = render_candidate_line(0, row)

        assert "scale: 0 to 250" in line
        assert "120" not in line, "the value is a price and this line quotes none"
        assert "0.48" not in line, "the value is a price and this line quotes none"
        segments = [segment.strip() for segment in line.split("|")]
        assert segments.index("scale: 0 to 250") < segments.index("rules: Per Wikipedia.")

    def test_a_log_scale_row_labels_the_scale_as_logarithmic(self) -> None:
        """Where a value sits between the bounds reads differently on a log axis; the ranker is
        judging what the market measures, and a 1-to-10-million log scale is a different quantity
        shape from a linear one."""
        row = _row("manifold", bettors=12)
        row.scalar_estimate = ScalarEstimate(value=609.0, minimum=1.0, maximum=10_000_000.0, is_log_scale=True)

        assert "log scale: 1 to 10,000,000" in render_candidate_line(0, row)

    def test_a_scalar_row_with_no_bounds_gains_no_segment(self) -> None:
        """Nothing to say about a scale the venue omitted, and an empty `scale:` segment would spend
        prompt tokens saying it — the same rule every other segment on this line follows."""
        row = _row("manifold", bettors=12)
        row.scalar_estimate = ScalarEstimate(value=42.5)

        assert "scale:" not in render_candidate_line(0, row)

    def test_a_non_scalar_row_gains_no_scale_segment(self) -> None:
        """The regression guard: the segment must be invisible on every row that is not scalar, or
        all four venues pay for a shape one of them has."""
        for platform in ("kalshi", "polymarket", "manifold", "predictit"):
            line = render_candidate_line(0, _row(platform, rules="r"))  # type: ignore[arg-type]

            assert "scale:" not in line


class TestRankerPrompt:
    def test_the_budget_is_substituted_everywhere(self) -> None:
        prompt = build_ranker_prompt(QUESTION, _pool(2))

        assert "{budget}" not in prompt

    def test_no_placeholder_survives_substitution(self) -> None:
        prompt = build_ranker_prompt(QUESTION, _pool(3))

        for placeholder in ("{title}", "{qtype}", "{unit}", "{rc}", "{fp}", "{candidates}", "{venue_summary}"):
            assert placeholder not in prompt

    def test_the_question_header_is_capped(self) -> None:
        question = RankerQuestion(
            title="T",
            resolution_criteria="c" * (RC_CHARS + 1),
            fine_print="f" * (FP_CHARS + 1),
            qtype="binary",
            unit="percent",
        )

        prompt = build_ranker_prompt(question, _pool(1))

        assert "c" * RC_CHARS in prompt
        assert "c" * (RC_CHARS + 1) not in prompt
        assert "f" * FP_CHARS in prompt
        assert "f" * (FP_CHARS + 1) not in prompt

    def test_candidates_are_grouped_by_venue_in_pool_order(self) -> None:
        """No interleaving. The grouping is derived from the pool's own order so the prompt and
        the fail-open slate can never disagree."""
        pool = [*_pool(2, "kalshi"), *_pool(2, "polymarket"), *_pool(1, "manifold")]

        prompt = build_ranker_prompt(QUESTION, pool)

        assert prompt.index("-- kalshi (2 candidates) --") < prompt.index("-- polymarket (2 candidates) --")
        assert prompt.index("-- polymarket (2 candidates) --") < prompt.index("-- manifold (1 candidates) --")
        assert "5 candidates from 3 venue(s)" in prompt
        assert "grouped by venue: kalshi 2, polymarket 2, manifold 1" in prompt

    def test_candidate_indices_are_pool_positions(self) -> None:
        """The parser's indices address this list, so a renumbering per venue block would make
        every pick name the wrong market."""
        pool = [*_pool(2, "kalshi"), *_pool(2, "polymarket")]

        prompt = build_ranker_prompt(QUESTION, pool)

        assert "[0] (kalshi)" in prompt
        assert "[2] (polymarket)" in prompt
        assert "[0] (polymarket)" not in prompt

    def test_the_predictit_block_header_states_the_liquidity_fact_once(self) -> None:
        pool = [*_pool(2, "kalshi"), *_pool(3, "predictit")]

        prompt = build_ranker_prompt(QUESTION, pool)

        assert "-- predictit (3 candidates; this venue publishes no liquidity data) --" in prompt
        assert prompt.count("no liquidity data") == 1

    def test_a_venue_with_no_candidates_gets_no_block(self) -> None:
        prompt = build_ranker_prompt(QUESTION, _pool(2, "kalshi"))

        assert "-- polymarket" not in prompt
        assert "2 candidates from 1 venue(s)" in prompt

    def test_a_brace_in_a_question_title_does_not_break_substitution(self) -> None:
        """An explicit slot list rather than `.format`, because the emitted-object example is
        literal JSON braces and a question title is arbitrary text. `{x}` is not one of the
        template's slots, so this covers only the unknown-brace case — a title naming a REAL slot
        is ``TestRankerPromptPlaceholderInjection``."""
        prompt = build_ranker_prompt(RankerQuestion(title="Will {x} happen?"), _pool(1))

        assert "Will {x} happen?" in prompt
        assert '{"i": <index>, "tier":' in prompt

    def test_an_empty_pool_still_produces_a_well_formed_prompt(self) -> None:
        prompt = build_ranker_prompt(QUESTION, [])

        assert "0 candidates from 0 venue(s)" in prompt


class TestRankerPromptPlaceholderInjection:
    """A placeholder token appearing in QUESTION TEXT must reach the model as literal characters.

    Metaculus titles and resolution criteria quote JSON, API payloads and template syntax, so this
    is ordinary input rather than an exotic one. Under the sequential `.replace` chain this module
    used to fill the template with, a title containing `{candidates}` was rewritten by the LATER
    candidates call: the whole pool was spliced into the question header, every market was listed
    twice, and the ranker graded relevance against a question nobody asked. Nothing downstream
    could notice, because indices were still in range — the corrupted picks parsed as valid and
    published as a confident ranked snapshot with no `failopen` and no WARN.

    The two guards in ``TestRankerPrompt`` cannot see that, which is why these exist rather than
    replace them. ``test_no_placeholder_survives_substitution`` asserts no `{...}` token REMAINS,
    and a corrupting substitution leaves none either, so it passed vacuously on the broken output.
    ``test_a_brace_in_a_question_title_does_not_break_substitution`` uses `{x}`, which is not one
    of the template's slot names and so never reaches the substitution at all.
    """

    def test_a_title_naming_the_candidates_slot_stays_verbatim_and_the_pool_is_listed_once(self) -> None:
        question = RankerQuestion(
            title="Will {candidates} exceed 5?",
            qtype="binary",
            resolution_criteria="SECRET_RC_CLAUSE",
        )

        prompt = build_ranker_prompt(question, _pool(3))

        assert "title: Will {candidates} exceed 5?" in prompt
        assert prompt.count("Market 0") == 1
        assert prompt.count("SECRET_RC_CLAUSE") == 1

    def test_a_title_naming_the_rc_slot_does_not_absorb_the_resolution_criteria(self) -> None:
        """The cross-field leak: the title read `Will the SECRET_RC_CLAUSE field change?`, so the
        model was asked a question whose subject came out of a different field."""
        question = RankerQuestion(title="Will the {rc} field change?", resolution_criteria="SECRET_RC_CLAUSE")

        prompt = build_ranker_prompt(question, _pool(1))

        assert "title: Will the {rc} field change?" in prompt
        assert prompt.count("SECRET_RC_CLAUSE") == 1

    def test_resolution_criteria_and_fine_print_naming_slots_stay_verbatim(self) -> None:
        """Every question field is arbitrary text, not just the title."""
        question = RankerQuestion(
            title="A question",
            resolution_criteria="Resolves when {candidates} settles.",
            fine_print="See {venue_summary} for the list.",
        )

        prompt = build_ranker_prompt(question, _pool(2))

        assert "resolution criteria: Resolves when {candidates} settles." in prompt
        assert "fine print: See {venue_summary} for the list." in prompt
        assert prompt.count("Market 0") == 1
        assert prompt.count("kalshi 2") == 1

    @pytest.mark.parametrize("placeholder", RANKER_PLACEHOLDERS)
    def test_every_template_slot_is_inert_as_question_text(self, placeholder: str) -> None:
        """Parametrized over the module's OWN slot list, so an eleventh slot is covered the day it
        is added. This is the test that forecloses the class of defect; the cases above only pin
        the two instances that were measured.
        """
        question = RankerQuestion(
            title=f"Will {placeholder} happen?",
            qtype="binary",
            unit="percent",
            resolution_criteria="SECRET_RC_CLAUSE",
            fine_print="SECRET_FP_CLAUSE",
        )

        prompt = build_ranker_prompt(question, _pool(3))

        assert f"title: Will {placeholder} happen?" in prompt
        # The template's own slots are all filled, so the title's copy is the only one left.
        assert prompt.count(placeholder) == 1
        assert prompt.count("Market 0") == 1
        assert prompt.count("SECRET_RC_CLAUSE") == 1
        assert prompt.count("SECRET_FP_CLAUSE") == 1

    def test_the_literal_json_example_survives_substitution(self) -> None:
        """Why the alternation names the ten slots explicitly instead of matching `{...}`
        generically: the emitted-object example is literal JSON braces the model must read as JSON.
        """
        prompt = build_ranker_prompt(RankerQuestion(title="Will {candidates} happen?"), _pool(2))

        assert '{"i": <index>, "tier": "<one of the four tier names above>"' in prompt

    def test_the_template_names_no_slot_the_substitution_does_not_fill(self) -> None:
        """Drift guard from the TEMPLATE side. A new slot added to the prompt but not to
        ``RANKER_PLACEHOLDERS`` would survive into the model's input as literal template syntax,
        which is the one failure the substitution itself cannot detect. Scoped to
        lowercase-and-underscore tokens so the JSON example does not match.
        """
        assert set(re.findall(r"\{[a-z_]+\}", RANKER_PROMPT)) == set(RANKER_PLACEHOLDERS)

    def test_a_replacement_escape_in_the_question_reaches_the_model_verbatim(self) -> None:
        """The substitution is given a FUNCTION, not a replacement string, so `\\g<0>` and `\\1` in
        question text are ordinary characters. A string replacement would expand them — `\\g<0>`
        into the slot name itself — or raise `error: invalid group reference` on a group that the
        pattern does not have.
        """
        question = RankerQuestion(title=r"Will \g<0> and \1 resolve?", resolution_criteria=r"Per \2 of the rule.")

        prompt = build_ranker_prompt(question, _pool(1))

        assert r"title: Will \g<0> and \1 resolve?" in prompt
        assert r"resolution criteria: Per \2 of the rule." in prompt

    def test_a_replacement_escape_in_market_rules_reaches_the_model_verbatim(self) -> None:
        """Venue rules text is the other arbitrary-text input, and it arrives inside the
        `{candidates}` value rather than from the question."""
        pool = [_row(title="Market 0", rules=r"settles per \g<0> of the filing, see \1")]

        prompt = build_ranker_prompt(RankerQuestion(title="A question"), pool)

        assert r"rules: settles per \g<0> of the filing, see \1" in prompt


class TestRankerPromptTokenBudget:
    """Validate the counts; don't trust the estimates.

    The ranker prompt is the one place in this port where input size grows with the pool, and it
    grows in two independent ways: the per-candidate LINE FORMAT (a new segment costs ~400 rows
    worth of chars) and the per-venue CAPS AND WIDTHS. Two pools are asserted because a single
    one cannot see both — a measured-scale pool would miss a raised rules cap, and a saturated
    one has so much slack it would miss a new segment.

    The other direction is the RENDERED snapshot, which is budgeted far more tightly
    (~6,000 chars) in tests/test_market_retrieval_rendering.py: it goes to the expensive
    forecaster models, while this prompt goes to a cheap one and is where recall lives.
    """

    def _row_at(
        self,
        platform: Platform,
        *,
        title: str,
        rules: str,
        sub_title: str = "",
        sources: tuple[SettlementSource, ...] = (),
        answers: tuple[tuple[str, float], ...] = (),
    ) -> MarketMatch:
        return _row(
            platform,
            title=title,
            rules=rules,
            sub_title=sub_title,
            sources=sources,
            answers=answers,
            volume=123456.0,
            bettors=250 if platform == "manifold" else None,
        )

    def _maxed_question(self) -> RankerQuestion:
        return RankerQuestion(
            title="T" * 200,
            qtype="numeric",
            unit="percent",
            resolution_criteria="C" * (RC_CHARS * 2),
            fine_print="F" * (FP_CHARS * 2),
        )

    def _measured_scale_pool(self) -> list[MarketMatch]:
        """The pool scale the design was measured at, with realistic per-field content."""
        real_sources = (
            SettlementSource(name="Bureau of Labor Statistics", url="https://bls.gov"),
            SettlementSource(name="The Washington Post", url="https://washingtonpost.com"),
            SettlementSource(name="Reuters", url="https://reuters.com"),
        )
        pool = [
            self._row_at(
                "kalshi",
                title="Will the US unemployment rate be above 4.5% in June 2026?",
                rules="R" * 174,  # measured p90; p50 is 134 and the cap is 700
                sub_title="Above 4.5%",
                sources=real_sources,
            )
            for _ in range(100)
        ]
        pool += [
            self._row_at(
                "polymarket", title="US unemployment above 4.5% in June?", rules="R" * RULES_CHARS["polymarket"]
            )
            for _ in range(30)
        ]
        # 30% of Manifold's labeled-wanted universe is multi-outcome (the share the contractType
        # flip admits), so ~5 of 15 carry an answers segment, at MEASURED answer texts: 10-13 chars
        # each on the committed live fixture, not the 60-char cap.
        pool += [
            self._row_at("manifold", title="Will unemployment top 4.5%?", rules="R" * RULES_CHARS["manifold"])
            for _ in range(10)
        ]
        pool += [
            self._row_at(
                "manifold",
                title="How high will the US unemployment rate get in 2026?",
                rules="R" * RULES_CHARS["manifold"],
                answers=(("Over $4.60", 0.4992), ("$3.80 - $4.19", 0.5083), ("Nov-Dec 2026", 0.445)),
            )
            for _ in range(5)
        ]
        pool += [
            self._row_at(
                "predictit",
                title="Which party will win the 2026 Senate race in Ohio?",
                rules="contracts: " + ", ".join(["Republican Candidate Name"] * 8),
            )
            for _ in range(197)
        ]
        return pool

    def _saturated_pool_at_caps(self) -> list[MarketMatch]:
        """Every width saturated and every field at its cap at once. A bound, not a forecast."""
        maxed_sources = tuple(
            SettlementSource(name="N" * SETTLEMENT_SOURCE_CHARS, url="https://s.test")
            for _ in range(SETTLEMENT_SOURCES_RENDERED)
        )
        pool = [
            self._row_at(
                "kalshi", title="M" * 80, rules="R" * RULES_CHARS["kalshi"], sub_title="S" * 60, sources=maxed_sources
            )
            for _ in range(RETRIEVAL_WIDTH["kalshi"])
        ]
        pool += [
            self._row_at("polymarket", title="M" * 80, rules="R" * RULES_CHARS["polymarket"], sub_title="S" * 60)
            for _ in range(RETRIEVAL_WIDTH["polymarket"])
        ]
        # Every Manifold row multi-outcome with its answers at the cap too — the flip's worst case,
        # since a real pool is ~30% multi-outcome and real answer texts are 10-13 chars.
        maxed_answers = tuple(("A" * MANIFOLD_ANSWER_TEXT_MAX_CHARS, 1.0) for _ in range(MANIFOLD_TOP_ANSWERS_RENDERED))
        pool += [
            self._row_at(
                "manifold",
                title="M" * 80,
                rules="R" * RULES_CHARS["manifold"],
                sub_title="S" * 60,
                answers=maxed_answers,
            )
            for _ in range(RETRIEVAL_WIDTH["manifold"])
        ]
        pool += [
            self._row_at(
                "predictit",
                title="M" * 80,
                rules="contracts: " + ", ".join(["C" * 40] * 8),
                sub_title="S" * 60,
            )
            for _ in range(197)
        ]
        return pool

    def test_the_measured_scale_pool_fits_the_token_ceiling(self) -> None:
        prompt = build_ranker_prompt(self._maxed_question(), self._measured_scale_pool())
        estimated = len(prompt) / CHARS_PER_TOKEN

        assert estimated < MARKET_RANKER_PROMPT_TOKEN_CEILING, (
            f"ranker prompt grew to ~{estimated:,.0f} estimated tokens at measured pool scale, over the "
            f"{MARKET_RANKER_PROMPT_TOKEN_CEILING:,} ceiling. Most likely a new candidate-line segment."
        )

    def test_the_width_saturated_pool_at_every_cap_stays_bounded(self) -> None:
        """The bound that pins the caps and the widths, which the measured-scale pool cannot see."""
        prompt = build_ranker_prompt(self._maxed_question(), self._saturated_pool_at_caps())
        estimated = len(prompt) / CHARS_PER_TOKEN

        assert estimated < MARKET_RANKER_PROMPT_SATURATED_TOKEN_CEILING, (
            f"ranker prompt grew to ~{estimated:,.0f} estimated tokens with every width and cap maxed, over the "
            f"{MARKET_RANKER_PROMPT_SATURATED_TOKEN_CEILING:,} bound. Most likely a raised rules cap or "
            f"retrieval width."
        )

    def test_the_question_header_is_a_negligible_share_of_the_prompt(self) -> None:
        """RC_CHARS + FP_CHARS is fixed overhead, so it must not be where the budget goes: the
        candidate block is ~99% of the prompt and is the only part worth policing."""
        pool = self._measured_scale_pool()
        prompt = build_ranker_prompt(self._maxed_question(), pool)
        candidate_lines = [line for line in prompt.split("\n") if line.startswith("[")]

        assert len(candidate_lines) == len(pool)
        assert sum(len(line) for line in candidate_lines) > 0.9 * len(prompt)
