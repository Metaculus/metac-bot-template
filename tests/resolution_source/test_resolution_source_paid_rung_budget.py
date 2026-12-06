"""The paid rung's timeout and attempt arithmetic, which nothing else in this package pins.

``_url_context_rung`` runs the Gemini reader in an ``asyncio.to_thread`` worker under an
``asyncio.wait_for``, and ``wait_for`` CANNOT CANCEL A THREAD: it cancels the coroutine waiting on
the worker and leaves the worker running. So two numbers, not one, decide what a stalled read
costs. The outer ``timeout`` decides how long the ladder waits. The client-side ``timeout_ms``
handed to the SDK is the only thing that ever returns the worker, and ``attempts`` decides how
many billed requests the SDK may dispatch inside it. A wrong pair strands a pooled worker past the
45 s provider wall and bills a call nobody reads.

The sibling gap-fill v2 reader has three dedicated pins on exactly this arithmetic
(``tests/test_agentic_tools.py``); this rung had none — ``timeout_ms`` and ``attempts`` appeared
nowhere in this package and the ``except TimeoutError`` branch was untested.

Pinned against the CONTRACT rather than the rung's line order: every test fixes
``LadderContext.rung_budget_s`` to a constant, so where in the rung the budget is read (before or
after the robots pre-check) does not change what these assert.
"""

from __future__ import annotations

import asyncio

from metaculus_bot.constants import (
    RESOLUTION_SOURCE_RUNG_WALL_MARGIN_S,
    RESOLUTION_SOURCE_URL_CONTEXT_ATTEMPTS,
    RESOLUTION_SOURCE_URL_CONTEXT_MIN_BUDGET_S,
)
from metaculus_bot.research.fetch_ladder import rungs
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.fetch_ladder.ladder import _fetch_one
from metaculus_bot.research.gemini_client_config import gemini_retry_sleep_allowance_s
from metaculus_bot.research.resolution_source import _rung_counts
from tests.resolution_source_fakes import _URL, arm_paid_rung, paid_reader, refused_page_with_robots

# Comfortably above the rung's floor, so the read runs and the kwargs are observable. Chosen
# distinct from every constant involved, so an assertion cannot pass by coincidence.
_ROOMY_BUDGET_S = 20.0


class TestThePaidReadIsBoundedByTheRemainingWall:
    """What the rung tells the SDK, and whether the worst case it permits fits the wait."""

    async def test_the_client_ceiling_and_the_attempt_count_come_off_the_budget(self, monkeypatch):
        """The ceiling is the remaining budget less the margin the rung owes the outer wait, so
        the read returns its worker before the provider's own ``wait_for`` fires rather than
        after it — the margin is what makes "the rung returns first" true."""
        reader, calls = paid_reader()
        arm_paid_rung(monkeypatch, reader, budget_s=_ROOMY_BUDGET_S)

        result = await _fetch_one(refused_page_with_robots(), _URL, {}, LadderContext(query="How many stoppages?"))

        assert result.status == "success"
        assert calls[0]["attempts"] == RESOLUTION_SOURCE_URL_CONTEXT_ATTEMPTS
        assert calls[0]["timeout_ms"] == int((_ROOMY_BUDGET_S - RESOLUTION_SOURCE_RUNG_WALL_MARGIN_S) * 1000)

    async def test_the_read_is_waited_on_for_no_longer_than_the_rung_budget(self, monkeypatch):
        """Without this the arithmetic pin below would go inert: it measures the worst case
        against the budget, which is only the right denominator while the budget is what the
        rung actually waits. Recorded by wrapping ``wait_for`` rather than by reading the source,
        so a change to which value is passed shows up here."""
        waits: list[float | None] = []
        real_wait_for = asyncio.wait_for

        # A faithful drop-in, so anything else in this test's extent that reaches for `wait_for`
        # keeps working: the stdlib takes `timeout` positionally OR by keyword, and narrowing it to
        # keyword-only here would turn an unrelated positional call into a TypeError. ASYNC109
        # wants a `timeout` parameter to be an `asyncio.timeout` block, which a stand-in for
        # `asyncio.wait_for` cannot be.
        async def _recording_wait_for(awaitable, timeout=None):  # noqa: ASYNC109
            waits.append(timeout)
            return await real_wait_for(awaitable, timeout=timeout)

        reader, _calls = paid_reader()
        arm_paid_rung(monkeypatch, reader, budget_s=_ROOMY_BUDGET_S)
        monkeypatch.setattr(rungs.asyncio, "wait_for", _recording_wait_for)

        result = await _fetch_one(refused_page_with_robots(), _URL, {}, LadderContext(query="ask"))

        assert result.status == "success"
        assert _ROOMY_BUDGET_S in waits

    async def test_the_worst_case_read_fits_the_wait_at_the_budget_floor(self, monkeypatch):
        """The invariant that costs money, on the worst budget the rung will still accept.

        ``wait_for`` stops waiting but does not stop the worker, so one billed call can outlive
        the wait — that is the accepted cost. What must never happen is the SDK DISPATCHING a
        further billed request after we stopped waiting, invisible to the ``GEMINI_USAGE`` line
        the read logs on return. So every permitted attempt plus every backoff sleep between them
        has to fit inside the wait.

        At the floor today: one attempt of 13 s inside a 15 s wait. Raising
        ``RESOLUTION_SOURCE_URL_CONTEXT_ATTEMPTS`` to 2 makes it 13 + 2 + 13 s against the same
        15 s (``gemini_retry_sleep_allowance_s(2)`` is 2.0 s, the one retry's worst-case backoff
        including jitter), which is what this fails on rather than silently dispatching the second
        request.

        The per-attempt ceiling is read back off the call rather than recomputed here, so the
        formula stays in one place and this test asserts the invariant instead of the spelling.
        """
        reader, calls = paid_reader()
        arm_paid_rung(monkeypatch, reader, budget_s=RESOLUTION_SOURCE_URL_CONTEXT_MIN_BUDGET_S)

        await _fetch_one(refused_page_with_robots(), _URL, {}, LadderContext(query="ask"))

        attempts = calls[0]["attempts"]
        per_attempt_timeout_ms = calls[0]["timeout_ms"]
        # Both are integers in their own right: the SDK takes whole milliseconds and a whole
        # attempt count, and a float sneaking into either would be a defect of its own.
        assert isinstance(attempts, int)
        assert isinstance(per_attempt_timeout_ms, int)
        worst_case_ms = attempts * per_attempt_timeout_ms + 1000 * gemini_retry_sleep_allowance_s(attempts)
        assert worst_case_ms <= RESOLUTION_SOURCE_URL_CONTEXT_MIN_BUDGET_S * 1000


class TestATimedOutReadPublishesNothing:
    """The ``except TimeoutError`` branch: the one outcome where we paid and have no answer."""

    async def test_the_direct_result_stands_and_no_model_text_is_published(self, monkeypatch):
        """A timed-out read must leave the ladder exactly where the direct fetch left it. The
        alternative failure is the dangerous one: half an answer, or an empty ``success``, carrying
        the url_context disclosure under a section captioned primary grading evidence.

        The reader raises rather than the wait genuinely firing, because the floor is 15 s of real
        time and the branch cannot tell the two apart — ``wait_for`` re-raises an inner
        ``TimeoutError`` unchanged.
        """
        reader, calls = paid_reader(raises=TimeoutError)
        arm_paid_rung(monkeypatch, reader, budget_s=_ROOMY_BUDGET_S)

        result = await _fetch_one(refused_page_with_robots(), _URL, {}, LadderContext(query="ask"))

        assert len(calls) == 1
        assert result.status == "blocked"
        # Empty rather than merely lacking the "[Read via Gemini url_context ...]" disclosure:
        # the direct 403 published nothing and the timed-out read must not change that.
        assert result.text == ""
        # The attempt is still recorded and still counted: the rung fired and Google may well
        # have billed it, so this is spend the telemetry has to carry.
        assert result.route == "url_context"
        assert _rung_counts([result])["url_context_reads"] == 1
