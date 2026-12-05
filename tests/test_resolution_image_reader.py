from __future__ import annotations

import base64
import io
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from metaculus_bot.research import page_digest
from metaculus_bot.research.fetch_ladder import guard, run_cache, rungs
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.fetch_ladder.ladder import fetch_url
from metaculus_bot.research.fetch_ladder.policy import GAP_FILL_FETCH_POLICY, RESOLUTION_SOURCE_POLICY
from metaculus_bot.research.resolution_presentation import format_resolution_sections
from tests.resolution_source_fakes import FakeResponse, FakeSession


def image_bytes() -> bytes:
    with io.BytesIO() as output:
        Image.new("RGB", (2400, 800), "red").save(output, format="PNG")
        return output.getvalue()


class TestResolutionImageReader:
    @pytest.mark.asyncio
    async def test_fetch_and_cached_read_use_question_and_produce_snapshot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        llm = AsyncMock()
        llm.invoke.return_value = "The chart shows 42."
        monkeypatch.setattr(page_digest, "_build_image_extractor", lambda: llm)
        url = "https://example.com/chart.png"
        session = FakeSession({url: FakeResponse(200, body=image_bytes(), content_type="image/png")})
        policy = replace(RESOLUTION_SOURCE_POLICY, rungs_enabled=frozenset())
        first = await fetch_url(url, policy=policy, ctx=LadderContext(session=session, host_sems={}, query="first"))
        second = await fetch_url(url, policy=policy, ctx=LadderContext(session=session, host_sems={}, query="second"))
        assert first.status == second.status == "success"
        assert second.cache_hit
        assert llm.invoke.await_count == 2
        assert "second" in llm.invoke.await_args.args[0].prompt
        assert first.text in format_resolution_sections([first], datetime.now(UTC))

    @pytest.mark.asyncio
    async def test_reads_pixels_and_preserves_loop_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        llm = AsyncMock()
        llm.invoke.return_value = "The chart reports 42."
        monkeypatch.setattr(page_digest, "_build_image_extractor", lambda: llm)
        artifact = run_cache.ImageRead(
            run_cache.ImageSource("https://example.com/chart.png", image_bytes(), "image/png"), 200
        )
        result = await artifact.present_image(
            RESOLUTION_SOURCE_POLICY,
            query="What is the value?",
            route="direct",
            now=datetime.now(UTC),
            budget_seconds=30,
        )
        assert result.status == "success"
        assert result.text == llm.invoke.return_value
        prompt = llm.invoke.await_args.args[0]
        with Image.open(io.BytesIO(base64.b64decode(prompt.b64_image))) as image:
            assert max(image.size) <= 2048
            assert image.getpixel((0, 0)) == (255, 0, 0)
        assert (
            artifact.present(GAP_FILL_FETCH_POLICY, query="", route="direct", now=datetime.now(UTC)).status == "success"
        )

    @pytest.mark.asyncio
    async def test_unreadable_image_is_a_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        llm = AsyncMock()
        monkeypatch.setattr(page_digest, "_build_image_extractor", lambda: llm)
        artifact = run_cache.ImageRead(run_cache.ImageSource("https://example.com/chart.png", b"bad", "image/png"), 200)
        result = await artifact.present_image(
            RESOLUTION_SOURCE_POLICY, query="value", route="direct", now=datetime.now(UTC), budget_seconds=30
        )
        assert result.status != "success"
        assert result.status_reason is not None
        llm.invoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_empty_reader_response_is_a_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        llm = AsyncMock()
        llm.invoke.return_value = ""
        monkeypatch.setattr(page_digest, "_build_image_extractor", lambda: llm)
        artifact = run_cache.ImageRead(
            run_cache.ImageSource("https://example.com/a.png", image_bytes(), "image/png"), 200
        )
        result = await artifact.present_image(
            RESOLUTION_SOURCE_POLICY, query="value", route="direct", now=datetime.now(UTC), budget_seconds=30
        )
        assert result.status == "error"
        assert result.status_reason == "image_reader_failed"
        assert not rungs._wayback_rung_applies(result, RESOLUTION_SOURCE_POLICY)
        assert not rungs._url_context_rung_applies(result)

    def test_reader_uses_page_digest_credit_role(self, monkeypatch: pytest.MonkeyPatch) -> None:
        builder = MagicMock()
        monkeypatch.setattr(page_digest, "build_llm_with_openrouter_fallback", builder)
        page_digest._build_image_extractor()
        assert builder.call_args.kwargs["role"] == page_digest.PAGE_DIGEST_ROLE
