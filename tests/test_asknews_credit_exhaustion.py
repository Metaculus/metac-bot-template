import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from asknews_sdk.errors import APIError

from metaculus_bot.constants import ASKNEWS_OUT_OF_CREDITS_CODE
from metaculus_bot.research import providers
from metaculus_bot.research.agentic import tools
from metaculus_bot.research.provider_diagnostics import pop_provider_detail


@pytest.mark.asyncio
async def test_wallet_exhaustion_disables_provider_and_loop(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(providers, "_ASKNEWS_OUT_OF_CREDITS", False)
    monkeypatch.setenv("ASKNEWS_CLIENT_ID", "id")
    monkeypatch.setenv("ASKNEWS_SECRET", "secret")
    error = APIError(MagicMock(), code=ASKNEWS_OUT_OF_CREDITS_CODE)
    question = MagicMock(question_text="question", id_of_question=123)
    with patch("asknews_sdk.AsyncAskNewsSDK") as sdk_class, patch.object(providers.asyncio, "sleep", new=AsyncMock()):
        sdk = AsyncMock()
        sdk.news.search_news = AsyncMock(side_effect=error)
        sdk_class.return_value.__aenter__.return_value = sdk
        provider = providers._asknews_provider()
        assert await provider(question) == ""
        assert await provider(question) == ""
        assert sdk.news.search_news.await_count == 1
        assert pop_provider_detail(123, "asknews")["sources"]["asknews"] == "out_of_credits"
    assert providers.asknews_out_of_credits()
    assert sum("ASKNEWS_OUT_OF_CREDITS" in rec.message for rec in caplog.records) == 1
    assert "search_news" not in {tool.name for tool in tools.build_gap_fill_tools("question")}
    outcome = await tools.search_news("query")
    assert outcome.status == "ok"


@pytest.mark.asyncio
async def test_loop_marks_wallet_error_but_other_api_errors_remain_errors(monkeypatch):
    monkeypatch.setattr(providers, "_ASKNEWS_OUT_OF_CREDITS", False)
    monkeypatch.setenv("ASKNEWS_CLIENT_ID", "id")
    monkeypatch.setenv("ASKNEWS_SECRET", "secret")
    with patch.object(tools, "_call_asknews_search", new=AsyncMock(side_effect=APIError(MagicMock(), code=500000))):
        result = await tools.search_news("query")
        assert result.status != "ok"
        assert not providers.asknews_out_of_credits()
    with patch.object(
        tools,
        "_call_asknews_search",
        new=AsyncMock(side_effect=APIError(MagicMock(), code=ASKNEWS_OUT_OF_CREDITS_CODE)),
    ):
        result = await tools.search_news("query")
        assert result.status == "ok"
        assert providers.asknews_out_of_credits()
