from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import MetaculusQuestion

from main import TemplateForecaster
from metaculus_bot.research.section_format import detect_providers


@pytest.mark.asyncio
async def test_run_research_prefers_custom_provider(mock_os_getenv):
    custom_provider = AsyncMock(return_value="custom-provider-payload:4f9c")

    bot = TemplateForecaster(
        llms={
            "default": "mock",
            "parser": "mock",
            "researcher": "mock",
            "summarizer": "mock",
        },
        research_provider=custom_provider,
    )
    q = MetaculusQuestion(question_text="Test", page_url="http://example.com")

    # Ensure environment would otherwise enable other providers
    mock_os_getenv.side_effect = lambda x, default=None: {
        "ASKNEWS_CLIENT_ID": "x",
        "ASKNEWS_SECRET": "y",
        "EXA_API_KEY": "z",
        "PERPLEXITY_API_KEY": "p",
        "OPENROUTER_API_KEY": "o",
    }.get(x, default)

    # Patch underlying providers to ensure they would be called if not overridden
    with patch("forecasting_tools.AskNewsSearcher.get_formatted_news_async") as asknews_mock:
        result = await bot.run_research(q)

    custom_provider.assert_awaited_once_with(q)
    asknews_mock.assert_not_awaited()
    assert detect_providers(result) == ["custom"]
