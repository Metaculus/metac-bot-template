"""
Test research caching functionality for TemplateForecaster.

This test verifies that:
1. Research cache is used when enabled in benchmarking mode
2. Research cache is ignored when not in benchmarking mode
3. Cache sharing works between multiple bot instances
4. Double-check pattern prevents race conditions
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from main import TemplateForecaster
from metaculus_bot.research.section_format import detect_providers, provider_header


def _provider_section_payloads(research: str) -> dict[str, list[str]]:
    sections = {}
    for section in research.split("\n\n---\n\n"):
        header, _, body = section.partition("\n")
        sections[header] = body.splitlines()
    return sections


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Prevent tests from activating paid providers (financial data, native search)."""
    monkeypatch.delenv("FINANCIAL_DATA_ENABLED", raising=False)
    monkeypatch.delenv("NATIVE_SEARCH_ENABLED", raising=False)


@pytest.fixture
def mock_question(make_mock_question):
    """Create a mock MetaculusQuestion for testing."""
    return make_mock_question(question_id=12345, question_text="Will it rain tomorrow?")


@pytest.mark.asyncio
async def test_research_cache_enabled_in_benchmarking_mode(mock_question, test_llms):
    """Test that research caching works when enabled in benchmarking mode."""
    shared_cache = {}

    # Create bot with caching enabled
    bot = TemplateForecaster(
        is_benchmarking=True,
        research_cache=shared_cache,
        llms=test_llms,
    )

    # Mock the research provider
    payload = "research-payload:benchmark-cache:12345"
    mock_provider = AsyncMock(return_value=payload)
    bot._research._custom_provider = mock_provider

    # First call should hit provider and cache result
    result1 = await bot.run_research(mock_question)
    assert detect_providers(result1) == ["custom"]
    custom_header = provider_header("custom")
    assert _provider_section_payloads(result1)[custom_header] == [payload]
    assert _provider_section_payloads(shared_cache[12345])[custom_header] == [payload]
    assert mock_provider.call_count == 1

    # Second call should use cache, not hit provider
    result2 = await bot.run_research(mock_question)
    assert detect_providers(result2) == ["custom"]
    assert _provider_section_payloads(result2)[custom_header] == [payload]
    assert mock_provider.call_count == 1  # Should not increase


@pytest.mark.asyncio
async def test_research_cache_shared_between_bots(mock_question, test_llms):
    """Test that cache is shared between multiple bot instances."""
    shared_cache = {}

    # Create first bot
    bot1 = TemplateForecaster(
        is_benchmarking=True,
        research_cache=shared_cache,
        llms=test_llms,
    )
    bot1_payload = "research-payload:bot-one"
    bot1._research._custom_provider = AsyncMock(return_value=bot1_payload)

    # Create second bot with same cache
    bot2 = TemplateForecaster(
        is_benchmarking=True,
        research_cache=shared_cache,
        llms=test_llms,
    )
    bot2_payload = "research-payload:bot-two"
    bot2._research._custom_provider = AsyncMock(return_value=bot2_payload)

    # First bot caches result
    result1 = await bot1.run_research(mock_question)
    assert detect_providers(result1) == ["custom"]
    custom_header = provider_header("custom")
    assert _provider_section_payloads(result1)[custom_header] == [bot1_payload]
    assert bot1._research._custom_provider.call_count == 1

    # Second bot should use cached result, not call its provider
    result2 = await bot2.run_research(mock_question)
    assert detect_providers(result2) == ["custom"]
    assert _provider_section_payloads(result2)[custom_header] == [bot1_payload]
    assert _provider_section_payloads(result2)[custom_header] != [bot2_payload]
    assert bot2._research._custom_provider.call_count == 0  # Should not be called


@pytest.mark.asyncio
async def test_research_cache_disabled_in_non_benchmarking_mode(mock_question, test_llms):
    """Test that cache is ignored when not in benchmarking mode."""
    shared_cache = {}

    # Create bot NOT in benchmarking mode
    bot = TemplateForecaster(
        is_benchmarking=False,  # Not benchmarking
        research_cache=shared_cache,
        llms=test_llms,
    )
    first_payload = "research-payload:uncached-first"
    second_payload = "research-payload:uncached-second"
    bot._research._custom_provider = AsyncMock(side_effect=[first_payload, second_payload])

    # First call
    result1 = await bot.run_research(mock_question)
    assert bot._research._custom_provider.call_count == 1
    custom_header = provider_header("custom")
    assert _provider_section_payloads(result1)[custom_header] == [first_payload]

    # Second call should hit provider again, not use cache
    result2 = await bot.run_research(mock_question)
    assert bot._research._custom_provider.call_count == 2  # Should increase
    assert _provider_section_payloads(result2)[custom_header] == [second_payload]


@pytest.mark.asyncio
async def test_research_cache_disabled_when_cache_is_none(mock_question, test_llms):
    """Test that research proceeds normally when cache is None."""
    # Create bot with no cache
    bot = TemplateForecaster(
        is_benchmarking=True,
        research_cache=None,  # No cache provided
        llms=test_llms,
    )
    payload = "research-payload:no-cache-object"
    bot._research._custom_provider = AsyncMock(return_value=payload)

    # Should work normally without caching
    result = await bot.run_research(mock_question)
    assert bot._research._custom_provider.call_count == 1
    assert _provider_section_payloads(result)[provider_header("custom")] == [payload]


@pytest.mark.asyncio
async def test_research_cache_different_questions_separate_cache_entries(test_llms):
    """Test that different questions get separate cache entries."""
    shared_cache = {}

    # Create two different questions
    question1 = MagicMock()
    question1.id_of_question = 11111
    question1.question_text = "Question 1"
    question1.page_url = "https://example.com/q/11111"

    question2 = MagicMock()
    question2.id_of_question = 22222
    question2.question_text = "Question 2"
    question2.page_url = "https://example.com/q/22222"

    bot = TemplateForecaster(
        is_benchmarking=True,
        research_cache=shared_cache,
        llms=test_llms,
    )

    # Mock provider to return different results based on question
    payloads_by_qid = {
        question1.id_of_question: "research-payload:question-one",
        question2.id_of_question: "research-payload:question-two",
    }

    async def mock_provider(question):
        return payloads_by_qid[question.id_of_question]

    bot._research._custom_provider = mock_provider

    # Research both questions
    result1 = await bot.run_research(question1)
    result2 = await bot.run_research(question2)

    custom_header = provider_header("custom")
    assert _provider_section_payloads(result1)[custom_header] == [payloads_by_qid[question1.id_of_question]]
    assert _provider_section_payloads(result2)[custom_header] == [payloads_by_qid[question2.id_of_question]]
    assert set(shared_cache) == {11111, 22222}
    assert _provider_section_payloads(shared_cache[11111])[custom_header] == [payloads_by_qid[question1.id_of_question]]
    assert _provider_section_payloads(shared_cache[22222])[custom_header] == [payloads_by_qid[question2.id_of_question]]
