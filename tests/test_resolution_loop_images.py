from __future__ import annotations

import base64
import io
import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from forecasting_tools import GeneralLlm
from PIL import Image

from metaculus_bot.constants import GAP_FILL_IMAGE_MAX_PER_CALL, GAP_FILL_IMAGE_MAX_VIEWS
from metaculus_bot.research import page_digest, resolution_source
from metaculus_bot.research.agentic import llm
from metaculus_bot.research.agentic import tools as agentic_tools
from metaculus_bot.research.agentic.fetch_outcomes import PlainFetchResult
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.types import LoopConfig
from metaculus_bot.research.agentic_gap_fill import _resolution_image_views
from metaculus_bot.research.fetch_ladder import guard, run_cache
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.fetch_ladder.ladder import fetch_url
from metaculus_bot.research.fetch_ladder.policy import RESOLUTION_SOURCE_POLICY
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.research.resolution_fetch_result import FetchResult
from scripts.telemetry.markers import parse_log_text
from tests.agentic_fakes import FakeLlm, loop_config, plan_call, response, tool_call
from tests.pipeline_test_helpers import make_real_binary_question
from tests.resolution_source_fakes import FakeResponse, FakeSession


def _png(color: str) -> bytes:
    with io.BytesIO() as output:
        Image.new("RGB", (12, 8), color).save(output, format="PNG")
        return output.getvalue()


class TestResolutionLoopImages:
    @pytest.mark.asyncio
    async def test_initial_image_does_not_reduce_followup_budget_and_batch_reaches_driver(self, monkeypatch):
        initial_url = "https://example.com/initial.png"
        run_cache.put(
            initial_url,
            run_cache.ImageRead(run_cache.ImageSource(initial_url, _png("red"), "image/png"), 200),
            route="direct",
        )
        initial = await _resolution_image_views([initial_url])
        urls = [f"https://example.com/{index}.png" for index in range(GAP_FILL_IMAGE_MAX_VIEWS)]
        for index, url in enumerate(urls):
            body = _png(f"#{index + 1:02x}0000")
            run_cache.put(url, run_cache.ImageRead(run_cache.ImageSource(url, body, "image/png"), 200), route="direct")

        async def acquire(url, **_kwargs):
            return PlainFetchResult("ok", "plain", "retained", [], url, local_kind="image")

        monkeypatch.setattr(agentic_tools, "_fetch_via_ladder", acquire)
        view_tool = next(tool for tool in agentic_tools.build_gap_fill_tools("topic") if tool.name == "view_image")
        fake = FakeLlm(
            [
                response(tool_calls=[plan_call()]),
                *[
                    response(
                        tool_calls=[
                            tool_call(
                                str(start),
                                "view_image",
                                {"images": [{"url": url} for url in urls[start : start + GAP_FILL_IMAGE_MAX_PER_CALL]]},
                            )
                        ]
                    )
                    for start in range(0, len(urls), GAP_FILL_IMAGE_MAX_PER_CALL)
                ],
                response(tool_calls=[tool_call("done", "conclude")]),
            ]
        )
        result = await run_agentic_loop(
            "system",
            "brief",
            [view_tool],
            loop_config(max_conclude_gate_rejections=0),
            llm_call=fake,
            initial_images=initial,
        )
        assert len(result.image_views) == len(urls) + len(initial)
        blocks = [
            block
            for message in fake.calls[-1]["messages"]
            if isinstance(message["content"], list)
            for block in message["content"]
            if block.get("type") == "image_url"
        ]
        assert len(blocks) == len(urls) + len(initial)

    @pytest.mark.asyncio
    async def test_first_request_and_continuation_replay_pixels_without_transcript_bytes(self):
        url = "https://example.com/chart"
        final_url = "https://cdn.example.com/chart.png"
        run_cache.put(
            url, run_cache.ImageRead(run_cache.ImageSource(final_url, _png("red"), "image/png"), 200), route="direct"
        )
        views = await _resolution_image_views([url, url])
        fake = FakeLlm(
            [response(tool_calls=[plan_call()]), response(tool_calls=[tool_call("done", "conclude")]), response()]
        )
        result = await run_agentic_loop(
            "system", "brief", [], loop_config(max_conclude_gate_rejections=0), llm_call=fake, initial_images=views
        )
        first = fake.calls[0]["messages"]
        blocks = [block for message in first if isinstance(message["content"], list) for block in message["content"]]
        image = next(block for block in blocks if block["type"] == "image_url")
        data = base64.b64decode(image["image_url"]["url"].split(",", 1)[1])
        with Image.open(io.BytesIO(data)) as decoded:
            assert decoded.getpixel((0, 0)) == (255, 0, 0)
        metadata_text = next(block["text"] for block in reversed(blocks) if block.get("type") == "text")
        metadata_json = metadata_text[metadata_text.index("{") :]
        metadata = json.loads(metadata_json)
        assert {url, final_url} <= set(metadata["source_urls"])
        assert len([block for block in blocks if block["type"] == "image_url"]) == 1
        assert result.continuation_context is not None
        await result.continuation_context.llm_call(result.continuation_context.messages, None)
        assert any(
            block.get("type") == "image_url"
            for message in fake.calls[-1]["messages"]
            if isinstance(message["content"], list)
            for block in message["content"]
        )
        for messages in (result.transcript, result.continuation_context.messages):
            assert not [
                block
                for message in messages
                if isinstance(message.get("content"), list)
                for block in message["content"]
                if block.get("type") == "image_url"
            ]

    @pytest.mark.asyncio
    async def test_selection_deduplicates_and_caps_only_known_images(self, monkeypatch):
        monkeypatch.setattr("metaculus_bot.research.agentic_gap_fill.GAP_FILL_INITIAL_RESOLUTION_IMAGE_MAX", 2)
        urls = [f"https://example.com/{name}.png" for name in ("red", "green", "blue")]
        for url, color in zip(urls, ("red", "green", "blue"), strict=True):
            run_cache.put(
                url, run_cache.ImageRead(run_cache.ImageSource(url, _png(color), "image/png"), 200), route="direct"
            )
        views = await _resolution_image_views(["https://example.com/missing", urls[0], urls[0], *urls[1:]])
        assert [view.source_url for view in views] == urls[:2]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["openrouter", "anthropic"])
    async def test_driver_transport_and_continuation_receive_image(self, route, monkeypatch):
        url = "https://example.com/chart.png"
        run_cache.put(
            url, run_cache.ImageRead(run_cache.ImageSource(url, _png("red"), "image/png"), 200), route="direct"
        )
        views = await _resolution_image_views([url])
        monkeypatch.setenv("PERSONAL_ANT_KEY", "test")
        monkeypatch.setenv("OPENROUTER_API_KEY", "test")
        completion = AsyncMock(return_value={"choices": [{"message": {"role": "assistant", "content": "done"}}]})
        monkeypatch.setattr(llm, "acompletion", completion)
        config = LoopConfig(model="anthropic/claude-test", route=route, max_steps=1, wall_deadline_s=30)
        result = await run_agentic_loop("system", "brief", [], config, initial_images=views)
        assert result.continuation_context is not None
        await result.continuation_context.llm_call(result.continuation_context.messages, None)
        for call in completion.await_args_list:
            blocks = [
                block
                for message in call.kwargs["messages"]
                if isinstance(message["content"], list)
                for block in message["content"]
            ]
            assert any(block.get("type") == "image_url" for block in blocks)

    @pytest.mark.asyncio
    async def test_resolution_provider_results_reach_loop_for_correct_question(self, monkeypatch):
        url = "https://example.com/resolution.png"
        unrelated = "https://example.com/unrelated.png"
        for source_url in (url, unrelated):
            run_cache.put(
                source_url,
                run_cache.ImageRead(run_cache.ImageSource(source_url, _png("red"), "image/png"), 200),
                route="direct",
            )
        results = [FetchResult(url=url, status="success", text="chart", http_status=200, content_type="image/png")]
        monkeypatch.setenv("RESOLUTION_SOURCE_ENABLED", "true")
        monkeypatch.setattr(resolution_source, "fetch_resolution_sources", AsyncMock(return_value=results))
        question = make_real_binary_question()
        question.id_of_question = 4242
        question.resolution_criteria = url
        question.fine_print = ""
        model = GeneralLlm(model="test/model")
        orchestrator = ResearchOrchestrator(default_llm=model, summarizer_llm=model)
        monkeypatch.setattr(
            orchestrator,
            "_select_research_providers",
            lambda **kwargs: [(resolution_source.resolution_source_provider(), "resolution_source")],
        )
        gap_fill = AsyncMock(return_value=("bundle", None, None))
        monkeypatch.setattr(orchestrator, "_run_gap_fill_passes", gap_fill)
        await orchestrator.run_research_with_loop(question)
        assert gap_fill.await_args is not None
        assert gap_fill.await_args.kwargs["resolution_image_urls"] == [url]

    @pytest.mark.asyncio
    async def test_digest_failure_keeps_fetched_raster_for_loop(self, monkeypatch):
        url = "https://example.com/chart.png"
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        extractor = AsyncMock()
        extractor.invoke.return_value = ""
        monkeypatch.setattr(page_digest, "_build_image_extractor", lambda: extractor)
        session = FakeSession({url: FakeResponse(200, body=_png("red"), content_type="image/png")})
        result = await fetch_url(
            url,
            policy=replace(RESOLUTION_SOURCE_POLICY, rungs_enabled=frozenset()),
            ctx=LadderContext(session=session, host_sems={}, query="value"),
        )
        assert result.status_reason == "image_reader_failed"
        assert len(await _resolution_image_views([url])) == 1

    @pytest.mark.asyncio
    async def test_missing_cached_image_emits_warning_and_retains_other_images(self, caplog):
        url = "https://example.com/present.png"
        missing = "https://example.com/evicted.png"
        run_cache.put(
            url, run_cache.ImageRead(run_cache.ImageSource(url, _png("red"), "image/png"), 200), route="direct"
        )
        with caplog.at_level("WARNING"):
            views = await _resolution_image_views([missing, url])
        assert [view.source_url for view in views] == [url]
        assert any(record.levelname == "WARNING" and missing in record.getMessage() for record in caplog.records)
        harvested = parse_log_text(
            caplog.text, run_id="run", workflow="workflow", artifact="artifact", run_date="date", log_file="log"
        )
        assert [record["url"] for record in harvested["resolution_image_cache_miss"]] == [missing]
