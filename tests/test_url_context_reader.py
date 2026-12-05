"""Tests for request construction and response handling in the shared Gemini URL-context reader.

The fake SDK boundary keeps the tests offline. They check that caller inputs reach the request,
response text is returned, retrieval metadata is exposed, and the non-answer sentinel remains
available to the downstream parser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from metaculus_bot.research import url_context_reader
from metaculus_bot.research.url_context_reader import build_document_prompt, run_url_context_read

_ASK = "How many major work stoppages began in 2026, and as of what date?"
_FAKE_ANSWER = "Twelve, per the table dated 2026-08-28."


class TestTheDocumentPromptKeepsAReadCheckable:
    """The formatter preserves caller inputs and the parser's sentinel."""

    def test_the_callers_ask_is_carried_through(self):
        """The wrapper adds instructions; the ask is what the read is FOR."""
        assert _ASK in build_document_prompt(_ASK)

    def test_the_non_answer_opens_with_a_machine_readable_sentinel(self):
        """The downstream reader matches this sentinel when deciding whether to withhold an answer."""
        assert url_context_reader.NOT_ADDRESSED_SENTINEL == "NOT_ADDRESSED"
        assert url_context_reader.NOT_ADDRESSED_SENTINEL in build_document_prompt(_ASK)


def _document_response(text: str) -> Any:
    """A fake Gemini response shaped like the typed SDK models the reader's telemetry reads."""
    url_metadata = [
        SimpleNamespace(url_retrieval_status="URL_RETRIEVAL_STATUS_SUCCESS", retrieved_url="https://bls.gov/wsp/")
    ]
    candidate = SimpleNamespace(url_context_metadata=SimpleNamespace(url_metadata=url_metadata))
    return SimpleNamespace(text=text, candidates=[candidate])


class TestTheReadActuallySendsThatPrompt:
    """The read passes the formatted caller ask and URL to the SDK."""

    @pytest.fixture
    def sent_contents(self, monkeypatch) -> list[str]:
        """Capture the contents each ``generate_content`` call receives."""
        contents: list[str] = []

        def _fake_client(**_kwargs: Any) -> Any:
            def _generate_content(**kwargs: Any) -> Any:
                contents.append(kwargs["contents"])
                return _document_response(_FAKE_ANSWER)

            return SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))

        monkeypatch.setattr("google.genai.Client", _fake_client)
        return contents

    def test_the_prompt_and_the_url_both_reach_the_model(self, sent_contents):
        text, n_retrievals, statuses = run_url_context_read(
            "https://bls.gov/wsp/",
            _ASK,
            api_key="key",
            role="resolution_source",
            model="gemini-test",
            thinking_level="low",
            timeout_ms=13_000,
            attempts=1,
        )

        assert len(sent_contents) == 1
        assert sent_contents[0].startswith(build_document_prompt(_ASK))
        assert sent_contents[0].endswith("URL: https://bls.gov/wsp/")
        assert _ASK in sent_contents[0]
        assert text == _FAKE_ANSWER
        assert n_retrievals == 1
        assert statuses == ["URL_RETRIEVAL_STATUS_SUCCESS"]


@dataclass
class _UrlMetadata:
    url_retrieval_status: str
    retrieved_url: str


@dataclass
class _UrlContextMetadata:
    url_metadata: list[_UrlMetadata]


@dataclass
class _Candidate:
    url_context_metadata: _UrlContextMetadata | None
    grounding_metadata: None = None


@dataclass
class _Response:
    text: str | None
    candidates: list[_Candidate] = field(default_factory=list)
    usage_metadata: None = None
    model_version: str = "gemini-test"


class _FakeModels:
    def __init__(self, response: Any, calls: list[dict[str, Any]]) -> None:
        self._response = response
        self._calls = calls

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self._calls.append({"model": model, "contents": contents, "config": config})
        return self._response


def _install_fake_client(monkeypatch: pytest.MonkeyPatch, response: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    class _FakeClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            del api_key, http_options
            self.models = _FakeModels(response, calls)

    monkeypatch.setattr("google.genai.Client", _FakeClient)
    return calls


def _read(ask: str = "what does it say?", **overrides: Any) -> tuple[str, int, list[str]]:
    kwargs: dict[str, Any] = {
        "api_key": "key",
        "role": "resolution_source",
        "model": "gemini-test",
        "thinking_level": "low",
        "timeout_ms": 10_000,
        "attempts": 1,
    }
    kwargs.update(overrides)
    return url_context_reader.run_url_context_read("https://x.example.gov/report", ask, **kwargs)


class TestRunUrlContextRead:
    def test_a_grounded_answer_comes_back_with_its_retrieval_count_and_statuses(self, monkeypatch):
        answer = "The report says 12."
        ask = "what does it say?"
        response = _Response(
            text=answer,
            candidates=[
                _Candidate(
                    _UrlContextMetadata(
                        [
                            _UrlMetadata("URL_RETRIEVAL_STATUS_SUCCESS", "https://x.example.gov/report"),
                            _UrlMetadata("URL_RETRIEVAL_STATUS_ERROR", "https://x.example.gov/other"),
                        ]
                    )
                )
            ],
        )
        calls = _install_fake_client(monkeypatch, response)

        text, n_success, statuses = _read(ask=ask)

        assert text == answer
        assert n_success == 1
        assert statuses == ["URL_RETRIEVAL_STATUS_SUCCESS", "URL_RETRIEVAL_STATUS_ERROR"]
        assert calls[0]["contents"].endswith("URL: https://x.example.gov/report")
        assert ask in calls[0]["contents"]

    def test_a_response_with_no_text_part_reads_as_an_empty_answer(self, monkeypatch):
        """The SDK's `.text` is None when no candidate carries a text part. Both callers withhold
        on an empty answer, so this must come back as "" and not as a crash or a fabricated
        string."""
        _install_fake_client(monkeypatch, _Response(text=None, candidates=[_Candidate(None)]))

        text, n_success, statuses = _read()

        assert text == ""
        assert n_success == 0
        assert statuses == []

    def test_a_response_without_the_text_property_fails_loudly(self, monkeypatch):
        """Read directly rather than through `getattr(..., "")`: an SDK rename must surface as an
        error on the paid call, not be laundered into "the model answered nothing"."""

        @dataclass
        class _Renamed:
            candidates: list[Any] = field(default_factory=list)
            usage_metadata: None = None
            model_version: str = "gemini-test"

        _install_fake_client(monkeypatch, _Renamed())

        with pytest.raises(AttributeError):
            _read()
