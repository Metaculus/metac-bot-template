"""Consent widgets are removed before extraction without dropping article content."""

from __future__ import annotations

import re

from metaculus_bot.research.fetch_ladder.classify import _extract_page_text


def test_consent_widget_is_removed_while_cookie_research_article_is_preserved() -> None:
    article_values = set(range(100, 120))
    consent_values = set(range(1_000, 1_080))
    article = " ".join(
        f"Treatment group {index} used the service for {value} days." for index, value in enumerate(article_values)
    )
    consent = " ".join(f"Consent option {value} personalizes advertisements." for value in consent_values)
    html = (
        "<html><body>"
        f'<div id="cookie-consent-banner" role="dialog"><p>{consent}</p>'
        "<button>Accept all</button><button>Reject optional</button></div>"
        f"<article><h1>Cookie use in the study</h1><p>{article}</p></article>"
        "</body></html>"
    )

    extraction = _extract_page_text(html, html.encode(), "https://example.test/study", 0.0)

    assert extraction.text is not None
    extracted_values = {int(value) for value in re.findall(r"\d+", extraction.text)}
    assert article_values <= extracted_values
    assert consent_values.isdisjoint(extracted_values)


def test_consent_only_page_has_no_extracted_text() -> None:
    html = (
        "<html><body>"
        '<div id="onetrust-consent-sdk" role="dialog">'
        "We use cookies to personalize content. Accept all or reject optional cookies."
        "<button>Accept all</button></div>"
        "</body></html>"
    )

    extraction = _extract_page_text(html, html.encode(), "https://example.test/consent", 0.0)

    assert extraction.text is None


def test_xhtml_with_xml_declaration_falls_back_to_original_body() -> None:
    article_values = set(range(10, 30))
    article = " ".join(f"Filing total {value} in district {index}." for index, value in enumerate(article_values))
    xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        f"<article><h1>Filing report</h1><p>{article}</p></article>"
        "</body></html>"
    )

    extraction = _extract_page_text(xhtml, xhtml.encode(), "https://example.test/report.xhtml", 0.0)

    assert extraction.text is not None
    extracted_values = {int(value) for value in re.findall(r"\d+", extraction.text)}
    assert article_values <= extracted_values


def test_comment_only_body_does_not_raise() -> None:
    body = "<!-- nothing here -->"

    extraction = _extract_page_text(body, body.encode(), "https://example.test/empty", 0.0)

    assert extraction.text is None
