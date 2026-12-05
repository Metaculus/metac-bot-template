from metaculus_bot.research.resolution_fetch_result import FetchResult, _fetch_result_sources
from metaculus_bot.run_status import RunStatus
from scripts.forecast_run_summary import _parse_status


def test_expected_source_losses_are_notes_and_unknown_losses_are_causes():
    status = RunStatus()
    status.set_outcome("clean")
    for token in (
        "blocked",
        "js_wall",
        "robots_disallowed",
        "no_resolving_content",
        "stale_data",
        "not_found",
        "http_403",
        "out_of_credits",
        "http_429",
        "unsupported_type",
        "error(http_503)",
        "something_new",
    ):
        status.record_provider_result(
            name="resolution_source", status="ok", error_type=None, details={"sources": {"example": token}}
        )
    payload = status.payload()
    assert sum(item["affected"] for item in payload["expected"]) == 8
    assert sum(item["affected"] for item in payload["causes"]) == 4
    parsed = _parse_status(payload)
    assert [item.affected for item in parsed.expected] == [item["affected"] for item in payload["expected"]]
    assert [item.affected for item in parsed.causes] == [item["affected"] for item in payload["causes"]]


def test_resolution_source_rate_limit_remains_a_cause():
    result = FetchResult(url="https://example.org", status="blocked", text="", http_status=429, content_type=None)
    status = RunStatus()
    status.record_provider_result(
        name="resolution_source", status="empty", error_type=None, details={"sources": _fetch_result_sources([result])}
    )
    assert status.payload()["expected"] == []
    assert status.payload()["causes"][0]["http_status"] == 429
