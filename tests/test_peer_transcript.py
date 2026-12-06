import json

from metaculus_bot.research.agentic.peer_transcript import render_peer_transcript


class TestPeerTranscript:
    def test_preserves_research_and_removes_forecast_and_thinking(self) -> None:
        plan = {
            "dry_run_forecast": {"declared_percentiles": [987654321]},
            "gaps": ["find GDP"],
            "assumptions": ["trend"],
        }
        messages = [
            {"role": "system", "content": "system secret"},
            {"role": "user", "content": "brief secret"},
            {
                "role": "assistant",
                "content": "Visible notes",
                "reasoning_content": "hidden reasoning",
                "tool_calls": [
                    {"function": {"name": "set_research_plan", "arguments": json.dumps(plan)}},
                    {"function": {"name": "run_python", "arguments": '{"code":"print(7 * 8)"}'}},
                ],
            },
            {"role": "tool", "name": "run_python", "content": "source statistic 37; computed result 56"},
            {
                "role": "assistant",
                "content": 'Findings here\n\nSTRUCTURED FORECAST\n```json\n{"posterior_prob": 0.87654321}\n```\nMore notes',
            },
        ]
        rendered = render_peer_transcript(messages)
        for expected in (
            "Visible notes",
            "find GDP",
            "trend",
            "print(7 * 8)",
            "source statistic 37; computed result 56",
            "Findings here",
            "More notes",
        ):
            assert expected in rendered
        for excluded in ("987654321", "0.87654321", "hidden reasoning", "system secret", "brief secret"):
            assert excluded not in rendered
        assert messages[2]["tool_calls"][0]["function"]["arguments"] == json.dumps(plan)

    def test_empty_for_no_visible_research(self) -> None:
        assert render_peer_transcript([{"role": "user", "content": "brief"}]) == ""

    def test_unlabelled_forecast_fence_is_removed_without_dropping_other_json(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": 'before\n```json\n{"source_count": 3}\n```\n```json\n{"question_type":"binary","posterior_prob":0.123456789}\n```\nafter',
            }
        ]
        rendered = render_peer_transcript(messages)
        assert '"source_count": 3' in rendered
        assert "0.123456789" not in rendered
        assert "before" in rendered
        assert "after" in rendered

    def test_malformed_plan_arguments_are_left_out(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": "Planning.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "set_research_plan",
                            "arguments": '{"dry_run_forecast": "0.73", "gaps": [',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "set_research_plan",
                "content": "Rejected: invalid JSON.",
            },
        ]
        rendered = render_peer_transcript(messages)
        assert "0.73" not in rendered
        assert "Rejected: invalid JSON." in rendered
