import hashlib
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from metaculus_bot.research.agentic import python_tool, tools
from metaculus_bot.research.agentic.fetch_outcomes import PlainFetchResult
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.python_tool import run_python
from metaculus_bot.research.fetch_ladder import classify, run_cache
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.fetch_ladder.policy import GAP_FILL_FETCH_POLICY
from metaculus_bot.research.source_documents import parse_source
from tests.agentic_fakes import FakeLlm, loop_config, plan_call, response, tool_call


class TestPythonTool:
    @pytest.mark.asyncio
    async def test_environment_and_working_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SENTINEL_KEY", "secret-value")
        monkeypatch.setattr(python_tool, "namespaces_available", lambda: False)
        outcome = await run_python("import os; print(os.getenv('SENTINEL_KEY')); print(os.getcwd())", tmp_path, {})
        assert "secret-value" not in outcome.content_markdown
        assert "None" in outcome.content_markdown
        assert str(tmp_path) in outcome.content_markdown

    @pytest.mark.asyncio
    async def test_nonzero_exit_delivers_stderr(self, tmp_path: Path) -> None:
        outcome = await run_python("import sys; sys.exit('failed computation')", tmp_path, {})
        assert "failed computation" in outcome.content_markdown
        assert outcome.status == "error"

    @pytest.mark.asyncio
    async def test_timeout_and_output_cap(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(python_tool, "namespaces_available", lambda: False)
        monkeypatch.setattr(python_tool, "PYTHON_TIMEOUT_S", 0.2)
        timeout = await run_python("import time; time.sleep(10)", tmp_path, {})
        assert timeout.status == "error"
        assert "timed out" in timeout.content_markdown
        result = await run_python("print('x' * 20000)", tmp_path, {})
        assert result.truncated
        assert len(result.content_markdown) < 9000

    @pytest.mark.asyncio
    async def test_cached_archive_computation_reaches_finding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        url = "https://example.com/regions.zip"
        archive = BytesIO()
        with ZipFile(archive, "w") as zipped:
            zipped.writestr("regions.csv", "region,value\nnorth,0\nsouth,0\n")
        body = archive.getvalue()
        pending = classify._PendingSource(url, body, 200, "application/zip", "archive")
        cached_source, _ = classify._parse_and_present_source(
            pending, LadderContext(query="regions", policy=GAP_FILL_FETCH_POLICY)
        )
        source = parse_source(body, "application/zip")
        run_cache.put(url, cached_source, route="direct")
        cached = run_cache.source_read_for(url)
        assert isinstance(cached, run_cache.SourceRead)
        assert cached.body == body
        assert cached.retained_bytes == source.retained_bytes + len(body)
        filename = hashlib.sha256(url.encode()).hexdigest()[:16] + ".zip"

        async def fetch_ladder(*args: object, **kwargs: object) -> PlainFetchResult:
            return PlainFetchResult("ok", "local", "archive inventory", [], url, local_kind="archive")

        monkeypatch.setattr(tools, "_fetch_via_ladder", fetch_ladder)
        monkeypatch.setattr(python_tool, "namespaces_available", lambda: False)
        code = f"import os, zipfile; print('cwd=' + os.getcwd()); print(zipfile.ZipFile('{filename}').read('regions.csv').decode()); print('0 of 2 regions')"
        llm = FakeLlm(
            [
                response(tool_calls=[plan_call()]),
                response(tool_calls=[tool_call("fetch", "fetch", {"url": url})]),
                response(tool_calls=[tool_call("python", "run_python", {"code": code, "input_files": [filename]})]),
                response(
                    tool_calls=[
                        tool_call(
                            "record",
                            "record_findings",
                            {
                                "findings": [
                                    {
                                        "claim": "0 of 2 regions",
                                        "evidence_kind": "run_python",
                                        "evidence_refs": ["ev_1"],
                                    }
                                ]
                            },
                        )
                    ]
                ),
                response(
                    tool_calls=[
                        tool_call(
                            "done",
                            "conclude",
                            {
                                "gap_accounting": [
                                    {"gap_id": "g1", "actions_taken": "fetched source", "status": "resolved"}
                                ]
                            },
                        )
                    ]
                ),
            ]
        )
        result = await run_agentic_loop(
            "system", "brief", tools.build_gap_fill_tools("regions"), loop_config(wall_deadline_s=10), llm_call=llm
        )
        assert "0 of 2 regions" in result.findings_markdown
        assert "north,0" in result.findings_markdown
        assert filename in result.findings_markdown
        match = re.search(r"cwd=(/[^\n]+)", result.findings_markdown)
        assert match is not None
        assert not Path(match.group(1)).exists()
        run_cache.clear()
