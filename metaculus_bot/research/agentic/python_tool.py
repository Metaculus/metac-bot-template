"""Run question-scoped Python computations and expose their delivered output."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
import subprocess
import sys
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from metaculus_bot.constants import GAP_FILL_V2_EVIDENCE_PASSAGE_MAX_CHARS
from metaculus_bot.research.agentic.types import EvidencePassage, ToolOutcome

logger = logging.getLogger(__name__)
PYTHON_TIMEOUT_S = 120.0
PYTHON_OUTPUT_LIMIT = 8000
PYTHON_ENVIRONMENT = {"PATH": os.defpath, "LANG": "C.UTF-8"}
UNSHARE_ARGV = ("unshare", "--user", "--map-root-user", "--pid", "--fork", "--net")


@dataclass
class PythonWorkspace:
    path: Path
    sources: dict[str, str] = field(default_factory=dict)
    max_result_chars: int = PYTHON_OUTPUT_LIMIT


workspace: ContextVar[PythonWorkspace] = ContextVar("python_workspace")


@lru_cache(maxsize=1)
def namespaces_available() -> bool:
    if shutil.which(UNSHARE_ARGV[0]) is None:
        available = False
    else:
        available = (
            subprocess.run(  # noqa: S603  # fixed namespace probe argv
                [*UNSHARE_ARGV, sys.executable, "-I", "-c", "pass"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            ).returncode
            == 0
        )
    logger.info("Agentic Python isolation mode: %s", "unshare" if available else "environment only")
    return available


async def run_python(
    code: str,
    directory: Path,
    sources: dict[str, str],
    input_files: list[str] | None = None,
    *,
    max_output_chars: int = PYTHON_OUTPUT_LIMIT,
) -> ToolOutcome:
    inputs = input_files or []
    if any(name not in sources for name in inputs):
        return ToolOutcome(
            content_markdown="Input files must be names delivered by fetch.", status="error", method="run_python"
        )
    command = [sys.executable, "-I", "-c", code]
    if namespaces_available():
        command = [*UNSHARE_ARGV, *command]
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=directory,
        env={**PYTHON_ENVIRONMENT, "HOME": str(directory)},
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    stream = process.stdout
    assert stream is not None
    output = bytearray()
    clipped = False

    async def consume() -> None:
        nonlocal clipped
        while chunk := await stream.read(8192):
            available = max(0, max_output_chars - len(output))
            output.extend(chunk[:available])
            clipped |= len(chunk) > available
        await process.wait()

    try:
        await asyncio.wait_for(consume(), PYTHON_TIMEOUT_S)
    except TimeoutError:
        os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
        return ToolOutcome(content_markdown="Python execution timed out.", method="run_python", status="error")
    except asyncio.CancelledError:
        os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
        raise
    rendered = output.decode("utf-8", errors="replace")
    if clipped:
        rendered += "\n[truncated output]"
    body = f"Code:\n{code}\nInput files: {', '.join(inputs) or 'none'}\nOutput:\n{rendered}"
    evidence_body = body[:GAP_FILL_V2_EVIDENCE_PASSAGE_MAX_CHARS]
    output_header = f"Code:\n{code}\nInput files: {', '.join(inputs) or 'none'}\nOutput:\n"
    passages = (
        [
            EvidencePassage(
                source_url=sources[inputs[0]],
                text=evidence_body,
                retrieval_method="run_python",
                content_origin="structured_data",
                clipped=clipped or len(evidence_body) < len(body),
            )
        ]
        if inputs
        and process.returncode == 0
        and len(output_header) < GAP_FILL_V2_EVIDENCE_PASSAGE_MAX_CHARS
        and rendered
        else []
    )
    return ToolOutcome(
        content_markdown=body,
        method="run_python",
        status="ok" if process.returncode == 0 else "error",
        truncated=clipped,
        evidence_passages=passages,
    )
