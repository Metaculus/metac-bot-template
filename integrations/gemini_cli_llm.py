"""Use your own Google AI account as the bot's LLM via the Antigravity CLI (`agy`),
for local testing only (mirroring `integrations/claude_code_llm.py`).

Google retired personal Google-account login on the older `gemini` CLI in favor
of Antigravity (`agy`). GeminiCliLlm sends each prompt to `agy` in headless
print mode (`agy -p ... --output-format json`) with `--json-schema` for
structured output, so calls use your logged-in Google AI / Antigravity account
rather than a paid API key.

To keep backtests fair and leak-free:
- Runs in a temporary empty directory with `--disable-slash-commands`.
- Passes a temporary `--settings` file denying shell, file, web, and MCP tools.
- Prepends an instruction telling the model not to use tools and to honor the
  prompt's "today" date rather than the real clock.

Setup (one-time, Windows PowerShell):
  1. Install `agy`: `irm https://antigravity.google/cli/install.ps1 | iex`
  2. Run `agy` once in a terminal and sign in with Google.
Not for GitHub Actions.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path

from forecasting_tools import GeneralLlm
from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse

logger = logging.getLogger(__name__)

# Default model on `agy` (run `agy models` to see all models on your account).
# Override via AGY_MODEL (or GEMINI_CLI_MODEL), e.g. "gemini-4-neon-high" or
# "claude-sonnet-5-5-medium".
DEFAULT_AGY_MODEL = "gemini-4-neon-medium"

SYSTEM_PROMPT = (
    "You are a careful forecasting assistant. Follow the user's instructions "
    "and answer in the format they ask for. Do not call any tools, read files, "
    "or search the web. If the message says what today's date is, treat that "
    "as the current date and ignore any other date in your environment."
)

# Deny all interactive/external tools in headless backtests so the model cannot
# search the web or inspect local files.
_DENY_ALL_SETTINGS = {
    "permissions": {
        "deny": [
            "command(*)",
            "read_file(*)",
            "write_file(*)",
            "edit_file(*)",
            "read_url(*)",
            "execute_url(*)",
            "search_web(*)",
            "mcp(*)",
        ]
    }
}

_CODE_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


def _find_agy_binary() -> str | None:
    """Locate `agy` on PATH or in its default Windows/Unix install directory."""
    found = shutil.which("agy")
    if found:
        return found
    candidates = []
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidates.append(Path(local_app_data) / "agy" / "bin" / "agy.exe")
    else:
        candidates.append(Path.home() / ".local" / "bin" / "agy")
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def _extract_json_text(text: str) -> str:
    """Extract a JSON object from raw model text (handles markdown code fences)."""
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    match = _CODE_FENCE.search(stripped)
    if match:
        return match.group(1).strip()
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _parse_stream_json_result(raw_out: str) -> dict | None:
    """Return the terminal `result` payload from `agy --output-format stream-json` NDJSON."""
    result: dict | None = None
    for line in raw_out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("event") == "result" and isinstance(event.get("result"), dict):
            result = event["result"]
    return result


_EFFORT_SUFFIXES = ("-none", "-low", "-medium", "-high", "-xhigh", "-max")


def _resolve_model_and_effort(model: str, effort: str | None) -> tuple[str, str | None]:
    """`agy` embeds effort in model IDs like `gemini-4-neon-medium` and rejects
    a conflicting `--effort` flag. If `model` already ends in an effort suffix,
    replace that suffix when `effort` is requested instead of passing `--effort`."""
    if not effort:
        return model, None
    for suffix in _EFFORT_SUFFIXES:
        if model.endswith(suffix):
            return model[: -len(suffix)] + f"-{effort}", None
    return model, effort


class GeminiCliLlm(GeneralLlm):
    # Limit concurrent `agy` processes so a backtest stays within account quota.
    MAX_CONCURRENT_CALLS = 2
    _semaphore: asyncio.Semaphore | None = None

    def __init__(
        self,
        cli_model: str | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        timeout: float = 300,
        allowed_tries: int = 2,
        effort: str | None = None,
        json_schema: dict | None = None,
    ) -> None:
        raw_model = (
            cli_model
            or os.getenv("AGY_MODEL")
            or os.getenv("GEMINI_CLI_MODEL")
            or DEFAULT_AGY_MODEL
        )
        resolved_model, resolved_effort = _resolve_model_and_effort(raw_model, effort)
        # Name is only for reports; litellm is never called.
        super().__init__(
            model=f"agy/{resolved_model}",
            timeout=timeout,
            allowed_tries=allowed_tries,
        )
        self.cli_model = resolved_model
        self.system_prompt = system_prompt
        self.cli_timeout = timeout
        self.effort = resolved_effort
        self.json_schema = json_schema
        self._cli_bin = _find_agy_binary()
        if self._cli_bin is None:
            raise RuntimeError(
                "The `agy` CLI is not installed or not found. "
                "Install it on Windows with `irm https://antigravity.google/cli/install.ps1 | iex` "
                "(or `curl -fsSL https://antigravity.google/cli/install.sh | bash` on macOS/Linux) "
                "and run `agy` once to sign in with Google."
            )

    async def _mockable_direct_call_to_model(self, prompt) -> TextTokenCostResponse:
        system_prompt, user_text = self._split_prompt(prompt)
        full_prompt = f"{system_prompt}\n\n---\n\n{user_text}" if system_prompt else user_text

        if GeminiCliLlm._semaphore is None:
            GeminiCliLlm._semaphore = asyncio.Semaphore(self.MAX_CONCURRENT_CALLS)
        async with GeminiCliLlm._semaphore:
            output = await self._run_cli(full_prompt)

        if self.json_schema is not None:
            structured = output.get("structured_output")
            if structured is not None:
                data = json.dumps(structured)
            else:
                data = _extract_json_text(output.get("response") or "")
        else:
            data = output.get("response") or ""

        usage = output.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens", 0) or 0)
        completion_tokens = int(usage.get("output_tokens", 0) or 0) + int(
            usage.get("thinking_tokens", 0) or 0
        )
        total_tokens = int(usage.get("total_tokens", 0) or 0) or (
            prompt_tokens + completion_tokens
        )
        return TextTokenCostResponse(
            data=data,
            prompt_tokens_used=prompt_tokens,
            completion_tokens_used=completion_tokens,
            total_tokens_used=total_tokens,
            model=self.cli_model,
            cost=0.0,  # covered by the Google AI / Antigravity account
        )

    def _split_prompt(self, prompt) -> tuple[str, str]:
        """Turn a GeneralLlm prompt into (system prompt, user text)."""
        if isinstance(prompt, str):
            return self.system_prompt, prompt
        if isinstance(prompt, list):
            system_parts = [m["content"] for m in prompt if m["role"] == "system"]
            others = [m for m in prompt if m["role"] != "system"]
            system_prompt = "\n\n".join([self.system_prompt, *system_parts])
            if len(others) == 1:
                return system_prompt, others[0]["content"]
            user_text = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in others)
            return system_prompt, user_text
        raise TypeError(f"GeminiCliLlm only takes text prompts, got {type(prompt)}")

    async def _run_cli(self, full_prompt: str) -> dict:
        # Empty temp dir with locked-down settings and optional JSON schema file.
        with tempfile.TemporaryDirectory(prefix="agy_cli_llm_") as empty_dir:
            tmp = Path(empty_dir)
            settings_path = tmp / "settings.json"
            settings_path.write_text(json.dumps(_DENY_ALL_SETTINGS), encoding="utf-8")

            args = [
                self._cli_bin,
                "--model", self.cli_model,
                "--disable-slash-commands",
                "--input-format", "stream-json",
                "--output-format", "stream-json",
                "--settings", str(settings_path),
            ]
            if self.effort:
                args += ["--effort", self.effort]
            if self.json_schema is not None:
                schema_path = tmp / "schema.json"
                schema_path.write_text(json.dumps(self.json_schema), encoding="utf-8")
                args += ["--json-schema", str(schema_path)]

            # Send prompt on stdin as NDJSON so long prompts (e.g. raw v2 Exa
            # excerpts) never hit Windows' 32k command-line length limit.
            stdin_payload = (
                json.dumps({"event": "user", "message": {"content": full_prompt}}) + "\n"
            ).encode("utf-8")

            process = await asyncio.create_subprocess_exec(
                *args,
                cwd=empty_dir,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(stdin_payload),
                    timeout=self.cli_timeout,
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                raise TimeoutError(f"agy CLI took longer than {self.cli_timeout}s")

        raw_out = stdout.decode("utf-8", errors="replace").strip()
        output = _parse_stream_json_result(raw_out)
        if output is None:
            raise RuntimeError(
                f"agy CLI exited with {process.returncode} and no stream-json result. "
                f"stderr: {stderr.decode('utf-8', errors='replace')[-500:]}"
            )
        if output.get("status") == "ERROR" or output.get("error") or process.returncode != 0:
            raise RuntimeError(
                f"agy CLI failed (exit {process.returncode}): "
                f"{output.get('error') or stderr.decode('utf-8', errors='replace')[-500:]}"
            )
        return output
