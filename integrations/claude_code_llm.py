"""Use your own Claude subscription as the bot's LLM, for local testing only.

ClaudeCodeLlm is a GeneralLlm that sends each prompt to the official `claude`
CLI in headless mode (`claude -p`) instead of litellm, so the calls count
against your Claude Pro/Max plan rather than an API key. Anthropic only allows
subscription logins in its own apps, so we call the CLI itself and never pass
its login token to another library.

Everything that makes it "Claude Code" is switched off: its system prompt is
replaced by ours, and it has no tools, MCP servers, skills, CLAUDE.md, memory
or settings. A few lines of context can't be switched off: a one-line
"Claude Agent SDK" preamble, your account email, and an environment block
with the real date. Our system prompt tells the model to use the date in the
question instead.

Setup: run `claude auth login` once in a terminal. Not for GitHub Actions.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile

from forecasting_tools import GeneralLlm
from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a careful forecasting assistant. Follow the user's instructions "
    "and answer in the format they ask for. If the user's message says what "
    "today's date is, that is the current date: ignore any other date in your "
    "context."
)

# Switch off the parts of Claude Code that would add context or extra requests.
_CLI_ENV = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",  # no CLAUDE.md files
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",  # no memory
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",  # no skill list or file notes
    "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS": "1",
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",  # no extra Haiku request per call
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
}


class ClaudeCodeLlm(GeneralLlm):
    # How many `claude -p` processes may run at once, across all instances,
    # so a backtest doesn't burn through the plan's limits in one burst.
    MAX_CONCURRENT_CALLS = 3
    _semaphore: asyncio.Semaphore | None = None

    def __init__(
        self,
        cli_model: str = "claude-sonnet-5-5",
        system_prompt: str = SYSTEM_PROMPT,
        timeout: float = 300,
        allowed_tries: int = 2,
        effort: str | None = None,
        json_schema: dict | None = None,
    ) -> None:
        # The name is only for reports; litellm is never called.
        super().__init__(
            model=f"anthropic/{cli_model}", timeout=timeout, allowed_tries=allowed_tries
        )
        self.cli_model = cli_model
        self.system_prompt = system_prompt
        self.cli_timeout = timeout
        self.effort = effort  # claude --effort; None = the CLI's default
        # claude --json-schema: the answer is JSON matching this schema,
        # returned as a JSON string (like OpenRouter's response_format).
        self.json_schema = json_schema
        if shutil.which("claude") is None:
            raise RuntimeError("The `claude` CLI is not installed or not on PATH.")

    async def _mockable_direct_call_to_model(self, prompt) -> TextTokenCostResponse:
        system_prompt, user_text = self._split_prompt(prompt)
        if ClaudeCodeLlm._semaphore is None:
            ClaudeCodeLlm._semaphore = asyncio.Semaphore(self.MAX_CONCURRENT_CALLS)
        async with ClaudeCodeLlm._semaphore:
            output = await self._run_cli(system_prompt, user_text)
        usage = output.get("usage", {})
        prompt_tokens = (
            usage.get("input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0)
        )
        completion_tokens = usage.get("output_tokens", 0)
        if self.json_schema is not None:
            data = json.dumps(output.get("structured_output") or {})
        else:
            data = output["result"]
        return TextTokenCostResponse(
            data=data,
            prompt_tokens_used=prompt_tokens,
            completion_tokens_used=completion_tokens,
            total_tokens_used=prompt_tokens + completion_tokens,
            model=self.cli_model,
            cost=0.0,  # paid by the subscription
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
        raise TypeError(f"ClaudeCodeLlm only takes text prompts, got {type(prompt)}")

    async def _run_cli(self, system_prompt: str, user_text: str) -> dict:
        args = [
            "claude", "-p",
            "--model", self.cli_model,
            "--system-prompt", system_prompt,
            "--tools", "",  # no built-in tools, so no web search
            "--disallowedTools", "mcp__*",
            "--strict-mcp-config",  # no MCP servers
            "--setting-sources", "",  # no user or project settings
            "--disable-slash-commands",  # no skills
            "--no-chrome",
            "--no-session-persistence",
            "--output-format", "json",
        ]
        if self.effort:
            args += ["--effort", self.effort]
        if self.json_schema is not None:
            args += ["--json-schema", json.dumps(self.json_schema)]
        # Drop any CLAUDE*/ANTHROPIC* variables: an ANTHROPIC_API_KEY would be
        # billed instead of the subscription, and variables inherited from a
        # Claude Code session can break the login.
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("CLAUDE", "ANTHROPIC"))
        }
        env.update(_CLI_ENV)
        # An empty folder, so no project files or CLAUDE.md are picked up.
        with tempfile.TemporaryDirectory(prefix="claude_code_llm_") as empty_dir:
            process = await asyncio.create_subprocess_exec(
                *args,
                cwd=empty_dir,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(user_text.encode()), timeout=self.cli_timeout
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                raise TimeoutError(f"claude -p took longer than {self.cli_timeout}s")
        try:
            output = json.loads(stdout)
        except json.JSONDecodeError:
            raise RuntimeError(
                f"claude -p exited with {process.returncode} and no JSON result. "
                f"stderr: {stderr.decode(errors='replace')[-500:]}"
            )
        if output.get("is_error") or process.returncode != 0:
            raise RuntimeError(f"claude -p failed: {output.get('result')}")
        return output
