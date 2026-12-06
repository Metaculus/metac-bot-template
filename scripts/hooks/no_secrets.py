#!/usr/bin/env python3
"""Refuse a commit whose staged additions contain an API key.

Checks every added line for the exact secret values in this repo's .env and for the provider key formats the bot
uses, and names the file and key type without printing the key. Runs as a pre-commit hook in this repo and, through
the core.hooksPath that scripts/artifacts_link.sh sets, in the private artifacts repo.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
MIN_SECRET_CHARS = 16
KEY_PATTERNS = {
    "OpenRouter key": re.compile(rb"sk-or-v1-[0-9a-f]{32,}"),
    "Anthropic key": re.compile(rb"sk-ant-[A-Za-z0-9_-]{20,}"),
    "OpenAI project key": re.compile(rb"sk-proj-[A-Za-z0-9_-]{20,}"),
    "GitHub token": re.compile(rb"gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{40,}"),
}
ENV_LINE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['\"]?([^'\"#\s]+)")
MAX_REPORTED = 20


def env_secrets(env_file: Path) -> dict[bytes, str]:
    """Map each secret-looking value in the env file to its variable name; emails, URLs and flags are not secrets."""
    if not env_file.exists():
        return {}
    secrets = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        match = ENV_LINE.match(line)
        if match is None:
            continue
        name, value = match.groups()
        if len(value) >= MIN_SECRET_CHARS and "@" not in value and not value.startswith(("http", "/")):
            secrets[value.encode()] = name
    return secrets


def staged_findings(secrets: dict[bytes, str]) -> list[tuple[str, str]]:
    diff = subprocess.Popen(
        ["git", "diff", "--cached", "--no-color", "--no-ext-diff", "--text", "-U0", "--diff-filter=ACMR"],
        stdout=subprocess.PIPE,
    )
    assert diff.stdout is not None
    findings: list[tuple[str, str]] = []
    path = ""
    for line in diff.stdout:
        if line.startswith(b"+++ "):
            path = line[6:].rstrip(b"\n").decode(errors="replace") if line.startswith(b"+++ b/") else ""
            continue
        if not line.startswith(b"+"):
            continue
        kinds = [kind for kind, pattern in KEY_PATTERNS.items() if pattern.search(line)]
        kinds += [f"value of {name} from .env" for value, name in secrets.items() if value in line]
        findings.extend((path, kind) for kind in kinds)
    if diff.wait() != 0:
        raise SystemExit("git diff --cached failed")
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    findings = sorted(set(staged_findings(env_secrets(parser.parse_args().env_file))))
    if not findings:
        return 0
    print("commit refused: staged changes add what looks like an API key.", file=sys.stderr)
    for path, kind in findings[:MAX_REPORTED]:
        print(f"  {path}: {kind}", file=sys.stderr)
    print("Remove or redact the key (replace it with REDACTED), re-stage, and commit again.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
