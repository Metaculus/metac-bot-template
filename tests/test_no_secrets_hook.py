"""The pre-commit guard that refuses staged API keys."""

import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).parents[1] / "scripts" / "hooks" / "no_secrets.py"
OPENROUTER_SHAPED = "sk-or-v1-" + "ab" * 32


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    return tmp_path


def stage(repo: Path, name: str, text: str) -> None:
    (repo / name).write_text(text)
    subprocess.run(["git", "-C", str(repo), "add", name], check=True)


def run_hook(repo: Path, env_file: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK), "--env-file", str(env_file)], cwd=repo, capture_output=True, text=True, check=False
    )


class TestNoSecretsHook:
    def test_clean_change_passes(self, repo: Path, tmp_path: Path) -> None:
        stage(repo, "notes.txt", "nothing secret here\n")
        assert run_hook(repo, tmp_path / "missing.env").returncode == 0

    def test_provider_key_format_is_refused_without_printing_the_key(self, repo: Path, tmp_path: Path) -> None:
        stage(repo, "config.json", f'{{"api_key": "{OPENROUTER_SHAPED}"}}\n')
        result = run_hook(repo, tmp_path / "missing.env")
        assert result.returncode == 1
        assert "config.json: OpenRouter key" in result.stderr
        assert OPENROUTER_SHAPED not in result.stderr

    def test_env_value_is_refused_by_variable_name(self, repo: Path, tmp_path: Path) -> None:
        secret = "token" + "7" * 30
        env_file = tmp_path / "secrets.env"
        env_file.write_text(f'METACULUS_TOKEN="{secret}"\nFLAG=true\nCONTACT=someone@example.com\n')
        stage(repo, "log.txt", f"Authorization: Token {secret}\n")
        result = run_hook(repo, env_file)
        assert result.returncode == 1
        assert "log.txt: value of METACULUS_TOKEN from .env" in result.stderr

    def test_removing_a_key_passes(self, repo: Path, tmp_path: Path) -> None:
        stage(repo, "old.txt", f"{OPENROUTER_SHAPED}\n")
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-qm",
                "seed",
                "--no-verify",
            ],
            check=True,
        )
        stage(repo, "old.txt", "REDACTED\n")
        assert run_hook(repo, tmp_path / "missing.env").returncode == 0
