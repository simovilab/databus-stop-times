"""`stoptimes studio token new` prints one tokens-file line that the server accepts."""

from __future__ import annotations

from pathlib import Path

import pytest
from stoptimes.cli.main import app as cli_app
from stoptimes.studio.auth import load_tokens
from stoptimes.studio.config import get_settings
from stoptimes.studio.schemas import Role
from typer.testing import CliRunner


def test_token_new_prints_one_loadable_line(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli_app, ["studio", "token", "new", "--role", "operator", "--name", "Ops Team"]
    )
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert len(lines) == 1
    token, role, name = lines[0].split(" ", 2)
    assert (role, name) == ("operator", "Ops Team")
    path = tmp_path / "tokens"
    path.write_text(result.stdout)
    path.chmod(0o600)
    user = load_tokens(path).lookup(token)
    assert user is not None and user.role is Role.OPERATOR and user.name == "Ops Team"
    assert list(tmp_path.iterdir()) == [path]  # the command wrote nothing itself


def test_token_new_rejects_a_bad_role() -> None:
    result = CliRunner().invoke(
        cli_app, ["studio", "token", "new", "--role", "root", "--name", "x"]
    )
    assert result.exit_code == 2
    assert result.stdout == ""


def test_api_help_mentions_the_tokens_file() -> None:
    result = CliRunner().invoke(cli_app, ["studio", "api", "--help"])
    assert "STUDIO_TOKENS_FILE" in result.stdout


def test_settings_read_the_tokens_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_settings().tokens_file is None
    monkeypatch.setenv("STUDIO_TOKENS_FILE", str(tmp_path / "tokens"))
    assert get_settings().tokens_file == tmp_path / "tokens"
