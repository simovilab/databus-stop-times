"""Log reading by byte offset, result parsing, and settings from the environment."""

from __future__ import annotations

from pathlib import Path

import pytest
from stoptimes.studio.config import SettingsError, get_settings
from stoptimes.studio.jobs import files


def test_read_log_never_splits_a_character(tmp_path: Path) -> None:
    path = tmp_path / "output.log"
    path.write_bytes("aé€😀b".encode())  # 1 + 2 + 3 + 4 + 1 bytes
    text, offset, chunks = "", 0, []
    while True:
        chunk, next_offset = files.read_log(path, offset, 4)
        if next_offset == offset:
            break
        chunks.append(chunk)
        offset = next_offset
    text = "".join(chunks)
    assert text == "aé€😀b"
    assert offset == 11
    assert files.read_log(tmp_path / "missing.log", 5, 10) == ("", 5)


def test_read_result_prefers_result_json(tmp_path: Path) -> None:
    (tmp_path / files.LOG_FILENAME).write_text('{"from": "log"}\n')
    assert files.read_result(tmp_path) == {"from": "log"}
    (tmp_path / files.RESULT_FILENAME).write_text('{"from": "file"}')
    assert files.read_result(tmp_path) == {"from": "file"}
    (tmp_path / files.RESULT_FILENAME).write_text("[1, 2]")
    assert files.read_result(tmp_path) is None


def test_settings_defaults_and_env(studio_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    assert (settings.host, settings.port, settings.max_heavy_jobs) == ("127.0.0.1", 8020, 1)
    assert settings.cors_origins == ("http://localhost:3000",)
    assert settings.jobs_dir == studio_env.resolve() / "studio" / "jobs"
    monkeypatch.setenv("STUDIO_PORT", "9001")
    monkeypatch.setenv("STUDIO_MAX_HEAVY_JOBS", "2")
    monkeypatch.setenv("STUDIO_CORS_ORIGINS", "http://a, http://b")
    settings = get_settings()
    assert (settings.port, settings.max_heavy_jobs) == (9001, 2)
    assert settings.cors_origins == ("http://a", "http://b")
    monkeypatch.setenv("STUDIO_MAX_HEAVY_JOBS", "0")
    with pytest.raises(SettingsError):
        get_settings()


def test_main_refuses_a_public_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    from stoptimes.studio import app

    monkeypatch.setenv("STUDIO_HOST", "0.0.0.0")  # noqa: S104
    with pytest.raises(SystemExit, match="refuses to bind.*STUDIO_TOKENS_FILE"):
        app.main()
