"""`stoptimes.core.jobevents.emit`: one JSON line per call, a no-op when unset, never raises."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from stoptimes.core.jobevents import EVENTS_ENV, emit


def test_emit_appends_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "events.jsonl"
    monkeypatch.setenv(EVENTS_ENV, str(path))
    emit("fit")
    emit("baselines", 1, 2)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [
        {"stage": "fit", "done": None, "total": None},
        {"stage": "baselines", "done": 1, "total": 2},
    ]


def test_emit_is_a_noop_when_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(EVENTS_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    emit("fit")
    assert list(tmp_path.iterdir()) == []


def test_emit_never_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(EVENTS_ENV, str(tmp_path / "missing-dir" / "events.jsonl"))
    emit("fit")  # unwritable path: swallowed
