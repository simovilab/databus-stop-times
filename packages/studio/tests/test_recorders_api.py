"""`/api/recorders`: what the status files, events log and spools hold."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from stoptimes.core.contracts.source import FeedKind
from stoptimes.record import status
from stoptimes.record.recorder import spool_path_for
from stoptimes.record.storage.spool import Spool
from stoptimes.studio.app import create_app
from stoptimes.studio.jobs.runner import JobRunner

from .data_fixtures import write_agency


@pytest.fixture
def status_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "status"
    monkeypatch.setenv("STOPTIMES_STATUS_DIR", str(directory))
    monkeypatch.setenv("STOPTIMES_SOURCES", str(write_agency(tmp_path / "agencies")))
    return directory


@pytest.fixture
def client(status_dir: Path, make_runner: Callable[..., JobRunner]) -> Iterator[TestClient]:
    with TestClient(create_app(runner=make_runner())) as test_client:
        yield test_client


def test_agency_without_status(client: TestClient, status_dir: Path) -> None:
    listing = client.get("/api/recorders").json()
    assert listing["status_dir"] == str(status_dir)
    assert [(r["name"], r["has_status"]) for r in listing["recorders"]] == [("demo", False)]
    detail = client.get("/api/recorders/demo").json()
    assert detail["raw"] == {} and detail["feeds"] == {} and detail["last_event"] is None


def test_status_files(client: TestClient, status_dir: Path) -> None:
    stats = {"vehicle_positions": {"polls": 10, "written": 8, "skipped_unchanged": 1, "errors": 1,
                                   "last_poll_utc": "2026-11-11T10:00:00+00:00"}}  # fmt: skip
    status.update("demo", str(status_dir), event=True, state="starting", run_id="r1")
    status.update("demo", str(status_dir), event=True, state="stopped", stopped_reason="signal",
                  stats=stats, last_poll_utc="2026-11-11T10:00:00+00:00")  # fmt: skip
    status.update("other", str(status_dir), state="crashed", error="boom")
    rows = {r["name"]: r for r in client.get("/api/recorders").json()["recorders"]}
    assert set(rows) == {"demo", "other"} and rows["other"]["state"] == "crashed"
    assert rows["demo"]["last_poll_age_s"] > 0 and rows["demo"]["has_status"]
    detail = client.get("/api/recorders/demo").json()
    assert detail["run_id"] == "r1" and detail["stopped_reason"] == "signal"
    assert detail["feeds"]["vehicle_positions"]["written"] == 8
    assert '"state": "stopped"' in detail["last_event"]
    assert detail["spools"] == [] and detail["spool_error"] is None
    assert client.get("/api/recorders/other").json()["error"] == "boom"


def test_spool_sizes(
    client: TestClient, status_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spools = tmp_path / "spool"
    spools.mkdir()
    Spool(spool_path_for(spools, "demo", FeedKind.VEHICLE_POSITIONS))  # creates the file
    monkeypatch.setenv("STUDIO_SPOOL_DIR", str(spools))
    detail = client.get("/api/recorders/demo").json()
    assert [(s["feed"], s["rows"]) for s in detail["spools"]] == [("vehicle_positions", 0)]
    assert detail["spools"][0]["bytes"] > 0
    assert client.get("/api/data/options").json()["spool_dir"] is True


@pytest.mark.parametrize("name", ["nope", "..", "a b", "x" * 80])
def test_unknown_recorder(client: TestClient, name: str) -> None:
    assert client.get(f"/api/recorders/{name}").status_code == 404
