"""The Data area's API: datasets, coverage, diagnosis, options, roles (docs/UI_DESIGN.md §4)."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from stoptimes.core.catalog.store import Catalog
from stoptimes.studio.app import create_app
from stoptimes.studio.config import diagnosis_dir, get_settings
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.schemas import TERMINAL_STATES

from .data_fixtures import write_agency, write_positions, write_static_zip
from .test_auth import OPERATOR, TOKENS, VIEWER, _auth, _write


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    monkeypatch.setenv("STOPTIMES_SOURCES", str(write_agency(tmp_path / "agencies")))
    return {
        "static": write_static_zip(tmp_path / "gtfs.zip"),
        "positions": write_positions(tmp_path / "archive"),
    }


@pytest.fixture
def client(data: dict[str, Path], make_runner: Callable[..., JobRunner]) -> Iterator[TestClient]:
    with TestClient(create_app(runner=make_runner())) as test_client:
        yield test_client


def register(client: TestClient, name: str, location: Path, **fields: Any) -> Any:
    body = {"name": name, "location": str(location), "source": "demo", **fields}
    return client.post("/api/datasets", json=body)


def register_all(client: TestClient, data: dict[str, Path]) -> None:
    assert register(client, "gtfs", data["static"], kind="static").status_code == 201
    assert register(client, "vp", data["positions"]).status_code == 201


def test_register_list_detail_remove(client: TestClient, data: dict[str, Path]) -> None:
    assert client.get("/api/datasets").json() == {"datasets": []}
    resp = register(client, "vp", data["positions"])
    assert resp.status_code == 201, resp.text
    entry = resp.json()
    assert entry["kind"] == "observations" and entry["row_count"] == 9
    assert entry["format"] == "archive_parquet" and entry["observation_kind"] == "vehicle_position"
    assert [d["name"] for d in client.get("/api/datasets").json()["datasets"]] == ["vp"]

    detail = client.get("/api/datasets/vp").json()
    cov = detail["coverage"]
    assert cov["kind"] == "vehicle_position" and cov["rows"] == 9
    assert cov["per_day"] == [{"day": "2026-09-17", "rows": 9}]
    assert cov["trips_seen"] == 1 and cov["gap_count"] == 0 and cov["trips_matched_static"] is None
    assert detail["cached"] is False

    assert client.delete("/api/datasets/vp").status_code == 204
    assert client.get("/api/datasets/vp").status_code == 404
    assert (data["positions"] / "year=2026").exists()  # data files are never deleted


def test_coverage_against_static_and_cache(client: TestClient, data: dict[str, Path]) -> None:
    register_all(client, data)
    first = client.get("/api/datasets/vp", params={"static": "gtfs"}).json()
    assert first["coverage"]["trips_matched_static"] == {"matched": 1, "total": 1, "share": 1.0}
    again = client.get("/api/datasets/vp", params={"static": "gtfs"}).json()
    assert again["cached"] is True and again["computed_at"] == first["computed_at"]
    other = client.get("/api/datasets/vp").json()  # other options: its own entry
    assert other["cached"] is False


def test_cache_follows_the_files(client: TestClient, data: dict[str, Path]) -> None:
    register_all(client, data)
    assert client.get("/api/datasets/vp").json()["cached"] is False
    assert client.get("/api/datasets/vp").json()["cached"] is True
    assert register(client, "vp", data["positions"], overwrite=True).status_code == 201
    assert client.get("/api/datasets/vp").json()["cached"] is False


def test_static_coverage(client: TestClient, data: dict[str, Path]) -> None:
    register_all(client, data)
    cov = client.get("/api/datasets/gtfs").json()["coverage"]
    assert cov["kind"] == "static" and "stop_times" in " ".join(cov["tables"])
    assert cov["rows"] is None and cov["per_day"] == []


def test_arrivals_and_frame_coverage(client: TestClient, tmp_path: Path) -> None:
    import pandas as pd

    path = tmp_path / "arr.parquet"
    pd.DataFrame(
        {"arrival_time": pd.to_datetime(["2026-09-17T08:00Z", "2026-09-18T08:00Z"] * 2)}
    ).to_parquet(path)
    assert register(client, "arr", path, kind="arrivals").status_code == 201
    cov = client.get("/api/datasets/arr").json()["coverage"]
    assert cov["kind"] == "arrivals" and cov["rows"] == 4
    assert cov["per_day"] == [
        {"day": "2026-09-17", "rows": 2},
        {"day": "2026-09-18", "rows": 2},
    ]
    path.unlink()
    assert client.get("/api/datasets/arr").status_code == 409


def test_register_conflicts_and_errors(client: TestClient, data: dict[str, Path]) -> None:
    assert register(client, "vp", data["positions"]).status_code == 201
    assert register(client, "vp", data["positions"]).status_code == 409
    assert register(client, "bad name", data["positions"]).status_code == 422
    assert register(client, "x", data["positions"], kind="nope").status_code == 422
    assert register(client, "x", data["positions"], extra=1).status_code == 422
    assert register(client, "x", data["positions"], format="avl_csv").status_code == 422
    missing = register(client, "gone", data["positions"].parent / "nowhere")
    assert missing.status_code == 422
    assert missing.json()["detail"][0]["loc"] == ["body", "location"]
    assert [d["name"] for d in client.get("/api/datasets").json()["datasets"]] == ["vp"]


@pytest.mark.parametrize("name", ["..", "-x", "a b", "x" * 129])
def test_bad_dataset_names(client: TestClient, name: str) -> None:
    for call in (
        lambda: client.get(f"/api/datasets/{name}"),
        lambda: client.get(f"/api/datasets/{name}/diagnosis"),
        lambda: client.delete(f"/api/datasets/{name}"),
    ):
        assert call().status_code in (404, 422)


def test_unknown_dataset_and_bad_static(client: TestClient, data: dict[str, Path]) -> None:
    assert client.get("/api/datasets/nope").status_code == 404
    assert client.delete("/api/datasets/nope").status_code == 404
    assert client.get("/api/datasets/nope/diagnosis").status_code == 404
    register_all(client, data)
    assert client.get("/api/datasets/vp", params={"static": "vp"}).status_code == 422
    assert client.get("/api/datasets/vp", params={"static": "zzz"}).status_code == 404
    assert client.get("/api/datasets/vp", params={"gap_threshold_s": 0}).status_code == 422


def stored_report(findings: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "job_id": "abc123",
        "generated_at": "2026-11-11T10:00:00+00:00",
        "report": {
            "window": {"from": None, "to": None},
            "static_present": True,
            "vp_present": True,
            "tu_present": False,
            "static_tables": ["stops"],
            "vp_rows": 9,
            "tu_rows": 0,
            "findings": findings,
            "verdict": "usable with caveats",
            "verdict_severity": "degraded",
            "params": {"gap_threshold_s": 300.0},
        },
    }


def finding(fid: str, severity: str) -> dict[str, Any]:
    return {
        "id": fid, "severity": severity, "title": fid, "explanation": "e", "blocks": "b",
        "recommendation": "r", "count": 1, "total": 9, "share": 0.1, "samples": [], "detail": {},
    }  # fmt: skip


def test_diagnosis_none_yet_then_present(client: TestClient, data: dict[str, Path]) -> None:
    register_all(client, data)
    assert client.get("/api/datasets/vp/diagnosis").json() == {"dataset": "vp", "report": None}
    stored = stored_report([finding("a", "info"), finding("b", "blocker"), finding("c", "info")])
    path = diagnosis_dir() / "vp.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(stored))
    report = client.get("/api/datasets/vp/diagnosis").json()["report"]
    assert report["verdict"] == "usable with caveats" and report["job_id"] == "abc123"
    assert [(g["severity"], [f["id"] for f in g["findings"]]) for g in report["groups"]] == [
        ("blocker", ["b"]),
        ("info", ["a", "c"]),
    ]
    path.write_text("{not json")
    assert client.get("/api/datasets/vp/diagnosis").status_code == 500


def test_options(client: TestClient, data: dict[str, Path], studio_env: Path) -> None:
    register_all(client, data)
    options = client.get("/api/data/options").json()
    assert options["sources"] == ["demo"] and options["observations"] == ["vp"]
    assert options["static"] == ["gtfs"] and options["arrivals"] == []
    assert "archive_parquet" in options["formats"]
    assert options["data_dir"] == str(studio_env / "studio" / "data")
    assert options["spool_dir"] is False


def test_register_only_edits_the_catalog(
    client: TestClient, data: dict[str, Path], studio_env: Path
) -> None:
    register_all(client, data)
    assert Catalog().get("vp") is not None
    client.delete("/api/datasets/vp")
    assert Catalog().get("vp") is None and Catalog().get("gtfs") is not None


@pytest.fixture
def token_client(
    tmp_path: Path,
    data: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    make_runner: Callable[..., JobRunner],
) -> Iterator[TestClient]:
    monkeypatch.setenv("STUDIO_TOKENS_FILE", str(_write(tmp_path / "tokens", TOKENS)))
    runner = make_runner()
    with TestClient(create_app(settings=get_settings(), runner=runner)) as test_client:
        yield test_client
    for rec in runner.store.list():
        if rec.state not in TERMINAL_STATES and rec.pid is not None:
            os.killpg(rec.pid, 9)


def test_role_matrix(token_client: TestClient, data: dict[str, Path]) -> None:
    viewer, operator = _auth(VIEWER), _auth(OPERATOR)
    body = {"name": "vp", "location": str(data["positions"]), "source": "demo"}
    assert token_client.post("/api/datasets", json=body).status_code == 401
    assert token_client.post("/api/datasets", json=body, headers=viewer).status_code == 403
    assert token_client.delete("/api/datasets/vp", headers=viewer).status_code == 403
    assert token_client.post("/api/datasets", json=body, headers=operator).status_code == 201
    reads = [
        "/api/datasets", "/api/datasets/vp", "/api/datasets/vp/diagnosis", "/api/data/options",
        "/api/recorders",
    ]  # fmt: skip
    for path in reads:
        assert token_client.get(path).status_code == 401, path
        assert token_client.get(path, headers=viewer).status_code == 200, path
    assert token_client.delete("/api/datasets/vp", headers=operator).status_code == 204
