"""The phase 4 gate: a new source goes from registered to a trained model without the CLI.

register -> data.arrivals -> data.frame -> a saved experiment naming the frame -> plan ->
train.run, every step through the API, real CLI subprocesses, everything in tmp dirs.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from stoptimes.core.catalog.store import Catalog
from stoptimes.studio.app import create_app
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.schemas import TERMINAL_STATES

from .data_fixtures import write_agency, write_positions, write_static_zip
from .test_experiments_api import experiment


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_runner: Callable[..., JobRunner]
) -> Iterator[TestClient]:
    monkeypatch.setenv("STOPTIMES_SOURCES", str(write_agency(tmp_path / "agencies")))
    monkeypatch.setenv("STOPTIMES_REGISTRY", str(tmp_path / "registry"))
    with TestClient(create_app(runner=make_runner())) as test_client:
        yield test_client


def run_job(client: TestClient, kind: str, config: dict[str, Any], timeout: float = 120) -> Any:
    resp = client.post("/api/jobs", json={"kind": kind, "config": config})
    assert resp.status_code in (200, 201, 202), resp.text
    job_id = resp.json()["id"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in {s.value for s in TERMINAL_STATES}:
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} timed out")


def register(client: TestClient, name: str, location: Path, **fields: Any) -> None:
    body = {"name": name, "location": str(location), "source": "demo", **fields}
    assert client.post("/api/datasets", json=body).status_code == 201


def test_registered_to_frame_to_experiment(client: TestClient, tmp_path: Path) -> None:
    register(client, "gtfs", write_static_zip(tmp_path / "gtfs.zip"), kind="static")
    register(client, "vp", write_positions(tmp_path / "archive"))

    arrivals = run_job(
        client, "data.arrivals",
        {"observations": "vp", "static": "gtfs", "source": "demo", "name": "arr"},
    )  # fmt: skip
    assert arrivals["state"] == "succeeded", arrivals["error"]
    assert arrivals["result"]["arrivals"] == 3 and arrivals["result"]["registered"] == "arr"
    assert Catalog().get("arr").kind.value == "arrivals"  # type: ignore[union-attr]

    frame = run_job(
        client, "data.frame",
        {"observations": "vp", "static": "gtfs", "source": "demo", "name": "frm",
         "arrivals": "arr"},
    )  # fmt: skip
    assert frame["state"] == "succeeded", frame["error"]
    assert frame["result"]["rows"] > 0
    entry = Catalog().get("frm")
    assert entry is not None and entry.kind.value == "frame"
    assert Path(entry.location).is_file() and Path(entry.location).parent.name == "data"
    cov = client.get("/api/datasets/frm").json()["coverage"]
    assert cov["kind"] == "frame" and cov["rows"] == frame["result"]["rows"]

    diag = run_job(client, "data.diagnose", {"dataset": "vp", "static": "gtfs"})
    assert diag["state"] == "succeeded", diag["error"]
    report = client.get("/api/datasets/vp/diagnosis").json()["report"]
    assert report["job_id"] == diag["id"] and report["vp_rows"] == 9

    body = experiment("chain", data={"datasets": ["frm"]})
    assert client.put("/api/experiments/chain", json={"experiment": body}).status_code == 200
    plan = client.get("/api/experiments/chain/plan").json()
    assert plan["datasets"] == [{"name": "frm", "found": True, "where": "catalog"}]
    assert plan["can_run"] is True, plan["reason"]


def test_train_run_on_the_built_frame(client: TestClient, tmp_path: Path) -> None:
    """The built frame is found by name in the catalog and trains: registered to a model."""
    register(client, "gtfs", write_static_zip(tmp_path / "gtfs.zip"), kind="static")
    register(client, "vp", write_positions(tmp_path / "archive", days=40))
    config = {"observations": "vp", "static": "gtfs", "source": "demo"}
    assert run_job(client, "data.arrivals", {**config, "name": "arr"})["state"] == "succeeded"
    frame = {**config, "name": "frm", "arrivals": "arr"}
    assert run_job(client, "data.frame", frame)["state"] == "succeeded"
    features = ["shape_distance_to_stop", "stops_ahead", "vp_lat", "vp_lon", "time_of_day_bin"]
    body = experiment("chain", data={"datasets": ["frm"]}, features=features)
    assert client.put("/api/experiments/chain", json={"experiment": body}).status_code == 200
    job = run_job(client, "train.run", {"experiment": "chain"})
    assert job["state"] == "succeeded", job["error"]
    assert job["result"]["artifact_id"] == "chain" and job["result"]["family"] == "xgboost"
    assert (tmp_path / "registry" / "chain").exists()
