# ruff: noqa: F811
"""A live frame holds only the live features: refused up front, listed for the picker."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from stoptimes.core.catalog.models import DatasetEntry, DatasetKind
from stoptimes.core.catalog.store import Catalog
from stoptimes.core.features.live import LIVE_FEATURES
from stoptimes.core.registry import FilesystemRegistry
from stoptimes.studio.jobs.registry import BuildContext, JobConfigError
from stoptimes.studio.jobs.train_run import build_train_run

from .test_experiments_api import client, experiment, put, registry  # noqa: F401


def _register(
    tmp_path: Path, name: str, *, live: bool, kind: DatasetKind = DatasetKind.FRAME
) -> None:
    frame = tmp_path / f"{name}.parquet"
    frame.write_bytes(b"")
    if live:
        (tmp_path / f"{name}.assets").mkdir()
        (tmp_path / f"{name}.assets" / "live.json").write_text("{}")
    Catalog().add(
        DatasetEntry(name=name, kind=kind, location=str(frame), added_at=datetime.now(UTC))
    )


def _live_experiment(features: list[str]) -> dict:
    return experiment("live1", data={"datasets": ["mbta-r1-live"]}, features=features)


def test_plan_refuses_features_a_live_frame_lacks(client: TestClient, tmp_path: Path) -> None:
    _register(tmp_path, "mbta-r1-live", live=True)
    bad = ["delay_now", "vp_lat", "trip_id"]
    # Saving a draft is allowed; checking the plan is where it is refused.
    put(client, "live1", _live_experiment(bad)).raise_for_status()
    response = client.get("/api/experiments/live1/plan")
    assert response.status_code == 422
    (item,) = response.json()["detail"]
    assert item["loc"] == ["features"]
    assert "not available in live frame mbta-r1-live: vp_lat, trip_id" in item["msg"]
    assert "delay_now," not in item["msg"].split(";")[0]
    assert "a live frame has: " in item["msg"]


def test_plan_accepts_live_and_empty_features(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    from stoptimes.studio import models_cli

    _register(tmp_path, "mbta-r1-live", live=True)

    async def fake(argv, timeout=0):  # noqa: ANN001, ANN202
        class Out:
            stdout = '{"name": "live1"}'

        return Out()

    monkeypatch.setattr(models_cli, "run_cli", fake)
    names = [f for f in LIVE_FEATURES[:2] if f in {x.name for x in _all_registered()}] or []
    for features in (names, []):
        put(client, "live1", _live_experiment(features)).raise_for_status()
        assert client.get("/api/experiments/live1/plan").status_code == 200


def _all_registered():  # noqa: ANN202
    from stoptimes.core.features import registry as feature_registry

    return feature_registry.list_features()


def test_other_frames_are_not_checked(client: TestClient, tmp_path: Path) -> None:
    _register(tmp_path, "plain", live=False)
    exp = experiment("plain1", data={"datasets": ["plain"]})
    from stoptimes.studio import train_datasets

    train_datasets.check_features(exp)  # no error: not a live frame


def test_run_job_refuses_bad_features(tmp_path: Path) -> None:
    from stoptimes.studio.experiments import put_experiment

    _register(tmp_path, "mbta-r1-live", live=True)
    directory = tmp_path / "experiments"
    put_experiment("live1", _live_experiment(["vp_lat"]), directory)
    ctx = BuildContext(
        job_dir=tmp_path / "job",
        experiments_dir=directory,
        registry_factory=lambda: FilesystemRegistry(tmp_path / "reg"),
    )
    with pytest.raises(JobConfigError) as info:
        build_train_run({"experiment": "live1"}, ctx)
    assert info.value.detail[0]["loc"] == ["features"]


def test_datasets_endpoint_lists_frames_with_live_features(
    client: TestClient,
    tmp_path: Path,
) -> None:
    _register(tmp_path, "mbta-r1-live", live=True)
    _register(tmp_path, "plain", live=False)
    _register(tmp_path, "arr", live=False, kind=DatasetKind.ARRIVALS)
    rows = {d["name"]: d for d in client.get("/api/train/datasets").json()["datasets"]}
    assert set(rows) == {"mbta-r1-live", "plain"}
    assert rows["mbta-r1-live"]["live"] is True
    assert rows["mbta-r1-live"]["features"] == list(LIVE_FEATURES)
    assert rows["plain"]["live"] is False and rows["plain"]["features"] is None
