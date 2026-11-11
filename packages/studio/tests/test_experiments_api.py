"""The Train area's API: saved experiments, plan, options (docs/UI_DESIGN.md §4, phase 3).

Everything lives in `tmp_path` (`STOPTIMES_HOME`, `STOPTIMES_REGISTRY`); no data is loaded and no
model is trained. The plan runs the real `train run --dry-run`, which touches no data.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from stoptimes.core.contracts.experiment import load_experiment
from stoptimes.core.features import registry as feature_registry
from stoptimes.studio import models_cli, train_service
from stoptimes.studio.app import create_app
from stoptimes.studio.config import get_settings
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.schemas import TERMINAL_STATES

from .test_auth import OPERATOR, TOKENS, VIEWER, _auth, _write
from .test_models_api import make_artifact


def experiment(name: str = "exp1", **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "name": name,
        "data": {"datasets": ["frame1"]},
        "model": {"family": "xgboost", "params": {"max_depth": 4}},
        "features": [feature_registry.list_features()[0].name],
        "split": {"kind": "time", "train_fraction": 0.8, "test_fraction": 0.2},
    }
    return {**body, **overrides}


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "registry"
    make_artifact(root, "taken")
    monkeypatch.setenv("STOPTIMES_REGISTRY", str(root))
    return root


@pytest.fixture
def client(registry: Path, make_runner: Callable[..., JobRunner]) -> Iterator[TestClient]:
    with TestClient(create_app(runner=make_runner())) as test_client:
        yield test_client


def put(client: TestClient, name: str, body: dict[str, Any], **kw: Any) -> Any:
    return client.put(f"/api/experiments/{name}", json={"experiment": body}, **kw)


# -- the store --------------------------------------------------------------------------------


def test_round_trip(client: TestClient, studio_env: Path) -> None:
    assert client.get("/api/experiments").json() == {"experiments": []}
    saved = put(client, "exp1", experiment())
    assert saved.status_code == 200, saved.text
    doc = saved.json()
    assert doc["name"] == "exp1" and doc["experiment"]["model"]["family"] == "xgboost"
    path = studio_env / "experiments" / "exp1.yaml"
    assert doc["yaml"] == path.read_text()
    assert load_experiment(path).name == "exp1"  # what `stoptimes train run` reads
    assert client.get("/api/experiments/exp1").json() == doc
    assert not [p for p in path.parent.iterdir() if p.name != "exp1.yaml"]  # no temp left over

    summary = client.get("/api/experiments").json()["experiments"][0]
    assert summary["name"] == "exp1" and summary["family"] == "xgboost"
    assert summary["datasets"] == ["frame1"] and summary["n_features"] == 1
    assert summary["split_kind"] == "time" and summary["valid"] is True

    assert client.delete("/api/experiments/exp1").status_code == 204
    assert client.get("/api/experiments/exp1").status_code == 404
    assert client.delete("/api/experiments/exp1").status_code == 404


def test_list_is_newest_first_and_flags_broken_files(client: TestClient, studio_env: Path) -> None:
    for name in ("old", "new"):
        assert put(client, name, experiment(name)).status_code == 200
    directory = studio_env / "experiments"
    os.utime(directory / "old.yaml", (1_000_000, 1_000_000))
    (directory / "broken.yaml").write_text("name: broken\ndata: {}\n")
    (directory / "notes.txt").write_text("ignored")
    (directory / "-bad.yaml").write_text("ignored: name does not match the pattern")
    rows = client.get("/api/experiments").json()["experiments"]
    assert [r["name"] for r in rows if r["name"] != "broken"] == ["new", "old"]
    broken = next(r for r in rows if r["name"] == "broken")
    assert broken["valid"] is False and broken["problem"]
    assert "-bad" not in [r["name"] for r in rows]
    assert client.get("/api/experiments/broken").status_code == 409


def test_overwrite_replaces(client: TestClient) -> None:
    put(client, "exp1", experiment())
    again = put(client, "exp1", experiment(seed=7))
    assert again.json()["experiment"]["seed"] == 7


# -- 422 shapes -------------------------------------------------------------------------------


def _detail(response: Any) -> list[dict[str, Any]]:
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert all(set(d) == {"loc", "msg", "type"} for d in detail)
    return detail


def test_contract_errors_have_relative_locs(client: TestClient) -> None:
    body = experiment(split={"kind": "kfold"})
    detail = _detail(put(client, "exp1", body))
    assert any(d["loc"][:1] == ["split"] and "n_folds" in d["msg"] for d in detail)
    detail = _detail(put(client, "exp1", {**experiment(), "bogus": 1}))
    assert detail[0]["loc"] == ["bogus"]
    detail = _detail(put(client, "exp1", {"name": "exp1"}))
    assert {tuple(d["loc"]) for d in detail} >= {("data",), ("model",), ("split",)}


def test_unknown_feature(client: TestClient) -> None:
    body = experiment(features=["hour_of_day", "nope_feature"])
    detail = _detail(put(client, "exp1", body))
    assert {
        "loc": ["features", 1],
        "msg": "unknown feature 'nope_feature'",
        "type": "value_error",
    } in detail


def test_name_must_match_the_path(client: TestClient, studio_env: Path) -> None:
    detail = _detail(put(client, "exp1", experiment("other")))
    assert detail[0]["loc"] == ["name"]
    assert not (studio_env / "experiments").exists()


@pytest.mark.parametrize("name", ["..", "-x", ".hidden", "a b", "a%20b", "x" * 129])
def test_bad_names_are_422_and_write_nothing(
    client: TestClient, studio_env: Path, name: str
) -> None:
    for call in (
        lambda: put(client, name, experiment(name)),
        lambda: client.get(f"/api/experiments/{name}"),
        lambda: client.delete(f"/api/experiments/{name}"),
        lambda: client.get(f"/api/experiments/{name}/plan"),
    ):
        assert call().status_code in (404, 422)
    assert not (studio_env / "experiments").exists()
    assert not (studio_env.parent / "evil.yaml").exists()


def test_slashes_never_reach_the_store(client: TestClient, studio_env: Path) -> None:
    assert put(client, "../evil", experiment("../evil")).status_code in (404, 405, 422)
    assert put(client, "a%2Fb", experiment("a/b")).status_code in (404, 405, 422)
    assert not (studio_env / "evil.yaml").exists()


# -- plan -------------------------------------------------------------------------------------


def test_plan(client: TestClient, registry: Path) -> None:
    put(client, "exp1", experiment())
    body = client.get("/api/experiments/exp1/plan").json()
    assert body["plan"]["name"] == "exp1" and body["plan"]["model"]["family"] == "xgboost"
    assert body["artifact_id"] == "exp1" and body["artifact_exists"] is False
    assert body["registry"]["kind"] == "directory" and body["registry"]["uri"] == str(registry)
    assert body["can_run"] is True and body["reason"] is None
    assert body["datasets"] == [{"name": "frame1", "found": False, "where": None}]


def test_plan_sees_an_existing_artifact_and_sanitizes(client: TestClient) -> None:
    put(client, "taken", experiment("taken"))
    assert client.get("/api/experiments/taken/plan").json()["artifact_exists"] is True
    assert train_service.artifact_id_for("a b/c") == "a-b-c"
    assert train_service.artifact_id_for("..x") == "x"
    assert train_service.artifact_id_for("___") == "experiment"


def test_artifact_id_rule_mirrors_train() -> None:
    from stoptimes.train.experiment import _sanitize_artifact_id

    for name in ("ok-1", "a b", "..x", "___", "-a", "é", "=a=", "a/b/c"):
        assert train_service.artifact_id_for(name) == _sanitize_artifact_id(name)


def test_plan_finds_catalog_datasets(client: TestClient, tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from stoptimes.core.catalog.models import DatasetEntry, DatasetKind
    from stoptimes.core.catalog.store import Catalog

    Catalog().add(
        DatasetEntry(
            name="frame1",
            kind=DatasetKind.ARRIVALS,
            location=str(tmp_path / "frame1.parquet"),
            added_at=datetime.now(UTC),
        )
    )
    put(client, "exp1", experiment())
    check = client.get("/api/experiments/exp1/plan").json()["datasets"][0]
    assert check == {"name": "frame1", "found": True, "where": "catalog"}


def test_plan_unknown_experiment_is_404(client: TestClient) -> None:
    assert client.get("/api/experiments/nope/plan").status_code == 404


def test_plan_cli_failures(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    put(client, "exp1", experiment())

    async def timeout(argv: list[str], timeout: float = 0) -> Any:
        raise models_cli.CliError(504, "the CLI did not finish within 60 s")

    monkeypatch.setattr(models_cli, "run_cli", timeout)
    response = client.get("/api/experiments/exp1/plan")
    assert response.status_code == 504

    async def garbage(argv: list[str], timeout: float = 0) -> Any:
        return models_cli.CliOutcome("not json", "")

    monkeypatch.setattr(models_cli, "run_cli", garbage)
    assert client.get("/api/experiments/exp1/plan").status_code == 502


def test_plan_with_an_mlflow_registry_cannot_run(
    registry: Path, make_runner: Callable[..., JobRunner]
) -> None:
    from stoptimes.studio.models_service import ModelsService  # noqa: F401

    class FakeMlflow:
        uri = "mlflow+https://user:secret@ml.example.test"

        def exists(self, artifact_id: str) -> bool:
            return False

    service = train_service.TrainService(registry_factory=lambda: FakeMlflow())  # type: ignore[arg-type,return-value]
    app = create_app(runner=make_runner(), train_service=service)
    with TestClient(app) as client:
        put(client, "exp1", experiment())
        body = client.get("/api/experiments/exp1/plan").json()
        assert body["can_run"] is False and "directory registry" in body["reason"]
        assert "secret" not in client.get("/api/experiments/exp1/plan").text


# -- options ----------------------------------------------------------------------------------


def test_options(client: TestClient, registry: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = client.get("/api/train/options").json()
    assert body["available"] is True and body["can_run"] is True and body["tracking"] is False
    assert body["registry"]["kind"] == "directory"
    assert {"time", "trip", "kfold"} == set(body["split_kinds"])
    assert body["default_baselines"] == ["schedule", "constant_speed"]
    assert {f["name"] for f in body["families"]} >= {"xgboost"}
    xgb = next(f for f in body["families"] if f["name"] == "xgboost")
    assert any(p["name"] == "max_depth" for p in xgb["params"])
    assert body["features"] and body["targets"] and body["baselines"]
    monkeypatch.setenv("STOPTIMES_TRACKING", "https://tracking.example.test")
    assert client.get("/api/train/options").json()["tracking"] is True


def test_options_without_train(
    registry: Path, make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train_service, "_load_options", _unavailable)
    with TestClient(create_app(runner=make_runner())) as client:
        body = client.get("/api/train/options").json()
    assert body["available"] is False and body["can_run"] is False and body["families"] == []
    assert body["reason"]


def _unavailable() -> Any:
    from stoptimes.studio.schemas import RegistryInfo, TrainOptions

    info = RegistryInfo(uri="", kind="directory", can_promote=False)
    return TrainOptions(available=False, reason="not installed", registry=info, can_run=False)


# -- roles ------------------------------------------------------------------------------------


@pytest.fixture
def token_client(
    tmp_path: Path,
    registry: Path,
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


def test_viewer_operator_matrix(token_client: TestClient) -> None:
    viewer, operator = _auth(VIEWER), _auth(OPERATOR)
    body = {"experiment": experiment()}
    assert token_client.put("/api/experiments/exp1", json=body).status_code == 401
    assert token_client.put("/api/experiments/exp1", json=body, headers=viewer).status_code == 403
    assert token_client.delete("/api/experiments/exp1", headers=viewer).status_code == 403
    assert token_client.put("/api/experiments/exp1", json=body, headers=operator).status_code == 200
    for path in ("/api/experiments", "/api/experiments/exp1", "/api/experiments/exp1/plan",
                 "/api/train/options"):  # fmt: skip
        assert token_client.get(path).status_code == 401
        assert token_client.get(path, headers=viewer).status_code == 200, path
    assert token_client.delete("/api/experiments/exp1", headers=operator).status_code == 204
