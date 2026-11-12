"""The Models area: list, card, pins, promote and rollback (docs/UI_DESIGN.md §4, phase 2 gate).

Everything runs against temporary directories: `STOPTIMES_REGISTRY` and `STOPTIMES_SOURCES`
point into `tmp_path`; the repo's examples/ and artifacts/ are only ever read (to copy a profile).
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from stoptimes.core.contracts.artifact import (
    ArtifactMetadata,
    HorizonScore,
    ModelScope,
    Provenance,
    ScopeLevel,
    write_metadata,
)
from stoptimes.studio.app import create_app
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.models_service import ModelsService
from typer.testing import CliRunner

REPO_PROFILE = Path(__file__).resolve().parents[3] / "examples" / "agencies" / "mbta.yaml"


def make_artifact(
    root: Path,
    artifact_id: str,
    *,
    family: str = "fake",
    route: str | None = None,
    mae: float = 60.0,
) -> None:
    """An artifact made with the real contract helpers (as packages/cli tests do)."""
    scope = (
        ModelScope(level=ScopeLevel.ROUTE, source_id="mbta", route_ids=[route])
        if route
        else ModelScope(source_id="mbta")
    )
    meta = ArtifactMetadata(
        artifact_id=artifact_id,
        family=family,
        scope=scope,
        features=["hour", "dow"],
        provenance=Provenance(created_at=datetime(2026, 11, 1, tzinfo=UTC)),
        metrics={"test_mae_seconds": mae},
        scores_by_horizon=[HorizonScore(horizon_min_s=0, horizon_max_s=300, n=10, mae_s=30.0)],
    )
    write_metadata(meta, root / artifact_id)
    (root / artifact_id / meta.model_filename).write_bytes(b"stub")
    (root / artifact_id / "card.md").write_text(f"# {artifact_id}\n")


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "registry"
    make_artifact(root, "m1")
    make_artifact(root, "m2", family="xgb", mae=40.0)
    make_artifact(root, "r1", route="1")
    (root / "broken").mkdir()
    (root / "broken" / "artifact.json").write_text("{not json")
    monkeypatch.setenv("STOPTIMES_REGISTRY", str(root))
    return root


def _agencies(directory: Path) -> Path:
    directory.mkdir(parents=True)
    shutil.copy(REPO_PROFILE, directory / "mbta.yaml")
    (directory / "other.yaml").write_text("name: other\n")
    return directory


@pytest.fixture
def agencies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = _agencies(tmp_path / "agencies-api")
    monkeypatch.setenv("STOPTIMES_SOURCES", str(directory))
    return directory


@pytest.fixture
def client(
    registry: Path, agencies: Path, make_runner: Callable[..., JobRunner]
) -> Iterator[TestClient]:
    with TestClient(create_app(runner=make_runner())) as test_client:
        yield test_client


def _promote(client: TestClient, artifact_id: str, pin: str = "global", **extra: Any) -> Any:
    body = {"source": "mbta", "pin": pin, "confirm": artifact_id, **extra}
    return client.post(f"/api/models/{artifact_id}/promote", json=body)


def _rollback(client: TestClient, pin: str = "global") -> Any:
    return client.post("/api/pins/rollback", json={"source": "mbta", "pin": pin, "confirm": pin})


# -- reads ------------------------------------------------------------------------------------


def test_list_models(client: TestClient, registry: Path) -> None:
    body = client.get("/api/models").json()
    assert body["registry"] == {
        "uri": str(registry),
        "kind": "directory",
        "can_promote": True,
        "reason": None,
    }
    assert [m["artifact_id"] for m in body["models"]] == ["m1", "m2", "r1"]
    assert len(body["skipped"]) == 1 and body["skipped"][0].startswith("broken: ")
    m1 = body["models"][0]
    assert (m1["family"], m1["scope"], m1["source_id"], m1["metric"]) == (
        "fake",
        "global",
        "mbta",
        60.0,
    )
    assert m1["pinned_as"] == []
    assert [m["artifact_id"] for m in client.get("/api/models?family=xgb").json()["models"]] == [
        "m2"
    ]
    assert [m["artifact_id"] for m in client.get("/api/models?route=1").json()["models"]] == ["r1"]
    assert client.get("/api/models?source=bucr").json()["models"] == []


def test_listing_is_cached_for_a_while(client: TestClient, registry: Path) -> None:
    assert len(client.get("/api/models").json()["models"]) == 3
    make_artifact(registry, "m3")
    assert len(client.get("/api/models").json()["models"]) == 3  # cached
    assert len(client.get("/api/models?refresh=true").json()["models"]) == 4


def test_model_detail(client: TestClient, registry: Path) -> None:
    detail = client.get("/api/models/m1").json()
    assert detail["summary"]["artifact_id"] == "m1"
    assert detail["features"] == ["hour", "dow"]
    assert detail["card"] == "# m1\n"
    assert detail["location"] == str(registry / "m1")
    assert detail["registry"]["kind"] == "directory"
    assert detail["registry"]["can_promote"] is True
    assert detail["scores_by_horizon"][0]["mae_s"] == 30.0
    assert client.get("/api/models/nope").status_code == 404
    assert client.get("/api/models/..%2Fetc").status_code in (404, 422)
    assert client.get("/api/models/-x").status_code == 422


def test_pins_and_pinned_as(client: TestClient) -> None:
    empty = client.get("/api/pins").json()
    assert empty == {"sources": ["mbta", "other"], "pins": []}
    assert client.get("/api/pins?source=nope").status_code == 404
    assert _promote(client, "m1").status_code == 200
    assert _promote(client, "m2").status_code == 200
    pins = client.get("/api/pins?source=mbta").json()["pins"]
    assert pins == [
        {
            "source": "mbta",
            "pin": "global",
            "artifact_id": "m2",
            "promotions": 2,
            "can_rollback": True,
            "previous_artifact_id": "m1",
            "artifact_exists": True,
        }
    ]
    models = {m["artifact_id"]: m for m in client.get("/api/models").json()["models"]}
    assert models["m2"]["pinned_as"] == [{"source": "mbta", "pin": "global"}]
    assert models["m1"]["pinned_as"] == []


# -- mutations: the phase-2 gate --------------------------------------------------------------


def _strip_times(history_path: Path) -> dict[str, Any]:
    data = json.loads(history_path.read_text())
    return {pin: [e["artifact_id"] for e in entries] for pin, entries in data["pins"].items()}


def _cli(args: list[str]) -> Any:
    from stoptimes.cli.main import app as cli_app

    result = CliRunner().invoke(cli_app, args)
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_promote_and_rollback_match_the_cli(
    client: TestClient, registry: Path, agencies: Path, tmp_path: Path
) -> None:
    by_hand = _agencies(tmp_path / "agencies-cli")
    common = [
        "--source",
        "mbta",
        "--registry",
        str(registry),
        "--sources-dir",
        str(by_hand),
        "--json",
    ]
    steps: list[tuple[str, str, str | None]] = [
        ("promote", "global", "m1"),
        ("promote", "global", "m2"),
        ("promote", "route:1", "r1"),
        ("rollback", "global", None),
        ("promote", "global", "m2"),
    ]
    for verb, pin, artifact_id in steps:
        if verb == "promote":
            assert artifact_id is not None
            response = _promote(client, artifact_id, pin)
            cli = _cli(["models", "promote", artifact_id, "--as", pin, *common])
        else:
            response = _rollback(client, pin)
            cli = _cli(["models", "rollback", "--as", pin, *common])
        assert response.status_code == 200, response.text
        api = response.json()
        api.pop("warning", None)
        for key in ("profile_path", "history_path"):
            assert Path(api.pop(key)).name == Path(cli.pop(key)).name
        assert api == cli

    profile = (agencies / "mbta.yaml").read_bytes()
    assert profile == (by_hand / "mbta.yaml").read_bytes()
    assert b"m2" in profile
    history = _strip_times(agencies / "mbta.promotions.json")
    assert history == _strip_times(by_hand / "mbta.promotions.json")
    assert history == {"global": ["m1", "m2"], "route:1": ["r1"]}
    pins = {p["pin"]: p for p in client.get("/api/pins", params={"source": "mbta"}).json()["pins"]}
    assert pins["global"]["previous_artifact_id"] == "m1"  # what a rollback would restore
    assert pins["global"]["can_rollback"] is True
    assert pins["route:1"]["previous_artifact_id"] is None


def test_rollback_reports_a_missing_artifact(client: TestClient, registry: Path) -> None:
    make_artifact(registry, "gone")
    assert _promote(client, "gone").status_code == 200
    assert _promote(client, "m1").status_code == 200
    shutil.rmtree(registry / "gone")
    response = _rollback(client)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["restored_artifact_id"] == "gone"
    assert body["warning"].startswith("restored pin 'global' -> 'gone', which no longer exists")
    pin = client.get("/api/pins?source=mbta").json()["pins"][0]
    assert (pin["artifact_id"], pin["artifact_exists"], pin["can_rollback"]) == (
        "gone",
        False,
        False,
    )


def test_mutation_errors(client: TestClient, agencies: Path) -> None:
    mismatch = _promote(client, "m1", confirm="m2")
    assert mismatch.status_code == 422
    bad_pin = client.post(
        "/api/pins/rollback", json={"source": "mbta", "pin": "global", "confirm": "x"}
    )
    assert bad_pin.status_code == 422
    missing = _promote(client, "nope")
    assert missing.status_code == 404
    assert missing.json()["detail"].startswith("artifact 'nope' not found")
    no_profile = _promote(client, "m1", source="ghost")
    assert no_profile.status_code == 404
    assert "agency profile not found" in no_profile.json()["detail"]
    nothing = _rollback(client)
    assert nothing.status_code == 409
    assert "nothing to roll back to" in nothing.json()["detail"]
    assert not (agencies / "mbta.promotions.json").exists()


# -- an MLflow registry (faked; never contacts a network) -------------------------------------


class FakeMlflowRegistry:
    uri = "mlflow+https://alice:secret@mlflow.invalid"

    def __init__(self, metas: list[ArtifactMetadata], fail: bool = False) -> None:
        self.metas, self.fail, self.calls = metas, fail, 0

    def list(self, *, strict: bool = False, on_skip: Any = None) -> list[ArtifactMetadata]:
        self.calls += 1
        if self.fail:
            raise ConnectionError("connection refused")
        return list(self.metas)

    def get(self, artifact_id: str) -> ArtifactMetadata | None:
        return next((m for m in self.metas if m.artifact_id == artifact_id), None)

    def card(self, artifact_id: str) -> str | None:
        return None

    def describe(self, artifact_id: str) -> str:
        return f"stoptimes-mbta/{artifact_id}"


def _mlflow_client(fake: FakeMlflowRegistry, make_runner: Callable[..., JobRunner]) -> TestClient:
    service = ModelsService(registry_factory=lambda: fake)  # type: ignore[arg-type,return-value]
    return TestClient(create_app(runner=make_runner(), models_service=service))


def test_mlflow_registry_cannot_promote(
    registry: Path, agencies: Path, make_runner: Callable[..., JobRunner]
) -> None:
    from stoptimes.core.contracts.artifact import read_metadata

    fake = FakeMlflowRegistry([read_metadata(registry / "m1")])
    with _mlflow_client(fake, make_runner) as client:
        body = client.get("/api/models").json()
        assert body["registry"]["kind"] == "mlflow"
        assert body["registry"]["uri"] == "mlflow+https://mlflow.invalid"  # no credentials
        assert body["registry"]["can_promote"] is False and body["registry"]["reason"]
        client.get("/api/models")
        assert fake.calls == 1  # cached
        assert client.get("/api/models/m1").json()["location"] == "stoptimes-mbta/m1"
        refused = _promote(client, "m1")
        assert refused.status_code == 409
        assert "MLflow registry" in refused.json()["detail"]
        assert _rollback(client).status_code == 409
    assert not (agencies / "mbta.promotions.json").exists()


def test_unreachable_registry_is_a_502(make_runner: Callable[..., JobRunner]) -> None:
    with _mlflow_client(FakeMlflowRegistry([], fail=True), make_runner) as client:
        response = client.get("/api/models")
    assert response.status_code == 502
    assert "could not be read" in response.json()["detail"]


def test_model_curve(client: TestClient, registry: Path) -> None:
    curve = {
        "version": 1, "metric": "mae", "unit": "seconds", "n_estimators": 50,
        "rounds": [1, 2, 3], "train": [9.0, 8.0, 7.5], "val": [10.0, 9.0, 9.2],
        "best_round": 2, "stopped_early": True, "n_rounds": 3,
    }  # fmt: skip
    (registry / "m1" / "training_curve.json").write_text(json.dumps(curve))
    body = client.get("/api/models/m1/curve").json()["curve"]
    assert body["rounds"] == [1, 2, 3] and body["best_round"] == 2 and body["complete"] is True
    assert client.get("/api/models/m2/curve").json() == {"curve": None}  # no curve saved
    (registry / "r1" / "training_curve.json").write_text("{broken")
    assert client.get("/api/models/r1/curve").json() == {"curve": None}
    assert client.get("/api/models/nope/curve").status_code == 404
