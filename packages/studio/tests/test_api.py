"""The studio app over HTTP and WebSocket, with the fake-command registry."""

from __future__ import annotations

import json
import os
import signal
import time
from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient
from stoptimes.studio.app import create_app
from stoptimes.studio.config import StudioSettings
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.schemas import TERMINAL_STATES, Job

from .conftest import HEAVY_KIND


@pytest.fixture
def client(settings: StudioSettings, make_runner: Callable[..., JobRunner]) -> Iterator[TestClient]:
    runner = make_runner()
    with TestClient(create_app(settings=settings, runner=runner)) as test_client:
        yield test_client
    for rec in runner.store.list():  # leave no job processes behind
        if rec.state not in TERMINAL_STATES and rec.pid is not None:
            os.killpg(rec.pid, signal.SIGKILL)


def _post(client: TestClient, **config: object) -> Job:
    response = client.post("/api/jobs", json={"kind": HEAVY_KIND.value, "config": config})
    assert response.status_code == 201, response.text
    return Job.model_validate(response.json())


def _wait(client: TestClient, job_id: str, timeout: float = 20) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = Job.model_validate(client.get(f"/api/jobs/{job_id}").json())
        if job.state in TERMINAL_STATES:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish")


def test_val_routes_are_still_there(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok"}
    paths = {getattr(r, "path", None) for r in client.app.routes}
    assert {"/api/runs", "/api/sources", "/api/predictors", "/api/runs/{run_id}"} <= paths
    assert client.get("/api/runs").status_code == 200


def test_create_list_get_job(client: TestClient) -> None:
    job = _post(client, lines=2)
    assert job.argv[-1] == json.dumps({"lines": 2})
    assert job.started_by == "local"
    done = _wait(client, job.id)
    assert done.state == "succeeded"
    assert done.log_bytes == len("line 0\nline 1\n")

    second = _post(client, lines=1, exit=1)
    _wait(client, second.id)
    listed = client.get("/api/jobs").json()["jobs"]
    assert [j["id"] for j in listed] == [second.id, job.id]  # newest first
    failed = client.get("/api/jobs", params={"state": "failed"}).json()["jobs"]
    assert [j["id"] for j in failed] == [second.id]
    assert client.get("/api/jobs", params={"kind": "train.run"}).json() == {"jobs": []}
    assert len(client.get("/api/jobs", params={"limit": 1}).json()["jobs"]) == 1


def test_errors(client: TestClient) -> None:
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.post("/api/jobs/nope/cancel").status_code == 404
    assert client.get("/api/jobs/nope/log").status_code == 404
    unavailable = client.post("/api/jobs", json={"kind": "val.walk_forward", "config": {}})
    assert unavailable.status_code == 422
    assert "not available yet" in unavailable.json()["detail"]
    bad_kind = client.post("/api/jobs", json={"kind": "rm -rf", "config": {}})
    assert bad_kind.status_code == 422
    argv = client.post("/api/jobs", json={"kind": "val.figures", "argv": ["sh"]})
    assert argv.status_code == 201  # extra top-level fields are ignored, never used as argv
    assert "sh" not in argv.json()["argv"]


def test_cancel_and_409(client: TestClient) -> None:
    job = _post(client, lines=200, sleep=0.1)
    response = client.post(f"/api/jobs/{job.id}/cancel")
    assert response.status_code == 200
    done = _wait(client, job.id)
    assert done.state == "cancelled"
    assert client.post(f"/api/jobs/{job.id}/cancel").status_code == 409


def test_log_offsets(client: TestClient) -> None:
    job = _wait(client, _post(client, lines=3).id)
    whole = client.get(f"/api/jobs/{job.id}/log").json()
    assert whole == {"offset": 0, "text": "line 0\nline 1\nline 2\n", "next_offset": 21}
    part = client.get(f"/api/jobs/{job.id}/log", params={"offset": 7, "limit": 7}).json()
    assert part == {"offset": 7, "text": "line 1\n", "next_offset": 14}
    end = client.get(f"/api/jobs/{job.id}/log", params={"offset": 21}).json()
    assert end == {"offset": 21, "text": "", "next_offset": 21}
    assert client.get(f"/api/jobs/{job.id}/log", params={"offset": -1}).status_code == 422


def _drain(ws) -> list[dict]:
    messages = []
    while True:
        message = ws.receive_json()
        messages.append(message)
        if message["type"] == "state" and message["job"]["state"] in TERMINAL_STATES:
            return messages


def test_stream_follows_a_running_job(client: TestClient) -> None:
    job = _post(client, lines=8, sleep=0.1, events=True)
    with client.websocket_connect(f"/api/jobs/{job.id}/stream") as ws:
        messages = _drain(ws)
    assert messages[0]["type"] == "state"
    logs = [m for m in messages if m["type"] == "log"]
    assert "".join(m["text"] for m in logs) == "".join(f"line {i}\n" for i in range(8))
    offsets = [m["offset"] for m in logs]
    assert offsets == sorted(offsets) and offsets[0] == 0
    assert any(m["type"] == "progress" for m in messages)
    assert messages[-1]["job"]["state"] == "succeeded"


def test_stream_replays_from_offset(client: TestClient) -> None:
    job = _wait(client, _post(client, lines=3).id)
    with client.websocket_connect(f"/api/jobs/{job.id}/stream?offset=14") as ws:
        messages = _drain(ws)
    logs = [m for m in messages if m["type"] == "log"]
    assert logs == [{"type": "log", "offset": 14, "text": "line 2\n"}]
    assert messages[-1]["job"]["state"] == "succeeded"


def test_capabilities_and_me(client: TestClient) -> None:
    caps = client.get("/api/capabilities").json()
    assert caps["packages"]["val"] is True and caps["packages"]["studio"] is True
    by_kind = {j["kind"]: j for j in caps["jobs"]}
    assert by_kind["val.replay"]["available"] is True
    assert by_kind["val.walk_forward"] == {
        "kind": "val.walk_forward",
        "available": False,
        "heavy": True,
        "reason": "not available yet (later phase)",
    }
    assert client.get("/api/me").json() == {"name": "local", "role": "operator", "auth": "local"}


def test_default_app_rejects_unknown_val_replay_keys(settings: StudioSettings) -> None:
    with TestClient(create_app(settings=settings)) as default_client:
        response = default_client.post(
            "/api/jobs",
            json={
                "kind": "val.replay",
                "config": {"source": "bucr", "archive": "a", "gtfs": "g", "out": "/etc/passwd"},
            },
        )
        assert response.status_code == 422
        assert response.json()["detail"][0]["type"] == "extra_forbidden"
        assert response.json()["detail"][0]["loc"] == ["out"]
        assert default_client.get("/api/jobs").json() == {"jobs": []}


def test_cors_uses_studio_origins(
    monkeypatch: pytest.MonkeyPatch, make_runner: Callable[..., JobRunner]
) -> None:
    from stoptimes.studio.config import get_settings

    monkeypatch.setenv("STUDIO_CORS_ORIGINS", "http://studio.test")
    with TestClient(create_app(settings=get_settings(), runner=make_runner())) as c:
        headers = {"Origin": "http://studio.test", "Access-Control-Request-Method": "GET"}
        ok = c.options("/api/jobs", headers=headers)
        assert ok.headers.get("access-control-allow-origin") == "http://studio.test"
        other = c.options("/api/jobs", headers={**headers, "Origin": "http://localhost:3000"})
        assert "access-control-allow-origin" not in other.headers
