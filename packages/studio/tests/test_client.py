"""StudioClient against respx (HTTP) and a local websockets server (stream)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest
import respx
import websockets
from stoptimes.studio.client import (
    ExperimentRejected,
    StudioClient,
    StudioError,
    describe_error,
)
from stoptimes.studio.schemas import (
    Job,
    JobKind,
    JobState,
    LogMessage,
    ProgressMessage,
    StateMessage,
)

BASE = "http://studio.test"


def job_json(state: str = "running", **kw) -> dict:
    return {
        "id": "j1",
        "kind": "train.run",
        "state": state,
        "config": {},
        "argv": ["x"],
        "created_at": datetime(2026, 11, 1, tzinfo=UTC).isoformat(),
        **kw,
    }


@pytest.fixture
async def client():
    c = StudioClient(BASE)
    yield c
    await c.aclose()


def test_default_url(monkeypatch):
    monkeypatch.delenv("STUDIO_API_URL", raising=False)
    assert StudioClient().api_url == "http://localhost:8020"
    monkeypatch.setenv("STUDIO_API_URL", "http://x:1/")
    assert StudioClient().api_url == "http://x:1"


@respx.mock
async def test_list_jobs_sends_filters(client):
    route = respx.get(f"{BASE}/api/jobs").respond(json={"jobs": [job_json()]})
    out = await client.list_jobs(kind="train.run", state=JobState.RUNNING, limit=5)
    assert route.calls[0].request.url.params["state"] == "running"
    assert route.calls[0].request.url.params["kind"] == "train.run"
    assert route.calls[0].request.url.params["limit"] == "5"
    assert isinstance(out.jobs[0], Job) and out.jobs[0].kind is JobKind.TRAIN_RUN


@respx.mock
async def test_create_get_cancel(client):
    post = respx.post(f"{BASE}/api/jobs").respond(201, json=job_json("queued"))
    job = await client.create_job("train.run", {"a": 1}, label="L")
    assert json.loads(post.calls[0].request.content) == {
        "kind": "train.run",
        "config": {"a": 1},
        "label": "L",
    }
    assert job.state is JobState.QUEUED
    respx.get(f"{BASE}/api/jobs/j1").respond(json=job_json())
    assert (await client.get_job("j1")).id == "j1"
    respx.post(f"{BASE}/api/jobs/j1/cancel").respond(json=job_json("cancelled"))
    assert (await client.cancel_job("j1")).state is JobState.CANCELLED


@respx.mock
async def test_cancel_conflict_is_described(client):
    respx.post(f"{BASE}/api/jobs/j1/cancel").respond(409, json={"detail": "done"})
    with pytest.raises(httpx.HTTPStatusError) as ei:
        await client.cancel_job("j1")
    assert "already finished" in describe_error(ei.value)


@respx.mock
async def test_log_capabilities_me(client):
    route = respx.get(f"{BASE}/api/jobs/j1/log").respond(
        json={"offset": 3, "text": "hi", "next_offset": 5}
    )
    out = await client.get_job_log("j1", offset=3)
    assert out["next_offset"] == 5
    assert route.calls[0].request.url.params["offset"] == "3"
    respx.get(f"{BASE}/api/capabilities").respond(json={"train": True})
    respx.get(f"{BASE}/api/me").respond(json={"name": "local", "role": "operator"})
    assert await client.capabilities() == {"train": True}
    me = await client.me()
    assert (me.name, me.role.value, me.auth.value) == ("local", "operator", "local")


@respx.mock
async def test_val_calls_still_work(client):
    respx.get(f"{BASE}/api/runs").respond(json=[{"run_id": "r"}])
    assert await client.list_runs() == [{"run_id": "r"}]


def test_describe_connect_error():
    assert "cannot reach" in describe_error(httpx.ConnectError("boom"))


# ── stream ───────────────────────────────────────────────────────────────────


async def serve(handler):
    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, f"http://127.0.0.1:{port}"


async def test_stream_reconnects_from_last_offset():
    offsets: list[str] = []

    async def handler(ws):
        offset = int(ws.request.path.split("offset=")[1])
        offsets.append(str(offset))
        if len(offsets) == 1:
            await ws.send(json.dumps({"type": "log", "offset": 0, "text": "héllo\n"}))
            await ws.close(code=1011)  # dropped mid-job
            return
        await ws.send(json.dumps({"type": "log", "offset": offset, "text": "more\n"}))
        await ws.send(json.dumps({"type": "progress", "progress": {"stage": "fit"}}))
        await ws.send(json.dumps({"type": "state", "job": job_json("succeeded")}))
        await ws.close()

    server, url = await serve(handler)
    c = StudioClient(url, retry_delay=0.01)
    try:
        msgs = [m async for m in c.stream_job("j1")]
    finally:
        await c.aclose()
        server.close()
        await server.wait_closed()
    assert offsets == ["0", str(len("héllo\n".encode()))]  # bytes, not characters
    assert [type(m) for m in msgs] == [LogMessage, LogMessage, ProgressMessage, StateMessage]
    assert msgs[-1].job.state is JobState.SUCCEEDED


async def test_stream_gives_up_after_retries():
    async def handler(ws):
        await ws.close(code=1011)

    server, url = await serve(handler)
    c = StudioClient(url, retry_delay=0.01, max_retries=2)
    try:
        with pytest.raises(StudioError):
            _ = [m async for m in c.stream_job("j1")]
    finally:
        await c.aclose()
        server.close()
        await server.wait_closed()


# ── Token, models, pins ──────────────────────────────────────────────────────

TOKEN = "t" * 12 + "SECRET" + "k" * 12
MODEL = {
    "artifact_id": "m1",
    "family": "gbm",
    "scope": "global",
    "created": "2026-11-01T00:00:00Z",
}


@respx.mock
async def test_bearer_header_is_sent_and_token_is_not_in_url():
    c = StudioClient(BASE, TOKEN)
    try:
        route = respx.get(f"{BASE}/api/me").respond(
            json={"name": "ana", "role": "viewer", "auth": "token"}
        )
        assert (await c.me()).role.value == "viewer"
        request = route.calls[0].request
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert TOKEN not in str(request.url)
        assert TOKEN not in repr(c) and "SECRET" not in repr(c)
    finally:
        await c.aclose()


@respx.mock
async def test_no_header_without_token(client):
    route = respx.get(f"{BASE}/api/pins").respond(json={"sources": [], "pins": []})
    await client.list_pins()
    assert "Authorization" not in route.calls[0].request.headers


def test_token_with_whitespace_is_refused():
    with pytest.raises(ValueError):
        StudioClient(BASE, "abc\ndef")


@respx.mock
async def test_401_and_403_have_plain_messages(client):
    respx.get(f"{BASE}/api/me").respond(401, json={"detail": "x"})
    with pytest.raises(StudioError) as ei:
        await client.me()
    assert "STUDIO_TOKEN" in str(ei.value) and ei.value.status == 401
    respx.post(f"{BASE}/api/pins/rollback").respond(403, json={"detail": "x"})
    with pytest.raises(StudioError) as ei:
        await client.rollback("mbta", "global", "global")
    assert "viewer" in str(ei.value) and ei.value.status == 403


@respx.mock
async def test_job_calls_map_401_in_describe_error(client):
    respx.get(f"{BASE}/api/jobs").respond(401)
    with pytest.raises(httpx.HTTPStatusError) as ei:
        await client.list_jobs()
    assert "STUDIO_TOKEN" in describe_error(ei.value)


@respx.mock
async def test_list_models_sends_filters_and_parses(client):
    body = {
        "registry": {"uri": "/r", "kind": "directory", "can_promote": True},
        "models": [MODEL],
    }
    route = respx.get(f"{BASE}/api/models").respond(json=body)
    out = await client.list_models(source="mbta", family="gbm", refresh=True)
    params = route.calls[0].request.url.params
    assert (params["source"], params["family"], params["refresh"]) == ("mbta", "gbm", "true")
    assert "route" not in params
    assert out.models[0].artifact_id == "m1"


@respx.mock
async def test_get_model_and_pins(client):
    respx.get(f"{BASE}/api/models/m1").respond(
        json={
            "summary": MODEL,
            "target": "t",
            "format": "f",
            "location": "/r/m1",
            "registry": {"uri": "/r", "kind": "directory", "can_promote": True},
        }
    )
    assert (await client.get_model("m1")).location == "/r/m1"
    route = respx.get(f"{BASE}/api/pins").respond(
        json={"sources": ["mbta"], "pins": [{"source": "mbta", "pin": "global"}]}
    )
    out = await client.list_pins("mbta")
    assert route.calls[0].request.url.params["source"] == "mbta"
    assert out.pins[0].pin == "global"


@respx.mock
async def test_promote_posts_body_and_maps_errors(client):
    route = respx.post(f"{BASE}/api/models/m1/promote").respond(
        json={
            "artifact_id": "m1",
            "pin": "global",
            "source": "mbta",
            "profile_path": "/p",
            "history_path": "/h",
            "promotions_for_pin": 2,
        }
    )
    out = await client.promote("m1", "mbta", "global", "m1")
    assert json.loads(route.calls[0].request.content) == {
        "source": "mbta",
        "pin": "global",
        "confirm": "m1",
    }
    assert out.promotions_for_pin == 2
    route.respond(409, json={"detail": "registry is MLflow; promote from the CLI"})
    with pytest.raises(StudioError, match="MLflow"):
        await client.promote("m1", "mbta", "global", "m1")
    route.respond(422, json={"detail": [{"msg": "confirm does not match"}]})
    with pytest.raises(StudioError, match="confirm does not match"):
        await client.promote("m1", "mbta", "global", "nope")
    route.respond(404, json={"detail": "no such model"})
    with pytest.raises(StudioError, match="no such model"):
        await client.promote("m1", "mbta", "global", "m1")


@respx.mock
async def test_rollback_carries_warning(client):
    respx.post(f"{BASE}/api/pins/rollback").respond(
        json={
            "pin": "global",
            "source": "mbta",
            "restored_artifact_id": "m0",
            "profile_path": "/p",
            "history_path": "/h",
            "warning": "old artifact is missing",
        }
    )
    out = await client.rollback("mbta", "global", "global")
    assert out.warning == "old artifact is missing"


async def test_stream_sends_bearer_header():
    seen: list[str | None] = []

    async def handler(ws):
        seen.append(ws.request.headers.get("Authorization"))
        await ws.send(json.dumps({"type": "state", "job": job_json("succeeded")}))
        await ws.close()

    server, url = await serve(handler)
    c = StudioClient(url, TOKEN, retry_delay=0.01)
    try:
        [m async for m in c.stream_job("j1")]
    finally:
        await c.aclose()
        server.close()
        await server.wait_closed()
    assert seen == [f"Bearer {TOKEN}"]


REGISTRY = {"uri": "/r", "kind": "directory", "can_promote": True}
EXPERIMENT = {"name": "eta-1", "target": "eta_seconds", "model": {"family": "gbm", "params": {}}}


@respx.mock
async def test_experiment_reads(client):
    when = "2026-11-01T00:00:00Z"
    respx.get(f"{BASE}/api/experiments").respond(
        json={"experiments": [{"name": "eta-1", "modified_at": when, "family": "gbm"}]}
    )
    respx.get(f"{BASE}/api/experiments/eta-1").respond(
        json={"name": "eta-1", "experiment": EXPERIMENT, "yaml": "name: eta-1", "modified_at": when}
    )
    plan = respx.get(f"{BASE}/api/experiments/eta-1/plan").respond(
        json={
            "plan": {"name": "eta-1"}, "artifact_id": "eta-1", "artifact_exists": True,
            "registry": REGISTRY, "can_run": True,
        }
    )  # fmt: skip
    respx.get(f"{BASE}/api/train/options").respond(
        json={"available": True, "registry": REGISTRY, "can_run": True, "tracking": True}
    )
    assert (await client.list_experiments()).experiments[0].family == "gbm"
    assert (await client.get_experiment("eta-1")).experiment == EXPERIMENT
    assert (await client.plan_experiment("eta-1")).artifact_exists is True
    assert plan.called
    options = await client.train_options()
    assert options.tracking and options.split_kinds == ["time", "trip", "kfold"]


@respx.mock
async def test_put_experiment_sends_body_and_maps_422(client):
    when = "2026-11-01T00:00:00Z"
    route = respx.put(f"{BASE}/api/experiments/eta-1").respond(
        json={"name": "eta-1", "experiment": EXPERIMENT, "yaml": "y", "modified_at": when}
    )
    out = await client.put_experiment("eta-1", EXPERIMENT)
    assert json.loads(route.calls[0].request.content) == {"experiment": EXPERIMENT}
    assert out.name == "eta-1"
    route.respond(
        422,
        json={
            "detail": [
                {"loc": ["body", "experiment", "split", "n_folds"], "msg": "needed"},
                {"loc": ["features", 0], "msg": "unknown feature"},
                {"loc": [], "msg": "whole file"},
            ]
        },
    )
    with pytest.raises(ExperimentRejected) as err:
        await client.put_experiment("eta-1", EXPERIMENT)
    assert err.value.problems == [
        (("split", "n_folds"), "needed"),
        (("features", "0"), "unknown feature"),
        ((), "whole file"),
    ]
    route.respond(403, json={"detail": "viewer"})
    with pytest.raises(StudioError, match="viewer"):
        await client.put_experiment("eta-1", EXPERIMENT)


@respx.mock
async def test_delete_experiment_and_errors(client):
    route = respx.delete(f"{BASE}/api/experiments/eta-1").respond(204)
    assert await client.delete_experiment("eta-1") is None
    assert route.called
    route.respond(404, json={"detail": "no such experiment"})
    with pytest.raises(StudioError, match="no such experiment"):
        await client.delete_experiment("eta-1")
