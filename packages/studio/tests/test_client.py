"""StudioClient against respx (HTTP) and a local websockets server (stream)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest
import respx
import websockets
from stoptimes.studio.client import StudioClient, StudioError, describe_error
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
    respx.get(f"{BASE}/api/me").respond(json={"user": "local"})
    assert await client.capabilities() == {"train": True}
    assert (await client.me())["user"] == "local"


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
