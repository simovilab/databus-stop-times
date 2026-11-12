"""The training curve over the API: the job stream, `GET /api/jobs/{id}/curve`, models."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from .test_api import _drain, _post, _wait, client  # noqa: F401  (fixture)

# `client` below is the imported fixture used as a parameter.



def test_stream_carries_curve_messages_and_the_endpoint_rebuilds_it(client: TestClient) -> None:  # noqa: F811
    job = _post(client, lines=1, curve=6, sleep=0.05)
    with client.websocket_connect(f"/api/jobs/{job.id}/stream") as ws:
        messages = _drain(ws)
    curve_msgs = [m for m in messages if m["type"] == "curve"]
    points = [p for m in curve_msgs for p in m["points"]]
    assert [p[0] for p in points] == [1, 2, 3, 4, 5, 6]
    assert curve_msgs[-1]["final"] is True and curve_msgs[-1]["best_round"] == 5
    assert any(m["type"] == "progress" and m["progress"]["stage"] == "fit" for m in messages)
    _wait(client, job.id)
    body = client.get(f"/api/jobs/{job.id}/curve").json()["curve"]
    assert body["rounds"] == [1, 2, 3, 4, 5, 6] and body["complete"] is True
    assert body["val"][0] == 12.0 and body["stopped_early"] is True and body["best_round"] == 5
    # a reconnect (any log offset) replays the whole curve from its first point
    with client.websocket_connect(f"/api/jobs/{job.id}/stream?offset=999") as ws:
        again = [m for m in _drain(ws) if m["type"] == "curve"]
    assert [p[0] for m in again for p in m["points"]] == [1, 2, 3, 4, 5, 6]


def test_job_without_a_curve_returns_null(client: TestClient) -> None:  # noqa: F811
    job = _wait(client, _post(client, lines=2, events=True).id)
    assert client.get(f"/api/jobs/{job.id}/curve").json() == {"curve": None}
    with client.websocket_connect(f"/api/jobs/{job.id}/stream") as ws:
        assert not [m for m in _drain(ws) if m["type"] == "curve"]
    assert client.get("/api/jobs/nope/curve").status_code == 404


def test_curve_reader_waits_for_a_whole_line(tmp_path: Path) -> None:
    from stoptimes.studio.jobs.curve import read_new

    path = tmp_path / "events.jsonl"
    line = json.dumps({"stage": "fit", "curve": {"points": [[1, 2.0, None]]}})
    path.write_text(line[:20])
    assert read_new(path, 0) == (None, 0)
    path.write_text(line + "\n")
    message, offset = read_new(path, 0)
    assert message.points == [[1.0, 2.0, None]] and offset == len(line) + 1
    assert read_new(path, offset) == (None, offset)
