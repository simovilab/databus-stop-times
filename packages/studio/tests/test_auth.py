"""Access control (docs/UI_DESIGN.md §5): the tokens file, the HTTP and WebSocket rules."""

from __future__ import annotations

import logging
import os
import signal
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from stoptimes.studio import app as studio_app
from stoptimes.studio.app import create_app
from stoptimes.studio.auth import TokensFileError, load_tokens
from stoptimes.studio.config import get_settings
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.schemas import TERMINAL_STATES, WS_BEARER_SUBPROTOCOL, Role

from .conftest import HEAVY_KIND

VIEWER = "v" * 30
OPERATOR = "o-" + "x" * 40
TOKENS = f"""# studio tokens
{VIEWER} viewer Vera Viewer

{OPERATOR}   operator   Ops  Team
"""


def _write(path: Path, text: str, mode: int = 0o600) -> Path:
    path.write_text(text)
    path.chmod(mode)
    return path


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# -- the tokens file --------------------------------------------------------------------------


def test_load_tokens_good(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    table = load_tokens(_write(tmp_path / "tokens", TOKENS))
    viewer, operator = table.lookup(VIEWER), table.lookup(OPERATOR)
    assert viewer is not None and (viewer.name, viewer.role) == ("Vera Viewer", Role.VIEWER)
    assert operator is not None and (operator.name, operator.role) == ("Ops  Team", Role.OPERATOR)
    assert table.lookup("z" * 30) is None and table.lookup(None) is None
    assert table.lookup("short") is None
    assert VIEWER not in repr(table)  # only digests are kept
    assert "accessible by group" not in caplog.text


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (f"{VIEWER} viewer\n", "line 1: expected"),
        (f"# c\n{'bad token!' * 3} viewer Ann\n", "line 2: the token must be"),
        (f"{VIEWER} admin Ann\n", "line 1: role must be viewer or operator"),
        (f"{VIEWER} viewer Ann\n{VIEWER} operator Bob\n", "line 2: duplicate token"),
        ("# nothing\n\n", "holds no tokens"),
    ],
)
def test_load_tokens_rejects(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(TokensFileError, match=message) as info:
        load_tokens(_write(tmp_path / "tokens", text))
    assert VIEWER not in str(info.value) and "bad token" not in str(info.value)


def test_load_tokens_missing_file(tmp_path: Path) -> None:
    with pytest.raises(TokensFileError, match="cannot read tokens file"):
        load_tokens(tmp_path / "nope")


def test_load_tokens_warns_when_shared(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        load_tokens(_write(tmp_path / "tokens", TOKENS, mode=0o644))
    assert "accessible by group or others" in caplog.text
    assert VIEWER not in caplog.text and OPERATOR not in caplog.text


# -- binding ----------------------------------------------------------------------------------


def test_main_allows_a_public_bind_with_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(studio_app.uvicorn, "run", lambda *a, **kw: calls.append(kw))
    monkeypatch.setenv("STUDIO_HOST", "0.0.0.0")  # noqa: S104
    monkeypatch.setenv("STUDIO_TOKENS_FILE", str(_write(tmp_path / "tokens", TOKENS)))
    studio_app.main()
    assert calls and calls[0]["host"] == "0.0.0.0"  # noqa: S104


def test_main_refuses_a_bad_tokens_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio_app.uvicorn, "run", lambda *a, **kw: None)
    monkeypatch.setenv("STUDIO_TOKENS_FILE", str(_write(tmp_path / "tokens", f"{VIEWER} root x\n")))
    with pytest.raises(SystemExit, match="line 1: role must be"):
        studio_app.main()


# -- token mode over HTTP and WebSocket -------------------------------------------------------


@pytest.fixture
def token_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_runner: Callable[..., JobRunner]
) -> Iterator[TestClient]:
    monkeypatch.setenv("STUDIO_TOKENS_FILE", str(_write(tmp_path / "tokens", TOKENS)))
    runner = make_runner()
    with TestClient(create_app(settings=get_settings(), runner=runner)) as client:
        yield client
    for rec in runner.store.list():
        if rec.state not in TERMINAL_STATES and rec.pid is not None:
            os.killpg(rec.pid, signal.SIGKILL)


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/api/jobs", None),
        ("GET", "/api/health", None),  # a mounted val route
        ("POST", "/api/jobs", {"kind": HEAVY_KIND.value, "config": {"lines": 1}}),
        ("POST", "/api/runs", {}),  # mounted val routes
        ("DELETE", "/api/runs/nope", None),
        ("POST", "/api/models/m1/promote", {}),
    ],
)
def test_token_matrix(token_client: TestClient, method: str, path: str, body: object) -> None:
    def call(headers: dict[str, str]) -> int:
        return token_client.request(method, path, json=body, headers=headers).status_code

    missing = token_client.request(method, path, json=body)
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"
    assert missing.json() == {"detail": "a valid bearer token is required"}
    assert call(_auth("w" * 30)) == 401
    assert call({"Authorization": f"Basic {VIEWER}"}) == 401
    viewer = call(_auth(VIEWER))
    operator = call(_auth(OPERATOR))
    if method == "GET":
        assert viewer == operator == 200
    else:
        assert viewer == 403
        assert operator not in (401, 403)


def test_token_mode_me_and_started_by(token_client: TestClient) -> None:
    me = token_client.get("/api/me", headers=_auth(VIEWER)).json()
    assert me == {"name": "Vera Viewer", "role": "viewer", "auth": "token"}
    created = token_client.post(
        "/api/jobs",
        json={"kind": HEAVY_KIND.value, "config": {"lines": 1}},
        headers=_auth(OPERATOR),
    )
    assert created.status_code == 201
    assert created.json()["started_by"] == "Ops  Team"


def test_preflight_and_static_stay_public(token_client: TestClient) -> None:
    preflight = token_client.options(
        "/api/jobs",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert preflight.status_code == 200
    assert token_client.get("/").status_code != 401  # the web shell is public
    for path in ("/docs", "/openapi.json", "/redoc"):  # they describe every route
        assert token_client.get(path).status_code == 401
    denied = token_client.get("/api/jobs", headers={"Origin": "http://localhost:3000"})
    assert denied.status_code == 401
    assert denied.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_ws_rejects_without_a_valid_token(token_client: TestClient) -> None:
    for kwargs in (
        {},
        {"subprotocols": [WS_BEARER_SUBPROTOCOL, "w" * 30]},
        {"subprotocols": [WS_BEARER_SUBPROTOCOL]},
    ):
        with pytest.raises(WebSocketDisconnect) as info:
            with token_client.websocket_connect("/api/runs/nope/stream", **kwargs):
                pass
        assert info.value.code == 4401


def test_ws_viewer_streams_a_job(token_client: TestClient) -> None:
    job = token_client.post(
        "/api/jobs",
        json={"kind": HEAVY_KIND.value, "config": {"lines": 2}},
        headers=_auth(OPERATOR),
    ).json()
    url = f"/api/jobs/{job['id']}/stream"
    with token_client.websocket_connect(url, subprotocols=[WS_BEARER_SUBPROTOCOL, VIEWER]) as ws:
        assert ws.accepted_subprotocol == WS_BEARER_SUBPROTOCOL
        messages = []
        while True:
            try:
                messages.append(ws.receive_json())
            except WebSocketDisconnect:
                break
    assert messages[-1]["type"] == "state" and messages[-1]["job"]["state"] == "succeeded"
    text = "".join(m["text"] for m in messages if m["type"] == "log")
    assert text == "line 0\nline 1\n"


def test_ws_accepts_a_bearer_header(token_client: TestClient) -> None:
    with token_client.websocket_connect("/api/runs/nope/stream", headers=_auth(VIEWER)) as ws:
        assert ws.accepted_subprotocol is None
        with pytest.raises(WebSocketDisconnect) as info:
            ws.receive_json()
    assert info.value.code == 4404  # val's own "no such run": auth passed


def test_local_mode_ws_with_the_marker_still_works(
    settings: object, make_runner: Callable[..., JobRunner]
) -> None:
    with TestClient(create_app(runner=make_runner())) as client:
        offered = [WS_BEARER_SUBPROTOCOL, "anything"]
        with client.websocket_connect("/api/runs/nope/stream", subprotocols=offered) as ws:
            assert ws.accepted_subprotocol == WS_BEARER_SUBPROTOCOL
        assert client.post("/api/runs", json={}).status_code not in (401, 403)
        assert client.get("/api/me").json()["auth"] == "local"
