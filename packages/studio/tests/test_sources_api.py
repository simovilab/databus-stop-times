"""Agency files through the API, the feed check, and static GTFS by upload or URL.

No test touches the network: `fetch.TRANSPORT` is an `httpx.MockTransport` and the resolver is
replaced. Sources, home and registry live in tmp dirs.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from stoptimes.studio import fetch as fetch_module
from stoptimes.studio.app import create_app
from stoptimes.studio.config import uploads_dir
from stoptimes.studio.jobs.runner import JobRunner

from .data_fixtures import write_static_zip
from .test_auth import OPERATOR, TOKENS, VIEWER, _auth, _write

AGENCY: dict[str, Any] = {
    "name": "acme",
    "gtfs_static_url": "https://example.org/gtfs.zip",
    "vehicle_positions_url": "https://example.org/vp.json",
    "trip_updates_url": "https://example.org/tu.json",
    "poll_interval_s": 15,
    "timezone": "America/Chicago",
}


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "agencies"
    directory.mkdir()
    monkeypatch.setenv("STOPTIMES_SOURCES", str(directory))
    return directory


@pytest.fixture
def client(sources: Path, make_runner: Callable[..., JobRunner]) -> Iterator[TestClient]:
    with TestClient(create_app(runner=make_runner())) as test_client:
        yield test_client


@pytest.fixture
def hosted(
    sources: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_runner: Callable[..., JobRunner],
) -> Iterator[TestClient]:
    monkeypatch.setenv("STUDIO_TOKENS_FILE", str(_write(tmp_path / "tokens", TOKENS)))
    with TestClient(create_app(runner=make_runner())) as test_client:
        yield test_client


def serve(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
    addresses: dict[str, list[str]] | None = None,
) -> None:
    monkeypatch.setattr(fetch_module, "TRANSPORT", httpx.MockTransport(handler))
    table = addresses or {}
    monkeypatch.setattr(
        fetch_module, "_resolve", lambda host, port: table.get(host, ["93.184.216.34"])
    )


def zip_bytes(path: Path) -> bytes:
    return write_static_zip(path).read_bytes()


# -- agency files -----------------------------------------------------------------------------


def test_create_get_replace_delete(client: TestClient, sources: Path) -> None:
    resp = client.post("/api/sources", json=AGENCY)
    assert resp.status_code == 201, resp.text
    assert resp.json()["config"]["timezone"] == "America/Chicago"
    assert "name: acme" in resp.json()["yaml"]
    assert (sources / "acme.yaml").is_file()
    assert [p.name for p in sources.iterdir()] == ["acme.yaml"]  # no temp files left
    assert "acme" in [s["name"] for s in client.get("/api/sources").json()]

    changed = {**AGENCY, "poll_interval_s": 30}
    assert client.put("/api/sources/acme", json=changed).json()["config"]["poll_interval_s"] == 30
    assert client.get("/api/sources/acme").json()["config"]["poll_interval_s"] == 30
    assert client.delete("/api/sources/acme").status_code == 204
    assert client.get("/api/sources/acme").status_code == 404
    assert client.delete("/api/sources/acme").status_code == 404


def test_create_refuses_existing(client: TestClient) -> None:
    assert client.post("/api/sources", json=AGENCY).status_code == 201
    resp = client.post("/api/sources", json=AGENCY)
    assert resp.status_code == 409 and "already exists" in resp.json()["detail"]


def test_validation_errors_use_the_detail_list(client: TestClient, sources: Path) -> None:
    bad = {**AGENCY, "poll_interval_s": "soon", "timezone": "Mars/Base", "oops": 1}
    del bad["trip_updates_url"]
    bad["vehicle_positions_url"] = "ftp://x/y"
    resp = client.post("/api/sources", json=bad)
    assert resp.status_code == 422
    locs = {tuple(d["loc"]) for d in resp.json()["detail"]}
    assert {("trip_updates_url",), ("poll_interval_s",), ("timezone",), ("oops",)} <= locs
    assert ("vehicle_positions_url",) in locs
    assert list(sources.iterdir()) == []


def test_put_name_must_match_path(client: TestClient) -> None:
    client.post("/api/sources", json=AGENCY)
    resp = client.put("/api/sources/acme", json={**AGENCY, "name": "other"})
    assert resp.status_code == 422 and resp.json()["detail"][0]["loc"] == ["name"]
    assert client.put("/api/sources/ghost", json={**AGENCY, "name": "ghost"}).status_code == 404


@pytest.mark.parametrize("name", ["../evil", "a/b", ".hidden", "x" * 70, "check", "a b", ""])
def test_bad_names_never_reach_the_disk(client: TestClient, sources: Path, name: str) -> None:
    assert client.post("/api/sources", json={**AGENCY, "name": name}).status_code == 422
    for path in (f"/api/sources/{name}",):
        assert client.put(path, json={**AGENCY, "name": name}).status_code in (404, 405, 422)
    assert client.get("/api/sources/..%2Fevil").status_code in (404, 422)
    assert list(sources.iterdir()) == []
    assert not (sources.parent / "evil.yaml").exists()


def test_missing_or_read_only_directory(
    client: TestClient, sources: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caps = client.get("/api/capabilities").json()
    assert caps["sources"] == {"can_edit": True, "directory": str(sources), "reason": None}
    sources.chmod(0o500)
    try:
        if not caps or client.get("/api/capabilities").json()["sources"]["can_edit"]:
            pytest.skip("running as a user who ignores directory permissions")
        resp = client.post("/api/sources", json=AGENCY)
        assert resp.status_code == 409 and "not writable" in resp.json()["detail"]
    finally:
        sources.chmod(0o700)
    sources.rmdir()
    assert client.post("/api/sources", json=AGENCY).status_code == 409
    sources_cap = client.get("/api/capabilities").json()["sources"]
    assert sources_cap["can_edit"] is False and "does not exist" in sources_cap["reason"]


def test_delete_refuses_when_datasets_use_it(client: TestClient, tmp_path: Path) -> None:
    client.post("/api/sources", json=AGENCY)
    body = {"name": "gtfs", "location": str(write_static_zip(tmp_path / "g.zip")), "source": "acme"}
    assert client.post("/api/datasets", json={**body, "kind": "static"}).status_code == 201
    resp = client.delete("/api/sources/acme")
    assert resp.status_code == 409 and "gtfs" in resp.json()["detail"]
    client.delete("/api/datasets/gtfs")
    assert client.delete("/api/sources/acme").status_code == 204


def test_roles(hosted: TestClient) -> None:
    viewer, operator = _auth(VIEWER), _auth(OPERATOR)
    secret = {**AGENCY, "headers": {"x-api-key": "s3cret"}}
    assert hosted.post("/api/sources", json=secret, headers=viewer).status_code == 403
    assert hosted.post("/api/sources", json=secret, headers=operator).status_code == 201
    assert hosted.put("/api/sources/acme", json=secret, headers=viewer).status_code == 403
    assert hosted.delete("/api/sources/acme", headers=viewer).status_code == 403
    body = {"url": "https://example.org/x"}
    assert hosted.post("/api/sources/check", json=body, headers=viewer).status_code == 403
    seen = hosted.get("/api/sources/acme", headers=viewer).json()
    assert seen["redacted"] and seen["yaml"] is None and "s3cret" not in json.dumps(seen)
    assert "s3cret" in hosted.get("/api/sources/acme", headers=operator).json()["yaml"]


# -- the feed check ---------------------------------------------------------------------------


def rt_json(now: float) -> bytes:
    entity = [
        {"id": "1", "vehicle": {"trip": {"route_id": "R1"}}},
        {"id": "2", "trip_update": {"trip": {"route_id": "R2"}}},
        {"id": "3", "alert": {}},
    ]
    header = {"gtfs_realtime_version": "2.0", "timestamp": str(int(now) - 30)}
    return json.dumps({"header": header, "entity": entity}).encode()


def test_check_realtime_json(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    body = rt_json(time.time())
    serve(monkeypatch, lambda r: httpx.Response(200, content=body))
    resp = client.post("/api/sources/check", json={"url": "https://feed.example/vp.json"})
    out = resp.json()
    assert resp.status_code == 200 and out["kind"] == "gtfs_realtime" and out["recognised"]
    rt = out["realtime"]
    assert rt["format"] == "json" and rt["entities"] == 3
    assert rt["counts"] == {"vehicle_positions": 1, "trip_updates": 1, "alerts": 1}
    assert rt["sample_route_ids"] == ["R1", "R2"] and 25 < rt["age_s"] < 120


def test_check_realtime_protobuf(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    pb2 = pytest.importorskip("google.transit.gtfs_realtime_pb2")
    msg = pb2.FeedMessage()
    msg.header.gtfs_realtime_version = "2.0"
    msg.header.timestamp = 1_700_000_000
    ent = msg.entity.add()
    ent.id = "a"
    ent.vehicle.trip.route_id = "Z9"
    serve(monkeypatch, lambda r: httpx.Response(200, content=msg.SerializeToString()))
    out = client.post("/api/sources/check", json={"url": "https://feed.example/vp.pb"}).json()
    assert out["kind"] == "gtfs_realtime" and out["realtime"]["format"] == "pb"
    assert out["realtime"]["counts"]["vehicle_positions"] == 1
    assert out["realtime"]["sample_route_ids"] == ["Z9"]


def test_check_static_zip(client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    body = zip_bytes(tmp_path / "g.zip")
    serve(monkeypatch, lambda r: httpx.Response(200, content=body))
    out = client.post("/api/sources/check", json={"url": "https://feed.example/g.zip"}).json()
    assert out["kind"] == "gtfs_static" and out["static"]["missing_required"] == []
    assert "stop_times" in out["static"]["tables"] and out["size_bytes"] == len(body)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("stops.txt", "stop_id\n")
    serve(monkeypatch, lambda r: httpx.Response(200, content=buf.getvalue()))
    out = client.post("/api/sources/check", json={"url": "https://feed.example/g.zip"}).json()
    assert out["static"]["missing_required"] == ["trips", "stop_times"]


def test_check_unrecognised_and_http_error(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    serve(
        monkeypatch,
        lambda r: httpx.Response(
            200, content=b"<html>hi</html>", headers={"content-type": "text/html"}
        ),
    )
    out = client.post("/api/sources/check", json={"url": "https://feed.example/"}).json()
    assert out["kind"] == "unknown" and not out["recognised"]
    assert out["content_type"] == "text/html" and "<html>" not in json.dumps(out)
    serve(monkeypatch, lambda r: httpx.Response(404, content=b"nope"))
    out = client.post("/api/sources/check", json={"url": "https://feed.example/"}).json()
    assert out["status"] == 404 and not out["recognised"]


def test_check_url_validation(client: TestClient) -> None:
    for url in ("file:///etc/passwd", "ftp://x/y", "https://user:pw@example.org/x", "nonsense"):
        resp = client.post("/api/sources/check", json={"url": url})
        assert resp.status_code == 422, url
        assert "pw" not in resp.text


def test_check_connection_error_hides_the_url(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("failed for https://feed.example/x?key=SECRET")

    serve(monkeypatch, boom)
    resp = client.post("/api/sources/check", json={"url": "https://feed.example/x?key=SECRET"})
    assert resp.status_code == 502 and "SECRET" not in resp.text


# -- fetch safety -----------------------------------------------------------------------------


def test_hosted_refuses_private_addresses(
    hosted: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(str(request.url))
        return httpx.Response(200, content=b"x")

    cases = {
        "loop.example": "127.0.0.1",
        "lan.example": "10.1.2.3",
        "meta.example": "169.254.169.254",
        "v6.example": "::1",
        "mapped.example": "::ffff:127.0.0.1",
    }
    serve(monkeypatch, handler, {h: [a] for h, a in cases.items()})
    for host in cases:
        resp = hosted.post(
            "/api/sources/check", json={"url": f"http://{host}/x"}, headers=_auth(OPERATOR)
        )
        assert resp.status_code == 422 and "public" in resp.json()["detail"], host
    assert called == []


LAN = {"lan.example": ["10.0.0.5"]}


def test_local_mode_allows_private_addresses(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, lambda r: httpx.Response(200, content=b"hello"), LAN)
    assert (
        client.post("/api/sources/check", json={"url": "http://lan.example/x"}).status_code == 200
    )


def test_hosted_private_allowed_by_flag(
    hosted: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, lambda r: httpx.Response(200, content=b"hello"), LAN)
    monkeypatch.setenv("STUDIO_ALLOW_PRIVATE_FETCH", "1")
    resp = hosted.post(
        "/api/sources/check", json={"url": "http://lan.example/x"}, headers=_auth(OPERATOR)
    )
    assert resp.status_code == 200


def test_hosted_connects_to_the_checked_address(
    hosted: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"x")

    serve(monkeypatch, handler, {"feed.example": ["93.184.216.34"]})
    hosted.post(
        "/api/sources/check", json={"url": "https://feed.example/a"}, headers=_auth(OPERATOR)
    )
    assert seen[0].url.host == "93.184.216.34" and seen[0].headers["host"] == "feed.example"
    assert seen[0].extensions["sni_hostname"] == "feed.example"


def test_redirects_are_followed_and_revalidated(
    hosted: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.headers["host"])
        if request.headers["host"] == "feed.example":
            return httpx.Response(302, headers={"location": "http://inner.example/secret"})
        return httpx.Response(200, content=b"x")

    serve(monkeypatch, handler, {"inner.example": ["192.168.1.1"]})
    resp = hosted.post(
        "/api/sources/check", json={"url": "https://feed.example/a"}, headers=_auth(OPERATOR)
    )
    assert resp.status_code == 422 and hits == ["feed.example"]

    def loop(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "/again"})

    serve(monkeypatch, loop)
    resp = hosted.post(
        "/api/sources/check", json={"url": "https://feed.example/a"}, headers=_auth(OPERATOR)
    )
    assert resp.status_code == 502 and "redirect" in resp.json()["detail"]


def test_local_redirect_to_ok_target(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/a":
            return httpx.Response(301, headers={"location": "/b"})
        return httpx.Response(200, content=b"plain text")

    serve(monkeypatch, handler)
    out = client.post("/api/sources/check", json={"url": "https://feed.example/a"}).json()
    assert out["status"] == 200 and out["size_bytes"] == 10


def test_fetch_size_cap(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_MAX_FETCH_MB", "1")
    serve(monkeypatch, lambda r: httpx.Response(200, content=b"0" * (2**20 + 1)))
    resp = client.post("/api/sources/check", json={"url": "https://feed.example/big"})
    assert resp.status_code == 413


# -- static GTFS by upload and by URL ---------------------------------------------------------


def upload(client: TestClient, name: str, data: bytes, query: str = "source=acme", **kw: Any):
    return client.put(
        f"/api/datasets/{name}/file?{query}",
        content=data,
        headers={"content-type": "application/zip", **kw.get("headers", {})},
    )


def test_upload_registers_a_static_dataset(client: TestClient, tmp_path: Path) -> None:
    data = zip_bytes(tmp_path / "g.zip")
    resp = upload(client, "acme-gtfs", data)
    assert resp.status_code == 201, resp.text
    entry = resp.json()
    assert entry["kind"] == "static" and entry["source_id"] == "acme"
    assert Path(entry["location"]) == uploads_dir() / "acme-gtfs.zip"
    assert (uploads_dir() / "acme-gtfs.zip").read_bytes() == data
    assert [p.name for p in uploads_dir().iterdir()] == ["acme-gtfs.zip"]
    listed = client.get("/api/datasets").json()["datasets"]
    assert [d["name"] for d in listed] == ["acme-gtfs"]


def test_upload_overwrite_rules(client: TestClient, tmp_path: Path) -> None:
    data = zip_bytes(tmp_path / "g.zip")
    assert upload(client, "g", data).status_code == 201
    resp = upload(client, "g", data)
    assert resp.status_code == 409 and "overwrite" in resp.json()["detail"]
    assert upload(client, "g", data, "source=acme&overwrite=true").status_code == 201


def test_upload_rejects_bad_archives(client: TestClient, tmp_path: Path) -> None:
    assert upload(client, "g", b"not a zip at all").status_code == 422
    assert upload(client, "g", b"").status_code == 422
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", "hi")
    resp = upload(client, "g", buf.getvalue())
    assert resp.status_code == 422 and "stops.txt" in json.dumps(resp.json())
    many = io.BytesIO()
    with zipfile.ZipFile(many, "w") as zf:
        for i in range(1001):
            zf.writestr(f"f{i}.txt", "")
    assert upload(client, "g", many.getvalue()).status_code == 422
    assert list(uploads_dir().iterdir()) == []  # nothing left behind
    assert client.get("/api/datasets").json() == {"datasets": []}


def test_upload_size_cap(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_MAX_UPLOAD_MB", "1")
    assert upload(client, "g", b"0" * (2**20 + 1)).status_code == 413
    chunks = (b"0" * 65536 for _ in range(20))  # no content-length: counted while streaming
    resp = client.put("/api/datasets/g/file?source=acme", content=chunks)
    assert resp.status_code == 413
    assert list(uploads_dir().iterdir()) == []


def test_upload_name_and_source_are_validated(client: TestClient, tmp_path: Path) -> None:
    data = zip_bytes(tmp_path / "g.zip")
    assert upload(client, "g", data, "source=../x").status_code == 422
    assert upload(client, "g", data, "").status_code == 422
    assert upload(client, "..%2F..%2Fx", data).status_code in (404, 422)
    assert not (uploads_dir().parent / "x.zip").exists()


def test_upload_and_fetch_need_the_operator(hosted: TestClient, tmp_path: Path) -> None:
    data = zip_bytes(tmp_path / "g.zip")
    viewer = _auth(VIEWER)
    assert (
        hosted.put("/api/datasets/g/file?source=a", content=data, headers=viewer).status_code == 403
    )
    body = {"name": "g", "source": "a", "url": "https://feed.example/g.zip"}
    assert hosted.post("/api/datasets/fetch", json=body, headers=viewer).status_code == 403
    ok = hosted.put("/api/datasets/g/file?source=a", content=data, headers=_auth(OPERATOR))
    assert ok.status_code == 201


def test_fetch_from_url(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = zip_bytes(tmp_path / "g.zip")
    serve(monkeypatch, lambda r: httpx.Response(200, content=data))
    body = {"name": "remote", "source": "acme", "url": "https://feed.example/g.zip"}
    resp = client.post("/api/datasets/fetch", json=body)
    assert resp.status_code == 201, resp.text
    assert resp.json()["kind"] == "static"
    assert (uploads_dir() / "remote.zip").read_bytes() == data
    assert client.post("/api/datasets/fetch", json=body).status_code == 409
    assert client.post("/api/datasets/fetch", json={**body, "overwrite": True}).status_code == 201


def test_fetch_from_url_failures(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"name": "remote", "source": "acme", "url": "https://feed.example/g.zip"}
    serve(monkeypatch, lambda r: httpx.Response(404))
    assert client.post("/api/datasets/fetch", json=body).status_code == 502
    serve(monkeypatch, lambda r: httpx.Response(200, content=b"<html/>"))
    assert client.post("/api/datasets/fetch", json=body).status_code == 422
    assert (
        client.post("/api/datasets/fetch", json={**body, "url": "file:///etc/hosts"}).status_code
        == 422
    )
    assert client.post("/api/datasets/fetch", json={**body, "extra": 1}).status_code == 422
    assert list(uploads_dir().iterdir()) == []
