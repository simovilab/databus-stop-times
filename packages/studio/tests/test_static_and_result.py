"""Collector result for val.replay, static web serving, and `stoptimes studio openapi`."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from stoptimes.studio.app import create_app
from stoptimes.studio.config import StudioSettings
from stoptimes.studio.jobs.registry import JobSpec, with_spec
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.jobs.store import JobStore
from stoptimes.studio.jobs.val_replay import (
    MAX_RESULT_BYTES,
    SUMMARY_FILENAME,
    TRUNCATED_KEY,
    collect_val_replay,
)
from stoptimes.studio.schemas import JobCreate, JobState

from .conftest import HEAVY_KIND, fake_builder, fake_registry, wait_terminal

# ── collector ────────────────────────────────────────────────────────────────


def test_collector_returns_small_summary(tmp_path: Path) -> None:
    (tmp_path / SUMMARY_FILENAME).write_text(json.dumps({"n": 3, "mae": 1.5}))
    assert collect_val_replay(tmp_path) == {"n": 3, "mae": 1.5}


def test_collector_missing_or_bad_file(tmp_path: Path) -> None:
    assert collect_val_replay(tmp_path) is None
    (tmp_path / SUMMARY_FILENAME).write_text("not json")
    assert collect_val_replay(tmp_path) is None
    (tmp_path / SUMMARY_FILENAME).write_text("[1]")
    assert collect_val_replay(tmp_path) is None


def test_collector_truncates_large_summary(tmp_path: Path) -> None:
    big = {"headline": 1.0, "name": "x", "rows": [{"a": i} for i in range(5000)]}
    (tmp_path / SUMMARY_FILENAME).write_text(json.dumps(big))
    out = collect_val_replay(tmp_path)
    assert out is not None
    assert out["headline"] == 1.0 and out["name"] == "x"
    assert out[TRUNCATED_KEY] == ["rows"]
    assert len(json.dumps(out)) <= MAX_RESULT_BYTES


async def test_runner_uses_collector_then_falls_back(
    make_runner: Callable[..., JobRunner],
) -> None:
    def collector(job_dir: Path) -> dict[str, object] | None:
        return {"from": "collector"} if (job_dir / "marker").exists() else None

    runner = make_runner()
    runner.registry = with_spec(
        fake_registry(), JobSpec(HEAVY_KIND, heavy=True, builder=fake_builder, collector=collector)
    )
    await runner.start()
    try:
        rec = runner.submit(JobCreate(kind=HEAVY_KIND, config={"result": {"from": "file"}}))
        done = await wait_terminal(runner, rec.id)
        assert done.state is JobState.SUCCEEDED
        assert done.result == {"from": "file"}  # collector returned None -> result.json
        rec = runner.submit(JobCreate(kind=HEAVY_KIND, config={"result": {"from": "file"}}))
        (runner.job_dir(rec.id) / "marker").write_text("x")
        assert (await wait_terminal(runner, rec.id)).result == {"from": "collector"}
    finally:
        await runner.stop()


# ── static files ─────────────────────────────────────────────────────────────


@pytest.fixture
def web_dir(tmp_path: Path) -> Path:
    root = tmp_path / "web"
    (root / "_nuxt").mkdir(parents=True)
    (root / "200.html").write_text("<p>shell</p>")
    (root / "index.html").write_text("<p>index</p>")
    (root / "_nuxt" / "app.js").write_text("console.log(1)")
    (root / "jobs").mkdir()
    (root / "jobs" / "index.html").write_text("<p>jobs</p>")
    (tmp_path / "secret.txt").write_text("secret")
    return root


@pytest.fixture
def make_client(
    settings: StudioSettings, monkeypatch: pytest.MonkeyPatch
) -> Callable[[Path | None], Iterator[TestClient]]:
    def _make(web: Path | None) -> TestClient:
        if web is None:
            monkeypatch.delenv("STUDIO_WEB_DIR", raising=False)
        else:
            monkeypatch.setenv("STUDIO_WEB_DIR", str(web))
        runner = JobRunner(JobStore(settings.db_path), settings.jobs_dir, fake_registry())
        settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        return TestClient(create_app(settings=settings, runner=runner))

    return _make


def test_static_files_and_fallback(make_client, web_dir: Path) -> None:
    with make_client(web_dir) as c:
        assert c.get("/").text == "<p>index</p>"
        assert c.get("/_nuxt/app.js").text == "console.log(1)"
        assert c.get("/jobs").text == "<p>jobs</p>"
        assert c.get("/jobs/abc123").text == "<p>shell</p>"  # SPA fallback
        assert c.get("/validate/runs/7").text == "<p>shell</p>"


def test_fallback_uses_index_without_200(make_client, web_dir: Path) -> None:
    (web_dir / "200.html").unlink()
    with make_client(web_dir) as c:
        assert c.get("/nowhere").text == "<p>index</p>"


def test_api_unaffected(make_client, web_dir: Path) -> None:
    with make_client(web_dir) as c:
        assert c.get("/api/health").status_code == 200
        assert c.get("/api/jobs").json() == {"jobs": []}
        assert c.get("/api/no-such-route").status_code == 404
        assert c.post("/api/jobs", json={"kind": "bogus"}).status_code == 422


def test_path_traversal_is_contained(make_client, web_dir: Path) -> None:
    with make_client(web_dir) as c:
        for url in (
            "/../secret.txt",
            "/%2e%2e/secret.txt",
            "/..%2fsecret.txt",
            "/jobs/../../secret.txt",
        ):
            assert "secret" not in c.get(url).text, url


def test_cache_headers(make_client, web_dir: Path) -> None:
    with make_client(web_dir) as c:
        assert "immutable" in c.get("/_nuxt/app.js").headers["cache-control"]
        assert c.get("/").headers["cache-control"] == "no-cache"
        assert c.get("/jobs/abc123").headers["cache-control"] == "no-cache"  # the shell
        assert c.get("/_nuxt/gone.js").status_code == 404  # never the shell


def test_no_static_when_unset(make_client) -> None:
    with make_client(None) as c:
        assert c.get("/").status_code == 404
        assert c.get("/api/health").status_code == 200


def test_bad_web_dir_is_an_error(make_client, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="STUDIO_WEB_DIR"):
        make_client(tmp_path / "missing")


# ── studio openapi ───────────────────────────────────────────────────────────


def test_cli_openapi_prints_schema(tmp_path: Path) -> None:
    import os

    env = {
        **os.environ,
        "STOPTIMES_HOME": str(tmp_path / "h"),
        "ETAVAL_DATA_DIR": str(tmp_path / "d"),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "stoptimes.cli.main", "studio", "openapi"],
        capture_output=True, text=True, env=env, timeout=120, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    schema = json.loads(proc.stdout)
    assert "/api/jobs" in schema["paths"] and "/api/runs" in schema["paths"]
    assert not (tmp_path / "h").exists()
