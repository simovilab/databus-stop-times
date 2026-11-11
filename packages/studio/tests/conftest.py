"""Fixtures: tmp STOPTIMES_HOME/ETAVAL_DATA_DIR and a registry whose builders run a fake command."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from stoptimes.core.config import reset_config
from stoptimes.studio.config import StudioSettings, get_settings
from stoptimes.studio.jobs.registry import (
    BuildContext,
    BuiltCommand,
    JobSpec,
    default_registry,
    with_spec,
)
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.jobs.store import JobRecord, JobStore
from stoptimes.studio.schemas import TERMINAL_STATES, JobKind

FAKE_COMMAND = Path(__file__).with_name("fake_command.py")
HEAVY_KIND = JobKind.VAL_REPLAY
LIGHT_KIND = JobKind.VAL_FIGURES


def fake_builder(config: Mapping[str, Any], ctx: BuildContext) -> BuiltCommand:
    return BuiltCommand(
        argv=[sys.executable, str(FAKE_COMMAND), json.dumps(dict(config))], config=dict(config)
    )


def fake_registry() -> dict[JobKind, JobSpec]:
    registry = with_spec(default_registry(), JobSpec(HEAVY_KIND, heavy=True, builder=fake_builder))
    return with_spec(registry, JobSpec(LIGHT_KIND, heavy=False, builder=fake_builder))


@pytest.fixture(autouse=True)
def studio_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "home"
    monkeypatch.setenv("STOPTIMES_HOME", str(home))
    monkeypatch.setenv("ETAVAL_DATA_DIR", str(tmp_path / "val-data"))
    registry_vars = ("STOPTIMES_REGISTRY", "STOPTIMES_MODEL_REGISTRY_DIR", "MODEL_REGISTRY_DIR")
    for name in ("STOPTIMES_MLFLOW", "STOPTIMES_TRACKING", *registry_vars):
        monkeypatch.delenv(name, raising=False)
    studio_vars = ("STUDIO_HOST", "STUDIO_PORT", "STUDIO_CORS_ORIGINS", "STUDIO_MAX_HEAVY_JOBS")
    for name in (*studio_vars, "STUDIO_TOKENS_FILE"):
        monkeypatch.delenv(name, raising=False)
    reset_config()
    yield home
    reset_config()


@pytest.fixture
def settings(studio_env: Path) -> StudioSettings:
    return get_settings()


@pytest.fixture
def make_runner(settings: StudioSettings) -> Callable[..., JobRunner]:
    def _make(**kwargs: Any) -> JobRunner:
        settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        options = {"poll_interval": 0.05, "kill_grace": 1.0, **kwargs}
        return JobRunner(JobStore(settings.db_path), settings.jobs_dir, fake_registry(), **options)

    return _make


@pytest.fixture
async def runner(make_runner: Callable[..., JobRunner]) -> AsyncIterator[JobRunner]:
    the_runner = make_runner()
    await the_runner.start()
    yield the_runner
    await the_runner.stop()
    for rec in the_runner.store.list():
        if rec.state not in TERMINAL_STATES:
            the_runner.cancel(rec.id)


async def wait_for(
    runner: JobRunner, job_id: str, predicate: Callable[[JobRecord], bool], timeout: float = 20
) -> JobRecord:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rec = runner.get(job_id)
        if predicate(rec):
            return rec
        await asyncio.sleep(0.05)
    raise AssertionError(f"timed out waiting on job {job_id}: {runner.get(job_id)}")


async def wait_terminal(runner: JobRunner, job_id: str, timeout: float = 20) -> JobRecord:
    return await wait_for(runner, job_id, lambda r: r.state in TERMINAL_STATES, timeout)
