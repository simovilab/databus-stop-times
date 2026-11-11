"""The studio API: the val API app, unchanged, plus the studio routes.

`create_app()` starts from `stoptimes.val.api.app.create_app()` so every val
route keeps its path and behaviour (docs/UI_DESIGN.md §2 rule 4, §4), swaps
val's CORS origins for studio's, adds the job, capability and identity
routes, and runs the job runner for the app's lifetime.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from stoptimes.studio.api import jobs as jobs_api
from stoptimes.studio.api import meta as meta_api
from stoptimes.studio.api import stream as stream_api
from stoptimes.studio.config import StudioSettings, get_settings
from stoptimes.studio.jobs.registry import Registry, default_registry
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.jobs.store import JobStore
from stoptimes.studio.static import mount_web, web_dir_from_env
from stoptimes.val.api.app import create_app as create_val_app
from stoptimes.val.api.runs import RunManager

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def build_runner(
    settings: StudioSettings, registry: Registry | None = None, **kwargs: Any
) -> JobRunner:
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    return JobRunner(
        JobStore(settings.db_path),
        settings.jobs_dir,
        registry if registry is not None else default_registry(),
        max_heavy=settings.max_heavy_jobs,
        max_light=settings.max_light_jobs,
        **kwargs,
    )


def _use_studio_cors(app: FastAPI, origins: tuple[str, ...]) -> None:
    """Replace the val app's CORS middleware (ETAVAL_CORS_ORIGINS) with studio's."""
    app.user_middleware = [m for m in app.user_middleware if m.cls is not CORSMiddleware]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def _with_runner_lifespan(app: FastAPI, runner: JobRunner) -> None:
    """Run the job runner inside whatever lifespan the val app already has."""
    inner = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(the_app: Any) -> AsyncIterator[Any]:
        async with inner(the_app) as state:
            app.state.job_runner = runner
            await runner.start()
            try:
                yield state
            finally:
                await runner.stop()

    app.router.lifespan_context = lifespan


def create_app(
    *,
    settings: StudioSettings | None = None,
    runner: JobRunner | None = None,
    run_manager: RunManager | None = None,
    sources_dir: str | Path | None = None,
) -> FastAPI:
    """Build the studio app. Pass `runner` (e.g. with a test registry) to override the default."""
    settings = settings if settings is not None else get_settings()
    runner = runner if runner is not None else build_runner(settings)

    app = create_val_app(run_manager=run_manager, sources_dir=sources_dir)
    app.title = "stoptimes studio API"
    app.description = "Validation routes (unchanged) plus studio jobs (docs/UI_DESIGN.md)."
    _use_studio_cors(app, settings.cors_origins)
    app.include_router(jobs_api.router)
    app.include_router(stream_api.router)
    app.include_router(meta_api.router)
    _with_runner_lifespan(app, runner)
    web_dir = web_dir_from_env()
    if web_dir is not None:
        mount_web(app, web_dir)  # last: a catch-all must not shadow API routes
    return app


def main() -> None:
    """Run the studio API with uvicorn, using the studio settings."""
    settings = get_settings()
    if settings.host not in LOOPBACK_HOSTS:
        # §5: a non-loopback bind needs hosted-mode tokens, which arrive in phase 2.
        raise SystemExit(
            f"studio refuses to bind to {settings.host}: only local mode (127.0.0.1) "
            "is supported until hosted-mode tokens exist (docs/UI_DESIGN.md §5)"
        )
    uvicorn.run(
        "stoptimes.studio.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
    )
