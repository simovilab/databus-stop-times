"""Shared request dependencies."""

from __future__ import annotations

from fastapi import HTTPException, Request, WebSocket
from stoptimes.studio.jobs.runner import JobRunner

LOCAL_USER = {"name": "local", "role": "operator"}


def runner_from(app_state: object) -> JobRunner:
    runner = getattr(app_state, "job_runner", None)
    if runner is None:
        raise HTTPException(status_code=503, detail="the job runner is not running")
    return runner


def get_runner(request: Request) -> JobRunner:
    return runner_from(request.app.state)


def get_ws_runner(websocket: WebSocket) -> JobRunner:
    return runner_from(websocket.app.state)


def current_user() -> dict[str, str]:
    """Phase 1 is local mode only: every caller is the local operator (§5)."""
    return dict(LOCAL_USER)
