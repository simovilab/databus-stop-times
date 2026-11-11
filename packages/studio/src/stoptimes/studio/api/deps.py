"""Shared request dependencies."""

from __future__ import annotations

from fastapi import HTTPException, Request, WebSocket
from stoptimes.studio.auth import user_from_scope
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.schemas import Me


def runner_from(app_state: object) -> JobRunner:
    runner = getattr(app_state, "job_runner", None)
    if runner is None:
        raise HTTPException(status_code=503, detail="the job runner is not running")
    return runner


def get_runner(request: Request) -> JobRunner:
    return runner_from(request.app.state)


def get_ws_runner(websocket: WebSocket) -> JobRunner:
    return runner_from(websocket.app.state)


def current_user(request: Request) -> Me:
    """The caller `auth.AuthMiddleware` authenticated; it runs before every `/api` route."""
    user = user_from_scope(request.scope)
    if user is None:  # only when the app was built without the middleware
        raise HTTPException(
            status_code=401, detail="not authenticated", headers={"WWW-Authenticate": "Bearer"}
        )
    return user
