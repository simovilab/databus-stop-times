"""Async client for the Studio API (docs/UI_DESIGN.md §4).

Extends the validation client so every existing val call keeps working, and adds
the job, capability and identity endpoints. Typed with the models in
:mod:`stoptimes.studio.schemas`.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
import websockets
from pydantic import TypeAdapter, ValidationError
from stoptimes.studio.schemas import (
    TERMINAL_STATES,
    Job,
    JobCreate,
    JobKind,
    JobList,
    JobState,
    LogMessage,
    ProgressMessage,
    StateMessage,
)
from stoptimes.val.tui.client import ApiClient
from websockets.exceptions import ConnectionClosed, WebSocketException

DEFAULT_STUDIO_URL = "http://localhost:8020"
DEFAULT_LOG_LIMIT = 65536

StreamMessage = LogMessage | StateMessage | ProgressMessage
_MESSAGE = TypeAdapter(StreamMessage)


class StudioError(Exception):
    """A Studio API failure with a message fit to show a user."""


def describe_error(exc: BaseException) -> str:
    """One-line, traceback-free description of a client failure."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code == 409:
            return "conflict: the job has already finished"
        if code == 404:
            return "not found"
        if code in (401, 403):
            return f"not allowed (HTTP {code})"
        return f"API error (HTTP {code})"
    if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
        return "cannot reach the Studio API"
    if isinstance(exc, httpx.TimeoutException):
        return "the Studio API timed out"
    if isinstance(exc, StudioError):
        return str(exc)
    if isinstance(exc, httpx.HTTPError | OSError | WebSocketException):
        return f"connection problem: {exc.__class__.__name__}"
    return f"{exc.__class__.__name__}: {exc}"


class StudioClient(ApiClient):
    """Val client plus the Studio job API.

    Args:
        api_url: Base URL; falls back to ``$STUDIO_API_URL`` then
            ``http://localhost:8020``.
        retry_delay: Seconds to wait before a stream reconnect.
        max_retries: Consecutive failed reconnects before giving up.
    """

    def __init__(
        self,
        api_url: str | None = None,
        *,
        retry_delay: float = 1.0,
        max_retries: int = 5,
    ) -> None:
        super().__init__(
            api_url or os.environ.get("STUDIO_API_URL") or DEFAULT_STUDIO_URL
        )
        self.retry_delay = retry_delay
        self.max_retries = max_retries

    # ── Jobs ─────────────────────────────────────────────────────────────────

    async def list_jobs(
        self,
        kind: JobKind | str | None = None,
        state: JobState | str | None = None,
        limit: int = 50,
    ) -> JobList:
        """GET /api/jobs."""
        params: dict[str, Any] = {"limit": limit}
        if kind is not None:
            params["kind"] = str(kind)
        if state is not None:
            params["state"] = str(state)
        resp = await self._client.get("/api/jobs", params=params)
        resp.raise_for_status()
        return JobList.model_validate(resp.json())

    async def create_job(
        self,
        kind: JobKind | str,
        config: dict[str, Any] | None = None,
        label: str | None = None,
    ) -> Job:
        """POST /api/jobs (201)."""
        body = JobCreate(kind=JobKind(kind), config=config or {}, label=label)
        resp = await self._client.post("/api/jobs", json=body.model_dump(mode="json"))
        resp.raise_for_status()
        return Job.model_validate(resp.json())

    async def get_job(self, job_id: str) -> Job:
        """GET /api/jobs/{id}."""
        resp = await self._client.get(f"/api/jobs/{job_id}")
        resp.raise_for_status()
        return Job.model_validate(resp.json())

    async def cancel_job(self, job_id: str) -> Job:
        """POST /api/jobs/{id}/cancel; HTTP 409 if already finished."""
        resp = await self._client.post(f"/api/jobs/{job_id}/cancel")
        resp.raise_for_status()
        return Job.model_validate(resp.json())

    async def get_job_log(
        self, job_id: str, offset: int = 0, limit: int = DEFAULT_LOG_LIMIT
    ) -> dict[str, Any]:
        """GET /api/jobs/{id}/log -> ``{offset, text, next_offset}``."""
        resp = await self._client.get(
            f"/api/jobs/{job_id}/log", params={"offset": offset, "limit": limit}
        )
        resp.raise_for_status()
        return resp.json()

    # ── Capabilities and identity ────────────────────────────────────────────

    async def capabilities(self) -> dict[str, Any]:
        """GET /api/capabilities."""
        resp = await self._client.get("/api/capabilities")
        resp.raise_for_status()
        return resp.json()

    async def me(self) -> dict[str, Any]:
        """GET /api/me."""
        resp = await self._client.get("/api/me")
        resp.raise_for_status()
        return resp.json()

    # ── Job stream ───────────────────────────────────────────────────────────

    def _job_ws_url(self, job_id: str, offset: int) -> str:
        base = self.api_url.replace("https://", "wss://").replace("http://", "ws://")
        return f"{base}/api/jobs/{job_id}/stream?offset={offset}"

    async def stream_job(
        self, job_id: str, offset: int = 0
    ) -> AsyncIterator[StreamMessage]:
        """Yield typed stream messages until the job reaches a terminal state.

        A dropped socket is reopened from the last received byte offset. After
        ``max_retries`` consecutive failures :class:`StudioError` is raised.
        """
        failures = 0
        while True:
            terminal = False
            try:
                async with websockets.connect(self._job_ws_url(job_id, offset)) as ws:
                    async for raw in ws:
                        msg = self._parse(raw)
                        if msg is None:
                            continue
                        failures = 0
                        if isinstance(msg, LogMessage):
                            offset = msg.offset + len(msg.text.encode())
                        elif isinstance(msg, StateMessage):
                            terminal = msg.job.state in TERMINAL_STATES
                        yield msg
                if terminal:
                    return
                failures += 1  # closed cleanly but the job is not finished
            except (ConnectionClosed, OSError, WebSocketException):
                if terminal:
                    return
                failures += 1
            if failures > self.max_retries:
                raise StudioError("lost the job stream and could not reconnect")
            await asyncio.sleep(self.retry_delay)

    @staticmethod
    def _parse(raw: str | bytes) -> StreamMessage | None:
        try:
            return _MESSAGE.validate_python(json.loads(raw), strict=False)
        except (ValueError, ValidationError):
            return None
