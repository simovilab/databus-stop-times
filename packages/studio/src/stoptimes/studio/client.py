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
from urllib.parse import quote

import httpx
import websockets
from pydantic import TypeAdapter, ValidationError
from stoptimes.studio.schemas import (
    TERMINAL_STATES,
    CurveMessage,
    CurveResponse,
    DataOptions,
    DatasetDetail,
    DatasetDiagnosis,
    DatasetList,
    DatasetRegister,
    DatasetSummary,
    ExperimentDoc,
    ExperimentList,
    ExperimentPlan,
    ExperimentPut,
    Job,
    JobCreate,
    JobKind,
    JobList,
    JobState,
    LogMessage,
    Me,
    ModelDetail,
    ModelList,
    PinList,
    ProgressMessage,
    PromoteRequest,
    PromoteResult,
    RecorderList,
    RecorderStatus,
    RollbackRequest,
    RollbackResult,
    StateMessage,
    TrainOptions,
)
from stoptimes.val.tui.client import ApiClient
from websockets.exceptions import ConnectionClosed, WebSocketException

DEFAULT_STUDIO_URL = "http://localhost:8020"
DEFAULT_LOG_LIMIT = 65536

StreamMessage = LogMessage | StateMessage | ProgressMessage | CurveMessage
_MESSAGE = TypeAdapter(StreamMessage)


MSG_UNAUTHORIZED = (
    "The server did not accept this client: the token is missing or not accepted. "
    "Set STUDIO_TOKEN to a valid token and restart."
)
MSG_FORBIDDEN = (
    "This token is a viewer: it can look but not change anything. "
    "Ask for an operator token to do this."
)


class StudioError(Exception):
    """A Studio API failure with a message fit to show a user."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class ExperimentRejected(StudioError):
    """A `PUT /api/experiments/{name}` the server refused with problems to fix.

    ``problems`` is ``[(loc, message)]``; ``loc`` is relative to the experiment
    (``("split", "n_folds")``), empty when the problem is not tied to a field.
    """

    def __init__(self, problems: list[tuple[tuple[str, ...], str]]) -> None:
        text = "; ".join(msg for _, msg in problems) or "invalid input"
        super().__init__(f"the server rejected the experiment: {text}", 422)
        self.problems = problems


def _problems(resp: httpx.Response) -> list[tuple[tuple[str, ...], str]]:
    """FastAPI's 422 `detail` as ``(loc, message)`` pairs, `body.experiment` stripped."""
    try:
        detail = resp.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str):
        return [((), detail)]
    out: list[tuple[tuple[str, ...], str]] = []
    for item in detail if isinstance(detail, list) else []:
        if not isinstance(item, dict):
            out.append(((), str(item)))
            continue
        loc = [str(p) for p in item.get("loc", [])]
        if loc[:1] == ["body"]:
            loc = loc[1:]
        if loc[:1] == ["experiment"]:
            loc = loc[1:]
        out.append((tuple(loc), str(item.get("msg", "invalid"))))
    return out or [((), "invalid input")]


def _detail(resp: httpx.Response) -> str | None:
    """The server's `detail` as one plain sentence, if it sent one."""
    try:
        detail = resp.json().get("detail")
    except (ValueError, AttributeError):
        return None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        parts = [str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail]
        return "; ".join(parts) or None
    return None


def _check(resp: httpx.Response) -> None:
    """Raise :class:`StudioError` with a plain-language message for a failed response."""
    code = resp.status_code
    if code < 400:
        return
    detail = _detail(resp)
    if code == 401:
        raise StudioError(MSG_UNAUTHORIZED, code)
    if code == 403:
        raise StudioError(MSG_FORBIDDEN, code)
    if code == 404:
        raise StudioError(detail or "not found", code)
    if code == 409:
        raise StudioError(detail or "the server cannot do that right now", code)
    if code == 422:
        raise StudioError(f"the server rejected the request: {detail or 'invalid input'}", code)
    raise StudioError(f"API error (HTTP {code})", code)


def _clean_token(token: str | None) -> str | None:
    """Strip a token and refuse one that could not be a header value."""
    if token is None:
        return None
    token = token.strip()
    if not token:
        return None
    if not token.isascii() or not token.isprintable() or any(c.isspace() for c in token):
        raise ValueError("the token has characters that are not allowed in a header")
    return token


def describe_error(exc: BaseException) -> str:
    """One-line, traceback-free description of a client failure."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code == 409:
            return "conflict: the job has already finished"
        if code == 404:
            return "not found"
        if code == 401:
            return MSG_UNAUTHORIZED
        if code == 403:
            return MSG_FORBIDDEN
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
        token: Bearer token for a hosted server. Sent as a header only (never in
            a URL) and never shown in full.
        retry_delay: Seconds to wait before a stream reconnect.
        max_retries: Consecutive failed reconnects before giving up.
    """

    def __init__(
        self,
        api_url: str | None = None,
        token: str | None = None,
        *,
        retry_delay: float = 1.0,
        max_retries: int = 5,
    ) -> None:
        super().__init__(api_url or os.environ.get("STUDIO_API_URL") or DEFAULT_STUDIO_URL)
        self.retry_delay = retry_delay
        self.max_retries = max_retries
        self._token = _clean_token(token)
        if self._token:
            self._client.headers["Authorization"] = f"Bearer {self._token}"

    def __repr__(self) -> str:
        shown = f"set, ends {self._token[-4:]}" if self._token else "none"
        return f"StudioClient({self.api_url!r}, token={shown})"

    @property
    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"} if self._token else {}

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

    async def get_job_curve(self, job_id: str) -> CurveResponse:
        """GET /api/jobs/{id}/curve."""
        resp = await self._client.get(f"/api/jobs/{job_id}/curve")
        _check(resp)
        return CurveResponse.model_validate(resp.json())

    async def get_model_curve(self, artifact_id: str) -> CurveResponse:
        """GET /api/models/{id}/curve."""
        resp = await self._client.get(f"/api/models/{quote(artifact_id, safe='')}/curve")
        _check(resp)
        return CurveResponse.model_validate(resp.json())

    async def capabilities(self) -> dict[str, Any]:
        """GET /api/capabilities."""
        resp = await self._client.get("/api/capabilities")
        resp.raise_for_status()
        return resp.json()

    async def me(self) -> Me:
        """GET /api/me (401 without a good token in token mode)."""
        resp = await self._client.get("/api/me")
        _check(resp)
        return Me.model_validate(resp.json())

    # ── Models and pins ──────────────────────────────────────────────────────

    async def list_models(
        self,
        source: str | None = None,
        route: str | None = None,
        family: str | None = None,
        refresh: bool = False,
    ) -> ModelList:
        """GET /api/models."""
        params: dict[str, Any] = {
            k: v for k, v in (("source", source), ("route", route), ("family", family)) if v
        }
        if refresh:
            params["refresh"] = "true"
        resp = await self._client.get("/api/models", params=params)
        _check(resp)
        return ModelList.model_validate(resp.json())

    async def get_model(self, artifact_id: str) -> ModelDetail:
        """GET /api/models/{id}."""
        resp = await self._client.get(f"/api/models/{quote(artifact_id, safe='')}")
        _check(resp)
        return ModelDetail.model_validate(resp.json())

    async def list_pins(self, source: str | None = None) -> PinList:
        """GET /api/pins."""
        resp = await self._client.get("/api/pins", params={"source": source} if source else None)
        _check(resp)
        return PinList.model_validate(resp.json())

    async def promote(self, artifact_id: str, source: str, pin: str, confirm: str) -> PromoteResult:
        """POST /api/models/{id}/promote (operator; 409 when it cannot promote)."""
        body = PromoteRequest(source=source, pin=pin, confirm=confirm)
        resp = await self._client.post(
            f"/api/models/{quote(artifact_id, safe='')}/promote", json=body.model_dump(mode="json")
        )
        _check(resp)
        return PromoteResult.model_validate(resp.json())

    async def rollback(self, source: str, pin: str, confirm: str) -> RollbackResult:
        """POST /api/pins/rollback (operator)."""
        body = RollbackRequest(source=source, pin=pin, confirm=confirm)
        resp = await self._client.post("/api/pins/rollback", json=body.model_dump(mode="json"))
        _check(resp)
        return RollbackResult.model_validate(resp.json())

    # ── Experiments and training ─────────────────────────────────────────────

    @staticmethod
    def _experiment_path(name: str) -> str:
        return f"/api/experiments/{quote(name, safe='')}"

    async def list_experiments(self) -> ExperimentList:
        """GET /api/experiments."""
        resp = await self._client.get("/api/experiments")
        _check(resp)
        return ExperimentList.model_validate(resp.json())

    async def get_experiment(self, name: str) -> ExperimentDoc:
        """GET /api/experiments/{name}."""
        resp = await self._client.get(self._experiment_path(name))
        _check(resp)
        return ExperimentDoc.model_validate(resp.json())

    async def put_experiment(self, name: str, experiment: dict[str, Any]) -> ExperimentDoc:
        """PUT /api/experiments/{name} (operator); :class:`ExperimentRejected` on a 422."""
        body = ExperimentPut(experiment=experiment)
        resp = await self._client.put(
            self._experiment_path(name), json=body.model_dump(mode="json")
        )
        if resp.status_code == 422:
            raise ExperimentRejected(_problems(resp))
        _check(resp)
        return ExperimentDoc.model_validate(resp.json())

    async def delete_experiment(self, name: str) -> None:
        """DELETE /api/experiments/{name} (operator, 204)."""
        _check(await self._client.delete(self._experiment_path(name)))

    async def plan_experiment(self, name: str) -> ExperimentPlan:
        """GET /api/experiments/{name}/plan."""
        resp = await self._client.get(f"{self._experiment_path(name)}/plan")
        _check(resp)
        return ExperimentPlan.model_validate(resp.json())

    async def train_options(self) -> TrainOptions:
        """GET /api/train/options."""
        resp = await self._client.get("/api/train/options")
        _check(resp)
        return TrainOptions.model_validate(resp.json())

    # ── Data and recorders ───────────────────────────────────────────────────

    async def list_datasets(self) -> DatasetList:
        """GET /api/datasets."""
        resp = await self._client.get("/api/datasets")
        _check(resp)
        return DatasetList.model_validate(resp.json())

    async def get_dataset(
        self, name: str, static: str | None = None, gap_threshold_s: float = 300.0
    ) -> DatasetDetail:
        """GET /api/datasets/{name}: coverage (slow on a large archive; the server caches it)."""
        params: dict[str, Any] = {"gap_threshold_s": gap_threshold_s}
        if static:
            params["static"] = static
        resp = await self._client.get(f"/api/datasets/{quote(name, safe='')}", params=params)
        _check(resp)
        return DatasetDetail.model_validate(resp.json())

    async def dataset_diagnosis(self, name: str) -> DatasetDiagnosis:
        """GET /api/datasets/{name}/diagnosis; ``report`` is None when none was run yet."""
        resp = await self._client.get(f"/api/datasets/{quote(name, safe='')}/diagnosis")
        _check(resp)
        return DatasetDiagnosis.model_validate(resp.json())

    async def register_dataset(self, body: DatasetRegister) -> DatasetSummary:
        """POST /api/datasets (operator): 409 when the name is taken, 422 for bad input."""
        resp = await self._client.post(
            "/api/datasets", json=body.model_dump(mode="json", exclude_none=True)
        )
        _check(resp)
        return DatasetSummary.model_validate(resp.json())

    async def remove_dataset(self, name: str) -> None:
        """DELETE /api/datasets/{name} (operator, 204): the catalog entry only."""
        _check(await self._client.delete(f"/api/datasets/{quote(name, safe='')}"))

    async def data_options(self) -> DataOptions:
        """GET /api/data/options."""
        resp = await self._client.get("/api/data/options")
        _check(resp)
        return DataOptions.model_validate(resp.json())

    async def list_recorders(self) -> RecorderList:
        """GET /api/recorders."""
        resp = await self._client.get("/api/recorders")
        _check(resp)
        return RecorderList.model_validate(resp.json())

    async def get_recorder(self, name: str) -> RecorderStatus:
        """GET /api/recorders/{name}."""
        resp = await self._client.get(f"/api/recorders/{quote(name, safe='')}")
        _check(resp)
        return RecorderStatus.model_validate(resp.json())

    # ── Job stream ───────────────────────────────────────────────────────────

    def _job_ws_url(self, job_id: str, offset: int) -> str:
        base = self.api_url.replace("https://", "wss://").replace("http://", "ws://")
        return f"{base}/api/jobs/{job_id}/stream?offset={offset}"

    async def stream_job(self, job_id: str, offset: int = 0) -> AsyncIterator[StreamMessage]:
        """Yield typed stream messages until the job reaches a terminal state.

        A dropped socket is reopened from the last received byte offset. After
        ``max_retries`` consecutive failures :class:`StudioError` is raised.
        """
        failures = 0
        while True:
            terminal = False
            try:
                async with websockets.connect(
                    self._job_ws_url(job_id, offset), additional_headers=self._auth_headers
                ) as ws:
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
