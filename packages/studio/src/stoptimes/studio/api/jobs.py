"""`/api/jobs…`: list, create, read, cancel, and read the log by byte offset."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from stoptimes.studio.api.deps import current_user, get_runner
from stoptimes.studio.jobs import curve as curves
from stoptimes.studio.jobs import files
from stoptimes.studio.jobs.registry import JobConfigError
from stoptimes.studio.jobs.runner import (
    JobNotFoundError,
    JobRunner,
    JobTerminalError,
    JobUnavailableError,
)
from stoptimes.studio.jobs.store import JobRecord
from stoptimes.studio.schemas import CurveResponse, Job, JobCreate, JobKind, JobList, JobState, Me

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

DEFAULT_LIST_LIMIT = 100
MAX_LIST_LIMIT = 1000
DEFAULT_LOG_LIMIT = 64 * 1024
MAX_LOG_LIMIT = 1024 * 1024

Runner = Annotated[JobRunner, Depends(get_runner)]


class LogChunk(BaseModel):
    offset: int
    text: str
    next_offset: int


def _get(runner: JobRunner, job_id: str) -> JobRecord:
    try:
        return runner.get(job_id)
    except JobNotFoundError:
        raise HTTPException(status_code=404, detail=f"no job {job_id!r}") from None


@router.get("", response_model=JobList)
async def list_jobs(
    runner: Runner,
    kind: JobKind | None = None,
    state: JobState | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_LIST_LIMIT)] = DEFAULT_LIST_LIMIT,
) -> JobList:
    records = runner.store.list(kind=kind, states=(state,) if state else None, limit=limit)
    return JobList(jobs=[runner.to_job(r) for r in records])


@router.post("", response_model=Job, status_code=201)
async def create_job(
    body: JobCreate,
    runner: Runner,
    user: Annotated[Me, Depends(current_user)],
) -> Job:
    try:
        rec = runner.submit(body, started_by=user.name)
    except JobUnavailableError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except JobConfigError as exc:
        raise HTTPException(status_code=422, detail=exc.detail) from None
    return runner.to_job(rec)


@router.get("/{job_id}", response_model=Job)
async def get_job(job_id: str, runner: Runner) -> Job:
    return runner.to_job(_get(runner, job_id))


@router.post("/{job_id}/cancel", response_model=Job)
async def cancel_job(job_id: str, runner: Runner) -> Job:
    _get(runner, job_id)
    try:
        rec = runner.cancel(job_id)
    except JobTerminalError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return runner.to_job(rec)


@router.get("/{job_id}/log", response_model=LogChunk)
async def get_log(
    job_id: str,
    runner: Runner,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=MAX_LOG_LIMIT)] = DEFAULT_LOG_LIMIT,
) -> LogChunk:
    _get(runner, job_id)
    path = runner.job_dir(job_id) / files.LOG_FILENAME
    text, next_offset = files.read_log(path, offset, limit)
    return LogChunk(offset=offset, text=text, next_offset=next_offset)


@router.get("/{job_id}/curve", response_model=CurveResponse)
async def get_curve(job_id: str, runner: Runner) -> CurveResponse:
    """The training curve a job has reported so far (null when it has reported none)."""
    _get(runner, job_id)
    path = runner.job_dir(job_id) / files.EVENTS_FILENAME
    return CurveResponse(curve=curves.read_curve(path))
