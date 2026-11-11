"""The job contract shared by the API, the web UI and the terminal UI.

docs/UI_DESIGN.md §3.3 and §4. Change this file first when the contract
changes; both UIs are generated from or typed against it.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class JobKind(StrEnum):
    TRAIN_RUN = "train.run"
    DATA_ARRIVALS = "data.arrivals"
    DATA_FRAME = "data.frame"
    DATA_DIAGNOSE = "data.diagnose"
    RECORD_COMPACT = "record.compact"
    VAL_REPLAY = "val.replay"
    VAL_WALK_FORWARD = "val.walk_forward"
    VAL_FIGURES = "val.figures"
    MODELS_PUBLISH = "models.publish"


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    LOST = "lost"


TERMINAL_STATES = frozenset(
    {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED, JobState.LOST}
)


class JobCreate(BaseModel):
    """`POST /api/jobs`. The server builds the command line; clients never send one."""

    kind: JobKind
    config: dict[str, Any] = Field(default_factory=dict)
    label: str | None = Field(default=None, max_length=120)


class JobProgress(BaseModel):
    stage: str
    done: int | None = None
    total: int | None = None


class Job(BaseModel):
    id: str
    kind: JobKind
    state: JobState
    label: str | None = None
    config: dict[str, Any]
    argv: list[str]
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    exit_code: int | None = None
    started_by: str = "local"
    progress: JobProgress | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    log_bytes: int = 0


class JobList(BaseModel):
    jobs: list[Job]


# Messages on `WS /api/jobs/{id}/stream?offset=<bytes>`.


class LogMessage(BaseModel):
    type: Literal["log"] = "log"
    offset: int
    text: str


class StateMessage(BaseModel):
    type: Literal["state"] = "state"
    job: Job


class ProgressMessage(BaseModel):
    type: Literal["progress"] = "progress"
    progress: JobProgress
