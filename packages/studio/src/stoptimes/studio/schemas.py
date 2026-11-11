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


# ---------------------------------------------------------------------------
# Phase 2: access control (§5) and Models (§4, §6).
# ---------------------------------------------------------------------------


class Role(StrEnum):
    VIEWER = "viewer"  # every GET and WebSocket read
    OPERATOR = "operator"  # everything


class AuthMode(StrEnum):
    LOCAL = "local"  # loopback, no login, the caller is an operator
    TOKEN = "token"  # hosted: `Authorization: Bearer <token>` from STUDIO_TOKENS_FILE


class Me(BaseModel):
    """`GET /api/me`. In token mode a missing or unknown token is a 401, not a `Me`."""

    name: str
    role: Role
    auth: AuthMode = AuthMode.LOCAL


#: WebSocket clients cannot set headers from a browser, so they offer two subprotocols:
#: this marker and the token itself. The server accepts with the marker only.
WS_BEARER_SUBPROTOCOL = "studio.bearer"

#: Tokens are URL-safe so they are valid in a subprotocol header.
TOKEN_PATTERN = r"^[A-Za-z0-9_-]{24,128}$"


class HorizonScoreOut(BaseModel):
    horizon_min_s: int
    horizon_max_s: int | None = None
    n: int
    mae_s: float
    rmse_s: float | None = None
    median_ae_s: float | None = None


class PinRef(BaseModel):
    source: str
    pin: str


class ModelSummary(BaseModel):
    """One row of `GET /api/models`; the same facts as `stoptimes models list --json`."""

    artifact_id: str
    family: str
    scope: str  # ScopeLevel value
    source_id: str | None = None
    routes: list[str] = Field(default_factory=list)
    metric: float | None = None  # metrics["test_mae_seconds"]
    created: datetime
    pinned_as: list[PinRef] = Field(default_factory=list)


class RegistryInfo(BaseModel):
    uri: str
    kind: Literal["directory", "mlflow"]
    #: Promote and rollback edit agency profiles and need a directory registry, as in the CLI.
    can_promote: bool
    reason: str | None = None


class ModelList(BaseModel):
    registry: RegistryInfo
    models: list[ModelSummary]
    skipped: list[str] = Field(default_factory=list)  # "<name>: <why>" for unreadable artifacts


class ModelDetail(BaseModel):
    """`GET /api/models/{artifact_id}`: the summary plus what the card is built from."""

    summary: ModelSummary
    target: str
    format: str
    features: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    data: dict[str, Any] = Field(default_factory=dict)  # DataWindow
    provenance: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float | None] = Field(default_factory=dict)
    scores_by_horizon: list[HorizonScoreOut] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    card: str | None = None  # raw markdown of card.md, None when there is none
    location: str  # registry.describe(artifact_id)
    registry: RegistryInfo


class Pin(BaseModel):
    """The same facts as `stoptimes models pins --json`, plus whether the artifact exists."""

    source: str
    pin: str  # "global", "route:<id>", "route:<id>/<direction>", "trip:<id>"
    artifact_id: str | None = None
    promotions: int = 0
    can_rollback: bool = False  # promotions >= 2
    previous_artifact_id: str | None = None  # what a rollback would restore
    artifact_exists: bool = True


class PinList(BaseModel):
    """`GET /api/pins?source=<id>`; without `source`, every agency profile that exists."""

    sources: list[str]  # agency profiles found in the profile directory
    pins: list[Pin]


class PromoteRequest(BaseModel):
    """`POST /api/models/{artifact_id}/promote`. Operator only."""

    source: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    pin: str = Field(pattern=r"^(global|route:[^/\s]+(/[01])?|trip:\S+)$")
    confirm: str  # must equal the artifact id (the typed confirmation of §5)


class PromoteResult(BaseModel):
    """The CLI's `models promote --json` output."""

    artifact_id: str
    pin: str
    source: str
    profile_path: str
    history_path: str
    promotions_for_pin: int


class RollbackRequest(BaseModel):
    """`POST /api/pins/rollback`. Operator only."""

    source: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    pin: str = Field(pattern=r"^(global|route:[^/\s]+(/[01])?|trip:\S+)$")
    confirm: str  # must equal the pin key


class RollbackResult(BaseModel):
    """The CLI's `models rollback --json` output, plus the CLI's warning if it printed one."""

    pin: str
    source: str
    restored_artifact_id: str
    profile_path: str
    history_path: str
    warning: str | None = None
