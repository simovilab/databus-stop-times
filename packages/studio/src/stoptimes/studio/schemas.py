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


class TrainingCurve(BaseModel):
    """Loss per boosting round (rounds count from 1). `val` is null when no validation days
    were held out. `complete` is false while the fit is still running."""

    metric: str = "mae"
    unit: str = "seconds"
    n_estimators: int | None = None
    rounds: list[int] = Field(default_factory=list)
    train: list[float | None] = Field(default_factory=list)
    val: list[float | None] | None = None
    best_round: int | None = None
    stopped_early: bool = False
    n_rounds: int = 0
    complete: bool = True


class CurveResponse(BaseModel):
    """`GET /api/jobs/{id}/curve` and `GET /api/models/{id}/curve`; `curve` is null when the
    job or model has none (another family, a job not started, an artifact trained before curves)."""

    curve: TrainingCurve | None = None


class CurveMessage(BaseModel):
    """New curve points since the last message (the first message after connecting carries every
    point so far). `points` rows are `[round, train, val]`."""

    type: Literal["curve"] = "curve"
    points: list[list[float | None]]
    metric: str = "mae"
    unit: str = "seconds"
    n_estimators: int | None = None
    final: bool = False
    best_round: int | None = None
    stopped_early: bool = False
    n_rounds: int | None = None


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


# ---------------------------------------------------------------------------
# Phase 3: Train (§4, §6). Saved experiments, options, plan, the `train.run` job.
# ---------------------------------------------------------------------------

#: A saved experiment's name: the file is `$STOPTIMES_HOME/experiments/<name>.yaml` and
#: `Experiment.name` must equal it (it becomes the artifact id).
EXPERIMENT_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._=-]{0,127}$"


class ExperimentSummary(BaseModel):
    name: str
    family: str | None = None
    target: str | None = None
    sources: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    n_features: int = 0
    split_kind: str | None = None
    modified_at: datetime
    valid: bool = True  # False: the file no longer loads; `problem` says why
    problem: str | None = None


class ExperimentList(BaseModel):
    """`GET /api/experiments`, newest first."""

    experiments: list[ExperimentSummary]


class ExperimentDoc(BaseModel):
    """`GET /api/experiments/{name}` and the answer to `PUT`."""

    name: str
    experiment: dict[str, Any]  # `stoptimes.core.contracts.experiment.Experiment` as JSON
    yaml: str  # the file as saved, what `stoptimes train run` takes
    modified_at: datetime


class ExperimentPut(BaseModel):
    """`PUT /api/experiments/{name}` (operator). Validated by the real `Experiment` contract and
    the feature registry; problems come back as a 422 with FastAPI's `detail` list
    (`loc` relative to the experiment, e.g. `["split", "n_folds"]`)."""

    experiment: dict[str, Any]


class DatasetCheck(BaseModel):
    name: str
    found: bool
    where: str | None = None  # "catalog", "dataset dir" or None


class ExperimentPlan(BaseModel):
    """`GET /api/experiments/{name}/plan`: what `stoptimes train run <file> --dry-run` prints,
    plus what a run from Studio would touch. (GET, not POST as §4 says: it changes nothing,
    and viewers may read it.)"""

    plan: dict[str, Any]
    artifact_id: str
    artifact_exists: bool  # a run needs `overwrite` when True
    registry: RegistryInfo
    can_run: bool  # False with an MLflow registry or without the train package
    reason: str | None = None
    datasets: list[DatasetCheck] = Field(default_factory=list)  # best effort


class ParamOption(BaseModel):
    name: str
    default: Any = None
    type_hint: str = ""
    description: str = ""
    tunable: bool = False


class FamilyOption(BaseModel):
    name: str
    description: str = ""
    params: list[ParamOption] = Field(default_factory=list)


class NamedOption(BaseModel):
    name: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)


class TrainOptions(BaseModel):
    """`GET /api/train/options`: what the builder form offers. `available` is False when the
    train package is not installed; the lists are then empty."""

    available: bool
    reason: str | None = None
    targets: list[NamedOption] = Field(default_factory=list)  # free text is also accepted
    families: list[FamilyOption] = Field(default_factory=list)
    baselines: list[NamedOption] = Field(default_factory=list)
    default_baselines: list[str] = Field(default_factory=list)
    features: list[NamedOption] = Field(default_factory=list)
    split_kinds: list[str] = Field(default_factory=lambda: ["time", "trip", "kfold"])
    registry: RegistryInfo
    can_run: bool  # directory registry and train package present
    tracking: bool = False  # STOPTIMES_TRACKING is set on the server


class TrainDataset(BaseModel):
    """One registered frame the builder can train on. A live frame (`data frame --live`) holds
    only some features: `features` lists them. None means the dataset is not restricted here."""

    name: str
    kind: str
    live: bool = False
    features: list[str] | None = None
    date_start: str | None = None
    date_end: str | None = None
    row_count: int | None = None


class TrainDatasets(BaseModel):
    """`GET /api/train/datasets`."""

    datasets: list[TrainDataset]


class TrainRunConfig(BaseModel):
    """The config of a `train.run` job (`POST /api/jobs`). The server copies the saved
    experiment into the job folder and runs `stoptimes train run <copy> --registry <dir> --json`."""

    model_config = {"extra": "forbid"}

    experiment: str = Field(pattern=EXPERIMENT_NAME_PATTERN)
    overwrite: bool = False
    track: bool = False  # log to the server's STOPTIMES_TRACKING; off unless asked


class TrainResult(BaseModel):
    """`Job.result` of a succeeded `train.run` job: the CLI's `--json` line."""

    artifact_id: str
    family: str
    metrics: dict[str, float | None] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Phase 4: Data (§4, §6). Datasets, coverage, diagnosis, recorders, the build jobs.
# ---------------------------------------------------------------------------

#: A catalog dataset name (`stoptimes data add <name>`); also the name a build job registers.
DATASET_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,127}$"
#: A source (agency) id: `<id>.yaml` in `STOPTIMES_SOURCES`.
SOURCE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$"

DatasetKindName = Literal["observations", "arrivals", "static", "frame"]
DatasetFormat = Literal["gtfsrt_json", "gtfsrt_pb", "archive_parquet", "avl_csv"]
ObservationKindName = Literal["vehicle_position", "trip_update"]
SeverityName = Literal["blocker", "degraded", "info"]


class DatasetSummary(BaseModel):
    """One row of the data catalog (`stoptimes.core.catalog.DatasetEntry`)."""

    name: str
    source_id: str | None = None
    kind: DatasetKindName
    location: str  # a path, s3:// URI or feed URL, as registered
    date_start: str | None = None  # as stored by the CLI: an ISO timestamp, or None
    date_end: str | None = None
    row_count: int | None = None  # None when it was not cheap to count
    added_at: datetime
    format: DatasetFormat | None = None  # observations only
    observation_kind: ObservationKindName | None = None  # observations only
    derived_from: dict[str, Any] = Field(default_factory=dict)  # `extra` of arrivals/frame entries


class DatasetList(BaseModel):
    """`GET /api/datasets`, sorted by name."""

    datasets: list[DatasetSummary]


class DayCount(BaseModel):
    """Rows whose timestamp falls on `day` (UTC). One cell of the calendar heatmap."""

    day: str  # YYYY-MM-DD
    rows: int


class TripsMatched(BaseModel):
    """Observed trips that exist in a static feed (`inspect --static`)."""

    matched: int
    total: int
    share: float


class Coverage(BaseModel):
    """What `stoptimes data inspect --json` reports, plus the per-day row counts.

    Which fields are set depends on `kind`: observations fill everything but `tables`;
    `static` fills `tables` and `missing_required`; `arrivals` and `frame` fill rows,
    `date_range` and `per_day`. A field the kind does not have stays None."""

    kind: str  # "static", "arrivals", "frame", or the observation kind
    rows: int | None = None
    date_range: list[str] | None = None  # [first, last] timestamp
    trips_seen: int | None = None
    routes_seen: int | None = None
    usable_timestamp_share: float | None = None
    usable_position_share: float | None = None
    gap_count: int | None = None  # gaps wider than `gap_threshold_s`
    max_gap_s: float | None = None
    trips_matched_static: TripsMatched | None = None  # only when `static` was given
    tables: list[str] = Field(default_factory=list)  # static: tables present
    missing_required: list[str] = Field(default_factory=list)  # static
    note: str | None = None
    per_day: list[DayCount] = Field(default_factory=list)  # ascending by day


class DatasetDetail(BaseModel):
    """`GET /api/datasets/{name}?static=<static dataset>&gap_threshold_s=300`."""

    dataset: DatasetSummary
    coverage: Coverage
    static: str | None = None  # the static dataset trips were matched against
    gap_threshold_s: float
    computed_at: datetime
    cached: bool  # True: served from the cache (same dataset fingerprint and options)
    compute_seconds: float  # how long the (original) computation took


class DatasetRegister(BaseModel):
    """`POST /api/datasets` (operator): the inputs of `stoptimes data add`. Unknown keys are
    rejected; problems come back as 422 with FastAPI's `detail` list."""

    model_config = {"extra": "forbid"}

    name: str = Field(pattern=DATASET_NAME_PATTERN)
    location: str = Field(min_length=1, max_length=2048)  # path, s3:// URI or feed URL
    source: str = Field(pattern=SOURCE_ID_PATTERN)  # --source
    kind: Literal["observations", "arrivals", "static"] = "observations"
    format: DatasetFormat | None = None  # observations only; auto-detected if omitted
    observation_kind: ObservationKindName = "vehicle_position"
    mapping: str | None = Field(default=None, max_length=2048)  # avl_csv column-mapping YAML path
    start_date: str | None = None  # archive_parquet filter (YYYY-MM-DD)
    end_date: str | None = None
    overwrite: bool = False


class Finding(BaseModel):
    """One diagnosis finding (`stoptimes.core.diagnose.models.Finding`)."""

    id: str
    severity: SeverityName
    title: str
    explanation: str
    blocks: str
    recommendation: str
    count: int = 0
    total: int | None = None
    share: float | None = None
    samples: list[str] = Field(default_factory=list)
    detail: dict[str, Any] = Field(default_factory=dict)


class FindingGroup(BaseModel):
    severity: SeverityName
    findings: list[Finding]


class DiagnosisReport(BaseModel):
    """The stored `diagnose --json` report of one run."""

    job_id: str  # the data.diagnose job that produced it
    generated_at: datetime
    window: dict[str, str | None] = Field(default_factory=dict)  # {"from", "to"}
    verdict: str
    verdict_severity: SeverityName
    static_present: bool
    vp_present: bool
    tu_present: bool
    static_tables: list[str] = Field(default_factory=list)
    vp_rows: int = 0
    tu_rows: int = 0
    params: dict[str, Any] = Field(default_factory=dict)
    groups: list[FindingGroup] = Field(default_factory=list)  # blocker, degraded, info order;
    # a severity without findings is left out


class DatasetDiagnosis(BaseModel):
    """`GET /api/datasets/{name}/diagnosis`: the latest stored report, or `report=None`
    ("none yet") with HTTP 200; run a `data.diagnose` job to create one."""

    dataset: str
    report: DiagnosisReport | None = None


class RecorderFeedStats(BaseModel):
    """Counters of one feed from the last recorder run (`FeedRunStats`)."""

    polls: int = 0
    written: int = 0
    skipped_unchanged: int = 0
    errors: int = 0
    last_poll_utc: str | None = None
    last_success_utc: str | None = None
    last_error: str | None = None


class SpoolStats(BaseModel):
    """Size of one local spool (`record status`). Present only when the server knows the spool
    directory (`STUDIO_SPOOL_DIR`)."""

    feed: Literal["vehicle_positions", "trip_updates"]
    rows: int
    oldest_ts: str | None = None
    newest_ts: str | None = None
    bytes: int


class RecorderSummary(BaseModel):
    """One recorder, named as its status file (`<status dir>/<name>.json`)."""

    name: str
    state: str | None = None  # starting | stopped | crashed | whatever the writer set
    updated_at: str | None = None  # `_updated_at_utc` of the status file
    last_poll_utc: str | None = None
    last_poll_age_s: float | None = None  # computed when the status file was written
    has_status: bool = True  # False: a source with an agency file but no status file yet


class RecorderList(BaseModel):
    """`GET /api/recorders`."""

    status_dir: str
    recorders: list[RecorderSummary]


class RecorderStatus(BaseModel):
    """`GET /api/recorders/{name}`: what the status files and spools really hold."""

    summary: RecorderSummary
    run_id: str | None = None
    error: str | None = None
    stopped_reason: str | None = None
    feeds: dict[str, RecorderFeedStats] = Field(default_factory=dict)  # by feed kind
    spools: list[SpoolStats] = Field(default_factory=list)
    spool_error: str | None = None  # a spool exists but could not be read (e.g. locked)
    last_event: str | None = None  # last line of `<name>.events.log`
    raw: dict[str, Any] = Field(default_factory=dict)  # the whole status JSON


class DataOptions(BaseModel):
    """`GET /api/data/options`: what the Data forms offer."""

    sources: list[str]  # agency ids (`<id>.yaml` in the sources search path)
    observations: list[str]  # registered observation datasets
    static: list[str]
    arrivals: list[str]
    frames: list[str]
    formats: list[DatasetFormat]
    kinds: list[DatasetKindName]
    recorder_feeds: list[str]  # feeds `record.compact` accepts
    spool_dir: bool  # True when spool sizes are available
    data_dir: str  # where build jobs write parquet files (never chosen by a client)


_DAY_RANGE = r"^\d{4}-\d{2}-\d{2}:\d{4}-\d{2}-\d{2}$"


class DataArrivalsConfig(BaseModel):
    """Config of a `data.arrivals` job: `stoptimes data arrivals … --register <name> --json`.
    The parquet goes to `<data_dir>/<name>.parquet`; clients never send a path."""

    model_config = {"extra": "forbid"}

    observations: str = Field(pattern=DATASET_NAME_PATTERN)  # registered observations dataset
    static: str = Field(pattern=DATASET_NAME_PATTERN)  # registered static dataset
    source: str = Field(pattern=SOURCE_ID_PATTERN)
    name: str = Field(pattern=DATASET_NAME_PATTERN)  # the arrivals dataset to register
    overwrite: bool = False


class DataFrameConfig(BaseModel):
    """Config of a `data.frame` job. `live=False`: needs `arrivals`. `live=True`: needs
    `train_days`; `arrivals` must be omitted. The result is registered as kind `frame` under
    `name`, which is what an experiment's `data.datasets` names."""

    model_config = {"extra": "forbid"}

    observations: str = Field(pattern=DATASET_NAME_PATTERN)
    static: str = Field(pattern=DATASET_NAME_PATTERN)
    source: str = Field(pattern=SOURCE_ID_PATTERN)
    name: str = Field(pattern=DATASET_NAME_PATTERN)
    arrivals: str | None = Field(default=None, pattern=DATASET_NAME_PATTERN)
    max_stops_ahead: int = Field(default=5, ge=1, le=100)
    keep_unlabeled: bool = False
    overwrite: bool = False
    live: bool = False
    train_days: str | None = Field(default=None, pattern=_DAY_RANGE)  # START:END, inclusive
    val_days: str | None = Field(default=None, pattern=_DAY_RANGE)
    rows_per_day: int | None = Field(default=None, ge=1)
    seed: int = 42
    # live only; None: the CLI's default (30 m), 0: interpolated crossing only
    arrival_radius_m: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class DataDiagnoseConfig(BaseModel):
    """Config of a `data.diagnose` job: `stoptimes diagnose … --json`. The report is stored for
    `GET /api/datasets/{dataset}/diagnosis`. At least one of `dataset`, `trip_updates`, `static`
    is required; the report is stored under `dataset` (else `trip_updates`, else `static`).
    There is no `source`: with one, the CLI would fetch the agency's live feeds."""

    model_config = {"extra": "forbid"}

    dataset: str | None = Field(default=None, pattern=DATASET_NAME_PATTERN)  # vehicle positions
    trip_updates: str | None = Field(default=None, pattern=DATASET_NAME_PATTERN)
    static: str | None = Field(default=None, pattern=DATASET_NAME_PATTERN)
    start: str | None = None  # --from (YYYY-MM-DD or ISO 8601)
    end: str | None = None  # --to
    gap_threshold_s: float = Field(default=300.0, gt=0)
    stale_threshold_s: float = Field(default=120.0, gt=0)
    majority_threshold: float = Field(default=0.5, ge=0, le=1)
    max_samples: int = Field(default=10, ge=1, le=1000)


class RecordCompactConfig(BaseModel):
    """Config of a `record.compact` job: `stoptimes record compact …`. The S3 endpoint is the
    server's own (mc alias / environment); clients can only choose the alias and bucket."""

    model_config = {"extra": "forbid"}

    feeds: list[Literal["mbta_vp", "bucr_navsat"]] = Field(default_factory=list, max_length=2)
    since: str | None = None  # ISO date, inclusive
    until: str | None = None
    dry_run: bool = False
    force: bool = False
    workers: int | None = Field(default=None, ge=1, le=64)
    alias: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
    bucket: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9.\-]{2,62}$")


class DiagnoseResult(BaseModel):
    """`Job.result` of a succeeded `data.diagnose` job (the full report is stored separately)."""

    dataset: str
    verdict: str
    verdict_severity: SeverityName
    counts: dict[str, int] = Field(default_factory=dict)  # findings by severity


class BuildResult(BaseModel):
    """`Job.result` of `data.arrivals` / `data.frame`: the CLI's `--json` summary. Fields a
    command does not report stay None (the live frame has no `observations`/`arrivals`)."""

    source: str
    observations: int | None = None
    arrivals: int | None = None
    rows: int | None = None  # data.frame
    labeled_rows: int | None = None  # data.frame, not live
    by_method: dict[str, int] = Field(default_factory=dict)  # data.arrivals
    train_rows: int | None = None  # data.frame --live
    val_rows: int | None = None
    train_days: int | None = None
    val_days: int | None = None
    skipped: Any = None
    assets: str | None = None
    asset_sha256: dict[str, str] = Field(default_factory=dict)
    out: str
    registered: str | None = None


# ---------------------------------------------------------------------------
# Adding agencies and datasets from the UI: agency files, feed check, static GTFS by upload/URL.
# ---------------------------------------------------------------------------


class SourceDoc(BaseModel):
    """`GET/POST/PUT /api/sources/{name}`: the parsed agency file and its YAML text. A viewer
    gets `headers` and `auth` values hidden and no YAML (they can hold API keys)."""

    name: str
    config: dict[str, Any]
    yaml: str | None = None
    modified_at: datetime
    redacted: bool = False


class SourcesCapability(BaseModel):
    """Whether agency files can be written through the API, and where they live."""

    can_edit: bool
    directory: str
    reason: str | None = None


class FeedCheckRequest(BaseModel):
    """`POST /api/sources/check` (operator): fetch a URL and report what it is."""

    model_config = {"extra": "forbid"}

    url: str = Field(min_length=1, max_length=2048)
    kind: Literal["realtime", "static"] | None = None  # a hint about what to try first


class RealtimeFindings(BaseModel):
    format: Literal["json", "pb"]
    version: str | None = None
    header_timestamp: datetime | None = None
    age_s: float | None = None
    entities: int
    counts: dict[str, int]  # vehicle_positions, trip_updates, alerts
    sample_route_ids: list[str] = Field(default_factory=list)


class StaticFindings(BaseModel):
    size_bytes: int
    members: int
    tables: list[str]
    missing_required: list[str]


class FeedCheck(BaseModel):
    """What a URL returned. Nothing is stored."""

    host: str
    status: int
    content_type: str | None = None
    size_bytes: int
    kind: Literal["gtfs_realtime", "gtfs_static", "unknown"]
    recognised: bool
    summary: str
    realtime: RealtimeFindings | None = None
    static: StaticFindings | None = None


class DatasetFetch(BaseModel):
    """`POST /api/datasets/fetch` (operator): download a static GTFS zip and register it."""

    model_config = {"extra": "forbid"}

    name: str = Field(pattern=DATASET_NAME_PATTERN)
    source: str = Field(pattern=SOURCE_ID_PATTERN)
    url: str = Field(min_length=1, max_length=2048)
    overwrite: bool = False
