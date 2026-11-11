"""`val.replay`: build `stoptimes val replay …` from a config of names, not paths.

The archive and the static GTFS are named as registered datasets (the data
catalog, `stoptimes data add`), so a client never hands the server a path
(docs/UI_DESIGN.md §2 rule 5). The output parquet goes in the job folder.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from stoptimes.core.catalog.models import DatasetEntry, DatasetKind
from stoptimes.studio.jobs.registry import CLI_PREFIX, BuildContext, BuiltCommand, JobConfigError

NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,127}$"
PREDICTOR_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:@/\-]{0,255}$"
SCORES_FILENAME = "scores.parquet"
SUMMARY_FILENAME = f"{SCORES_FILENAME}.summary.json"
MAX_RESULT_BYTES = 16 * 1024
TRUNCATED_KEY = "_omitted"

log = logging.getLogger(__name__)


def _check_when(value: str | None) -> str | None:
    """Accept `YYYY-MM-DD` or full ISO 8601, as `stoptimes val replay --from/--to` does."""
    if value is None:
        return None
    try:
        date.fromisoformat(value)
    except ValueError:
        try:
            datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("expected YYYY-MM-DD or an ISO 8601 timestamp") from exc
    return value


class ValReplayConfig(BaseModel):
    """The config of a `val.replay` job. Unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(pattern=NAME_PATTERN, description="Named source, e.g. mbta, bucr")
    archive: str = Field(
        pattern=NAME_PATTERN, description="Registered observations dataset (VehiclePositions)"
    )
    gtfs: str = Field(
        pattern=NAME_PATTERN,
        description="Registered static dataset: a GTFS .zip, or a folder of dated zips",
    )
    archive_tu: str | None = Field(
        default=None, pattern=NAME_PATTERN, description="Registered TripUpdates dataset"
    )
    start: str | None = Field(default=None, description="Window start (--from)")
    end: str | None = Field(default=None, description="Window end (--to)")
    routes: list[str] = Field(default_factory=list, max_length=500)
    predictors: list[str] = Field(default_factory=list, max_length=50)
    seed: int | None = None
    track: bool | None = Field(
        default=None,
        description="Log scores to MLflow: None = server default, False = off",
    )

    @field_validator("start", "end")
    @classmethod
    def _when(cls, value: str | None) -> str | None:
        return _check_when(value)

    @field_validator("routes")
    @classmethod
    def _routes(cls, values: list[str]) -> list[str]:
        return [_checked(v, NAME_PATTERN, "route") for v in values]

    @field_validator("predictors")
    @classmethod
    def _predictors(cls, values: list[str]) -> list[str]:
        return [_checked(v, PREDICTOR_PATTERN, "predictor") for v in values]


def _checked(value: str, pattern: str, what: str) -> str:
    if not re.fullmatch(pattern, value):
        raise ValueError(f"invalid {what} id {value!r}")
    return value


def _dataset(ctx: BuildContext, name: str, kinds: set[DatasetKind], field: str) -> DatasetEntry:
    entry = ctx.dataset_lookup(name)
    if entry is None:
        raise JobConfigError(f"{field}: no registered dataset named {name!r}")
    if entry.kind not in kinds:
        wanted = " or ".join(sorted(k.value for k in kinds))
        raise JobConfigError(f"{field}: dataset {name!r} is {entry.kind.value}, expected {wanted}")
    return entry


def _gtfs_flag(location: str) -> str:
    """A `.zip` is one snapshot (`--gtfs`); anything else is a folder of dated zips."""
    return "--gtfs" if location.lower().endswith(".zip") else "--gtfs-dir"


def build_val_replay(config: Mapping[str, Any], ctx: BuildContext) -> BuiltCommand:
    try:
        cfg = ValReplayConfig.model_validate(dict(config))
    except ValidationError as exc:
        raise JobConfigError(exc.errors(include_url=False, include_context=False)) from exc

    archive = _dataset(ctx, cfg.archive, {DatasetKind.OBSERVATIONS}, "archive")
    static = _dataset(ctx, cfg.gtfs, {DatasetKind.STATIC}, "gtfs")
    argv = [
        *CLI_PREFIX, "val", "replay",
        "--source", cfg.source,
        "--archive", archive.location,
        _gtfs_flag(static.location), static.location,
        "--out", str(Path(ctx.job_dir) / SCORES_FILENAME),
    ]  # fmt: skip
    if cfg.archive_tu is not None:
        tu = _dataset(ctx, cfg.archive_tu, {DatasetKind.OBSERVATIONS}, "archive_tu")
        argv += ["--archive-tu", tu.location]
    if cfg.start is not None:
        argv += ["--from", cfg.start]
    if cfg.end is not None:
        argv += ["--to", cfg.end]
    for route in cfg.routes:
        argv += ["--route", route]
    for predictor in cfg.predictors:
        argv += ["--predictor", predictor]
    if cfg.seed is not None:
        argv += ["--seed", str(cfg.seed)]
    if cfg.track is False:
        argv += ["--track", ""]
    return BuiltCommand(argv=argv, config=cfg.model_dump(mode="json", exclude_defaults=True))


def collect_val_replay(job_dir: Path) -> dict[str, Any] | None:
    """The replay's `scores.parquet.summary.json`, kept small.

    A summary over `MAX_RESULT_BYTES` keeps only its small top-level fields (scalars and
    short values, in order) and lists the dropped keys under `_omitted`.
    """
    path = Path(job_dir) / SUMMARY_FILENAME
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("cannot read %s: %s", path, exc)
        return None
    if not isinstance(summary, dict):
        log.warning("%s is not a JSON object; ignored", path)
        return None
    if len(json.dumps(summary)) <= MAX_RESULT_BYTES:
        return summary
    budget = MAX_RESULT_BYTES // 2
    kept = {k: v for k, v in summary.items() if len(json.dumps(v)) <= budget // 8}
    while len(json.dumps(kept)) > budget and kept:
        kept.popitem()
    omitted = [k for k in summary if k not in kept]
    return {**kept, TRUNCATED_KEY: omitted}
