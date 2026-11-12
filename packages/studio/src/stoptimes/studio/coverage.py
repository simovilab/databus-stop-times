"""Coverage of one catalog dataset: what `stoptimes data inspect` reports, plus per-day rows.

Observations use the same readers and `build_coverage_report` as `inspect_dataset`, on the one
frame that is also counted per day. Arrivals and frames only have a timestamp column read.
Nothing here invents a metric: every number is a count or share of the data itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from stoptimes.core.catalog.inspect import build_coverage_report
from stoptimes.core.catalog.models import DatasetEntry, DatasetKind
from stoptimes.core.contracts.data import ObservationKind
from stoptimes.studio.schemas import Coverage, DayCount

#: The timestamp column of a table-shaped dataset kind.
TIME_COLUMN = {DatasetKind.ARRIVALS: "arrival_time", DatasetKind.FRAME: "vp_ts"}


class CoverageError(RuntimeError):
    """The dataset cannot be read; `status_code` and `detail` go to the client."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _utc(timestamps: pd.Series) -> pd.Series:
    return pd.to_datetime(timestamps, utc=True, errors="coerce").dropna()


def per_day(timestamps: pd.Series) -> list[DayCount]:
    """Rows per UTC day, ascending."""
    counts = _utc(timestamps).dt.floor("D").value_counts().sort_index()
    return [DayCount(day=day.strftime("%Y-%m-%d"), rows=int(n)) for day, n in counts.items()]


def _static_trip_ids(location: str, source_id: str) -> set[str]:
    from stoptimes.core import readers

    loader, _ = readers.read_static(location, source_id)
    return set(loader.trips["trip_id"].astype(str)) if loader is not None else set()


def _static_coverage(entry: DatasetEntry) -> Coverage:
    from stoptimes.core import readers

    _, feed = readers.read_static(entry.location, entry.source_id or "unknown")
    return Coverage(
        kind="static",
        tables=sorted(str(t) for t in feed.tables),
        missing_required=sorted(str(t) for t in feed.missing_required()),
    )


def _table_coverage(entry: DatasetEntry) -> Coverage:
    column = TIME_COLUMN[entry.kind]
    if not Path(entry.location).exists():
        raise CoverageError(409, f"the file {entry.location!r} no longer exists")
    frame = pd.read_parquet(entry.location, columns=[column])
    days = per_day(frame[column])
    stamps = frame[column]
    stamps = stamps if stamps.dtype.kind == "M" else _utc(stamps)
    date_range = [str(stamps.min()), str(stamps.max())] if not stamps.empty else None
    return Coverage(
        kind=entry.kind.value, rows=int(len(frame)), date_range=date_range, per_day=days
    )


def _observation_frame(entry: DatasetEntry, kind: ObservationKind) -> pd.DataFrame:
    from stoptimes.core import readers

    mapping = None
    if entry.extra.get("mapping"):
        mapping = readers.ColumnMapping.model_validate(entry.extra["mapping"])
    return readers.read_observations(
        entry.location,
        format=entry.extra.get("format", "archive_parquet"),
        kind=kind,
        source_id=entry.source_id or "unknown",
        mapping=mapping,
    )


def _observation_coverage(
    entry: DatasetEntry, static: DatasetEntry | None, gap_threshold_s: float
) -> Coverage:
    kind = ObservationKind(entry.extra.get("observation_kind", "vehicle_position"))
    frame = _observation_frame(entry, kind)
    trip_ids = None
    if static is not None:
        trip_ids = _static_trip_ids(static.location, entry.source_id or "unknown")
    report: dict[str, Any] = build_coverage_report(
        frame, kind.value, static_trip_ids=trip_ids, gap_threshold_s=gap_threshold_s
    )
    days = per_day(frame["ts"]) if "ts" in frame.columns else []
    return Coverage.model_validate({"kind": kind.value, **report, "per_day": days})


def compute_coverage(
    entry: DatasetEntry, static: DatasetEntry | None, gap_threshold_s: float
) -> Coverage:
    """Read the dataset and summarise it. Slow on large archives: call it in a thread."""
    try:
        if entry.kind is DatasetKind.STATIC:
            return _static_coverage(entry)
        if entry.kind in TIME_COLUMN:
            return _table_coverage(entry)
        return _observation_coverage(entry, static, gap_threshold_s)
    except CoverageError:
        raise
    except (OSError, ValueError, KeyError, ImportError) as exc:
        raise CoverageError(409, f"cannot read {entry.name!r}: {exc}") from exc
