"""The Recorder area's reads (docs/UI_DESIGN.md §4): status files, events and spool sizes.

The recorder is a service run by the host; this only reads what it leaves behind: the
`<status dir>/<name>.json` snapshot, the last line of `<name>.events.log`, and, when the server
is given `STUDIO_SPOOL_DIR`, the size of each spool (`record status` does the same).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from stoptimes.core.config import sources_search_path
from stoptimes.studio.config import spool_dir
from stoptimes.studio.data_service import DataError
from stoptimes.studio.schemas import (
    SOURCE_ID_PATTERN,
    RecorderFeedStats,
    RecorderList,
    RecorderStatus,
    RecorderSummary,
    SpoolStats,
)

NO_RECORD = "the record package (stoptimes.record) is not installed on this server"
_TAIL_BYTES = 8192


def _status_module() -> Any:
    try:
        from stoptimes.record import status
    except ImportError:
        raise DataError(503, NO_RECORD) from None
    return status


def _agency_ids() -> set[str]:
    found: set[str] = set()
    for directory in sources_search_path(os.environ.get("STOPTIMES_SOURCES")):
        if Path(directory).is_dir():
            found.update(p.stem for p in Path(directory).glob("*.yaml"))
    return found


def _summary(name: str, raw: dict[str, Any]) -> RecorderSummary:
    age = raw.get("last_poll_age_s")
    return RecorderSummary(
        name=name,
        state=_text(raw.get("state")),
        updated_at=_text(raw.get("_updated_at_utc")),
        last_poll_utc=_text(raw.get("last_poll_utc")),
        last_poll_age_s=float(age) if isinstance(age, int | float) else None,
        has_status=bool(raw),
    )


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def list_recorders() -> RecorderList:
    status = _status_module()
    directory = status.default_status_dir()
    named = (
        {p.stem for p in directory.glob("*.json") if p.is_file()} if directory.is_dir() else set()
    )
    names = sorted(named | _agency_ids())
    return RecorderList(
        status_dir=str(directory),
        recorders=[_summary(n, status.read(n) if n in named else {}) for n in names],
    )


def _feeds(raw: dict[str, Any]) -> dict[str, RecorderFeedStats]:
    stats = raw.get("stats")
    if not isinstance(stats, dict):
        return {}
    feeds: dict[str, RecorderFeedStats] = {}
    for kind, value in stats.items():
        try:
            feeds[str(kind)] = RecorderFeedStats.model_validate(value)
        except ValidationError:
            continue  # the whole status stays available under `raw`
    return feeds


def _last_event(directory: Path, name: str) -> str | None:
    try:
        with open(directory / f"{name}.events.log", "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - _TAIL_BYTES))
            lines = fh.read().decode("utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"(events log unreadable: {exc})"
    return lines[-1] if lines else None


def _spools(name: str, directory: Path) -> tuple[list[SpoolStats], str | None]:
    """Spool sizes per feed; an unreadable spool (e.g. locked by the recorder) is reported."""
    from stoptimes.core.contracts.source import FeedKind
    from stoptimes.record.recorder import spool_path_for
    from stoptimes.record.storage.spool import Spool
    from stoptimes.record.storage.tu_spool import TripUpdateSpool

    out: list[SpoolStats] = []
    for kind, cls, label in (
        (FeedKind.VEHICLE_POSITIONS, Spool, "vehicle_positions"),
        (FeedKind.TRIP_UPDATES, TripUpdateSpool, "trip_updates"),
    ):
        path = Path(spool_path_for(directory, name, kind))
        if not path.exists():
            continue
        try:
            stats = cls(str(path), must_exist=True).stats()
        except Exception as exc:  # noqa: BLE001 - duckdb errors have no common base class
            return out, f"{label} spool unreadable ({type(exc).__name__}: {exc})"
        out.append(
            SpoolStats(
                feed=label,  # type: ignore[arg-type]
                rows=int(stats["rows"]),
                oldest_ts=_text(stats.get("oldest_ts")),
                newest_ts=_text(stats.get("newest_ts")),
                bytes=int(stats["bytes"]),
            )
        )
    return out, None


def recorder_status(name: str) -> RecorderStatus:
    if not re.fullmatch(SOURCE_ID_PATTERN, name):
        raise DataError(404, f"no recorder named {name!r}")
    status = _status_module()
    raw = status.read(name)
    if not raw and name not in _agency_ids():
        raise DataError(404, f"no recorder named {name!r}")
    spools: list[SpoolStats] = []
    spool_error: str | None = None
    directory = spool_dir()
    if directory is not None:
        spools, spool_error = _spools(name, directory)
    return RecorderStatus(
        summary=_summary(name, raw),
        run_id=_text(raw.get("run_id")),
        error=_text(raw.get("error")),
        stopped_reason=_text(raw.get("stopped_reason")),
        feeds=_feeds(raw),
        spools=spools,
        spool_error=spool_error,
        last_event=_last_event(status.default_status_dir(), name),
        raw=raw,
    )
