"""SQLite job table (`$STOPTIMES_HOME/studio/jobs/jobs.sqlite`).

One row per job. Rows are plain records (`JobRecord`); updates return a new
record rather than mutating the one passed in. Access is serialised with a
lock so the runner's loop and request handlers can share one connection.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from stoptimes.studio.schemas import JobKind, JobProgress, JobState

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    label TEXT,
    config TEXT NOT NULL,
    argv TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    exit_code INTEGER,
    started_by TEXT NOT NULL,
    progress TEXT,
    result TEXT,
    error TEXT,
    pid INTEGER,
    proc_start TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_created ON jobs (created_at);
"""

_COLUMNS = (
    "id", "kind", "state", "label", "config", "argv", "created_at", "started_at",
    "finished_at", "exit_code", "started_by", "progress", "result", "error", "pid",
    "proc_start", "cancel_requested",
)  # fmt: skip


@dataclass(frozen=True)
class JobRecord:
    id: str
    kind: JobKind
    state: JobState
    config: dict[str, Any]
    argv: list[str]
    created_at: datetime
    label: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    exit_code: int | None = None
    started_by: str = "local"
    progress: JobProgress | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    pid: int | None = None
    proc_start: str | None = None
    cancel_requested: bool = False

    def evolve(self, **changes: Any) -> JobRecord:
        return replace(self, **changes)


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _to_row(rec: JobRecord) -> tuple[Any, ...]:
    return (
        rec.id, rec.kind.value, rec.state.value, rec.label, json.dumps(rec.config),
        json.dumps(rec.argv), rec.created_at.isoformat(),
        rec.started_at.isoformat() if rec.started_at else None,
        rec.finished_at.isoformat() if rec.finished_at else None,
        rec.exit_code, rec.started_by,
        rec.progress.model_dump_json() if rec.progress else None,
        json.dumps(rec.result) if rec.result is not None else None,
        rec.error, rec.pid, rec.proc_start, int(rec.cancel_requested),
    )  # fmt: skip


def _from_row(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        id=row["id"],
        kind=JobKind(row["kind"]),
        state=JobState(row["state"]),
        label=row["label"],
        config=json.loads(row["config"]),
        argv=json.loads(row["argv"]),
        created_at=datetime.fromisoformat(row["created_at"]),
        started_at=_dt(row["started_at"]),
        finished_at=_dt(row["finished_at"]),
        exit_code=row["exit_code"],
        started_by=row["started_by"],
        progress=JobProgress.model_validate_json(row["progress"]) if row["progress"] else None,
        result=json.loads(row["result"]) if row["result"] else None,
        error=row["error"],
        pid=row["pid"],
        proc_start=row["proc_start"],
        cancel_requested=bool(row["cancel_requested"]),
    )


class JobStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def save(self, rec: JobRecord) -> JobRecord:
        """Insert the row for `rec.id`, or update it in place."""
        placeholders = ", ".join("?" for _ in _COLUMNS)
        updates = ", ".join(f"{c} = excluded.{c}" for c in _COLUMNS if c != "id")
        sql = (
            f"INSERT INTO jobs ({', '.join(_COLUMNS)}) VALUES ({placeholders}) "  # noqa: S608
            f"ON CONFLICT(id) DO UPDATE SET {updates}"
        )
        with self._lock:
            self._conn.execute(sql, _to_row(rec))
        return rec

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _from_row(row) if row else None

    def list(
        self,
        *,
        kind: JobKind | None = None,
        states: tuple[JobState, ...] | None = None,
        limit: int | None = None,
        newest_first: bool = True,
    ) -> list[JobRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind.value)
        if states:
            clauses.append(f"state IN ({', '.join('?' for _ in states)})")
            params.extend(s.value for s in states)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "DESC" if newest_first else "ASC"
        sql = f"SELECT * FROM jobs {where} ORDER BY created_at {order}, rowid {order}"  # noqa: S608
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_from_row(r) for r in rows]
