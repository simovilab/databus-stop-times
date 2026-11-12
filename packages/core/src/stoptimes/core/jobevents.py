"""Structured progress for Studio jobs, with no dependencies.

A Studio job runs with `STOPTIMES_JOB_EVENTS` naming a file; `emit` appends one JSON line
`{"stage": ..., "done": ..., "total": ...}` to it, the shape Studio reads as job progress.
Without that variable (every plain CLI run) it does nothing. It never raises: progress is a
convenience, never a reason for a training run to fail.
"""

from __future__ import annotations

import json
import os

EVENTS_ENV = "STOPTIMES_JOB_EVENTS"


def emit(stage: str, done: int | None = None, total: int | None = None, **extra: object) -> None:
    """Append a progress event for `stage` (optionally `done` of `total`) to the events file.

    `extra` keys ride along on the same line (a training curve batch, for example); readers
    that only want progress ignore them."""
    path = os.environ.get(EVENTS_ENV, "").strip()
    if not path:
        return
    try:
        line = json.dumps({"stage": stage, "done": done, "total": total, **extra})
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:  # noqa: BLE001 - progress must never break the run
        return
