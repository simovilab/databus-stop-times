"""The training curve of a job, read from its `events.jsonl`.

The trainer appends progress lines carrying `"curve": {"points": [[round, train, val], ...], ...}`
(see `stoptimes.train.curve`). Reading them from byte 0 rebuilds the whole curve, which is what a
page reload or a reconnect needs; reading from a saved offset yields only what is new.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stoptimes.studio.schemas import CurveMessage, TrainingCurve


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _points(raw: Any) -> list[list[float | None]]:
    out: list[list[float | None]] = []
    for row in raw if isinstance(raw, list) else []:
        if isinstance(row, list) and len(row) == 3 and _num(row[0]) is not None:
            out.append([_num(row[0]), _num(row[1]), _num(row[2])])
    return out


def read_new(events_path: Path, offset: int = 0) -> tuple[CurveMessage | None, int]:
    """The curve points appended to the events file after byte `offset`, merged into one message.

    Returns `(message or None, next_offset)`. A half-written last line is left for the next read.
    """
    try:
        with open(events_path, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
    except FileNotFoundError:
        return None, offset
    end = data.rfind(b"\n") + 1
    if end == 0:
        return None, offset
    points: list[list[float | None]] = []
    header: dict[str, Any] = {}
    final: dict[str, Any] = {}
    for line in data[:end].decode("utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        curve = event.get("curve") if isinstance(event, dict) else None
        if not isinstance(curve, dict):
            continue
        points.extend(_points(curve.get("points")))
        header = {k: curve[k] for k in ("metric", "unit", "n_estimators") if k in curve}
        if curve.get("final"):
            final = {k: curve.get(k) for k in ("best_round", "stopped_early", "n_rounds")}
            final["final"] = True
    if not points and not final:
        return None, offset + end
    if isinstance(final.get("n_rounds"), (int, float)) is False:
        final.pop("n_rounds", None)
    try:
        message = CurveMessage(points=points, **header, **final)
    except ValueError:  # a malformed header: drop the batch rather than the stream
        return None, offset + end
    return message, offset + end


def message_to_curve(message: CurveMessage, *, complete: bool) -> TrainingCurve:
    rows = message.points
    has_val = any(r[2] is not None for r in rows)
    return TrainingCurve(
        metric=message.metric,
        unit=message.unit,
        n_estimators=message.n_estimators,
        rounds=[int(r[0]) for r in rows],  # type: ignore[arg-type]
        train=[r[1] for r in rows],
        val=[r[2] for r in rows] if has_val else None,
        best_round=message.best_round,
        stopped_early=message.stopped_early,
        n_rounds=message.n_rounds if message.n_rounds is not None else len(rows),
        complete=complete,
    )


def read_curve(events_path: Path) -> TrainingCurve | None:
    """The curve so far (or complete), or None when the job reported none."""
    message, _ = read_new(events_path, 0)
    if message is None or not message.points:
        return None
    return message_to_curve(message, complete=message.final)
