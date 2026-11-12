"""Display helpers for jobs: state styling, durations, timestamps."""

from __future__ import annotations

from datetime import UTC, datetime

from rich.text import Text
from stoptimes.studio.schemas import CurveMessage, Job, JobProgress, JobState, TrainingCurve

STATE_CLASS: dict[JobState, str] = {
    JobState.QUEUED: "status-warn",
    JobState.RUNNING: "status-ok",
    JobState.SUCCEEDED: "status-ok",
    JobState.FAILED: "status-err",
    JobState.CANCELLED: "status-warn",
    JobState.LOST: "status-err",
}

# Same palette as styles.tcss ($et-accent, $et-warn, $et-err).
_STATE_COLOUR = {"status-ok": "#2fd67b", "status-warn": "#e0b040", "status-err": "#e06060"}


def state_text(state: JobState) -> Text:
    return Text(state.value, style=_STATE_COLOUR[STATE_CLASS[state]])


def duration(job: Job, now: datetime | None = None) -> str:
    """Elapsed run time as ``1h02m`` / ``3m07s`` / ``12s``; ``-`` if not started."""
    if job.started_at is None:
        return "-"
    end = job.finished_at
    if end is None:
        end = now or datetime.now(UTC if job.started_at.tzinfo else None)
    secs = max(0, int((end - job.started_at).total_seconds()))
    hours, rem = divmod(secs, 3600)
    mins, sec = divmod(rem, 60)
    if hours:
        return f"{hours}h{mins:02d}m"
    if mins:
        return f"{mins}m{sec:02d}s"
    return f"{sec}s"


def started(job: Job) -> str:
    return job.started_at.strftime("%Y-%m-%d %H:%M:%S") if job.started_at else "-"


def progress_line(progress: JobProgress | None) -> str:
    if progress is None:
        return "progress: -"
    if progress.done is not None and progress.total:
        pct = 100 * progress.done / progress.total
        return f"progress: {progress.stage}  {progress.done}/{progress.total} ({pct:.0f}%)"
    if progress.done is not None:
        return f"progress: {progress.stage}  {progress.done}"
    return f"progress: {progress.stage}"


def curve_line(curve: TrainingCurve | None) -> str:
    """One line for a training curve: round, train and validation loss, best round, how it ended."""
    if curve is None or not curve.rounds:
        return ""
    last = len(curve.rounds) - 1
    cap = f"/{curve.n_estimators}" if curve.n_estimators else ""
    parts = [
        f"round {curve.rounds[last]}{cap}",
        f"train {curve.metric} {seconds(curve.train[last])}",
    ]
    if curve.val is not None:
        parts.append(f"val {seconds(curve.val[last])}")
        if curve.best_round is not None:
            best = curve.val[curve.best_round - 1] if curve.best_round <= len(curve.val) else None
            parts.append(f"best {seconds(best)} at round {curve.best_round}")
    if curve.complete:
        parts.append("stopped early" if curve.stopped_early else "all rounds fitted")
    return "  ".join(parts) + f"  ({curve.unit})"


def merge_curve(curve: TrainingCurve | None, message: CurveMessage) -> TrainingCurve:
    """The curve after applying one stream message (points already held are not repeated)."""
    base = curve or TrainingCurve(complete=False)
    seen = set(base.rounds)
    rows = [r for r in message.points if int(r[0]) not in seen]  # type: ignore[arg-type]
    has_val = base.val is not None or any(r[2] is not None for r in rows)
    rounds = [*base.rounds, *(int(r[0]) for r in rows)]  # type: ignore[arg-type]
    return TrainingCurve(
        metric=message.metric,
        unit=message.unit,
        n_estimators=message.n_estimators or base.n_estimators,
        rounds=rounds,
        train=[*base.train, *(r[1] for r in rows)],
        val=[*(base.val or [None] * len(base.rounds)), *(r[2] for r in rows)] if has_val else None,
        best_round=message.best_round if message.final else base.best_round,
        stopped_early=message.stopped_early if message.final else base.stopped_early,
        n_rounds=len(rounds),
        complete=message.final or base.complete,
    )


# ── Models ───────────────────────────────────────────────────────────────────

_BLOCKS = "▏▎▍▌▋▊▉█"


def bar(value: float | None, top: float, width: int = 24) -> str:
    """A horizontal unicode bar scaled so `top` fills `width` cells."""
    if value is None or top <= 0:
        return ""
    cells = max(0.0, min(1.0, value / top)) * width
    full, frac = divmod(cells, 1)
    tail = _BLOCKS[int(frac * len(_BLOCKS))] if frac >= 1 / len(_BLOCKS) and full < width else ""
    return "█" * int(full) + tail


def seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def day(when: datetime | None) -> str:
    return when.strftime("%Y-%m-%d") if when else "-"


def horizon_label(low: int, high: int | None) -> str:
    """`0-1m`, `5-10m`, `30m+` from second bounds."""
    lo = f"{low / 60:g}"
    if high is None:
        return f"{lo}m+"
    return f"{lo}-{high / 60:g}m"


def routes_label(scope: str, routes: list[str], limit: int = 3) -> str:
    if not routes:
        return scope
    shown = ",".join(routes[:limit]) + (f" +{len(routes) - limit}" if len(routes) > limit else "")
    return f"{scope}: {shown}"
