"""Text rendering for the Data screens: sparkline, coverage rows, diagnosis, job results."""

from __future__ import annotations

from pydantic import ValidationError
from rich.markup import escape
from stoptimes.studio.schemas import (
    BuildResult,
    Coverage,
    DayCount,
    DiagnoseResult,
    DiagnosisReport,
    Finding,
    Job,
    JobKind,
    JobState,
)

_TICKS = "▁▂▃▄▅▆▇█"
SEVERITY_STYLE = {"blocker": "#e06060", "degraded": "#e0b040", "info": "#8aa399"}
MAX_SPARK_WIDTH = 72


def sparkline(per_day: list[DayCount], width: int = MAX_SPARK_WIDTH) -> str:
    """One tick per day (or per bucket of days when there are more days than `width`)."""
    if not per_day:
        return ""
    step = -(-len(per_day) // width)
    buckets = [max(d.rows for d in per_day[i : i + step]) for i in range(0, len(per_day), step)]
    top = max(buckets)
    if top <= 0:
        return _TICKS[0] * len(buckets)
    return "".join(
        _TICKS[min(len(_TICKS) - 1, round(b / top * (len(_TICKS) - 1)))] for b in buckets
    )


def spark_caption(per_day: list[DayCount]) -> str:
    if not per_day:
        return "no per-day counts"
    peak = max(per_day, key=lambda d: d.rows)
    return (
        f"{per_day[0].day} to {per_day[-1].day}  {len(per_day)} day(s)  "
        f"peak {peak.rows:,} on {peak.day}"
    )


def _pct(value: float | None) -> str | None:
    return None if value is None else f"{100 * value:.1f}%"


def coverage_rows(cov: Coverage) -> list[tuple[str, str]]:
    """Label/value pairs for only the fields the API returned."""
    rows: list[tuple[str, str | None]] = [
        ("kind", cov.kind),
        ("rows", None if cov.rows is None else f"{cov.rows:,}"),
        ("date range", " to ".join(cov.date_range) if cov.date_range else None),
        ("trips seen", None if cov.trips_seen is None else f"{cov.trips_seen:,}"),
        ("routes seen", None if cov.routes_seen is None else f"{cov.routes_seen:,}"),
        ("usable timestamps", _pct(cov.usable_timestamp_share)),
        ("usable positions", _pct(cov.usable_position_share)),
        ("gaps", None if cov.gap_count is None else str(cov.gap_count)),
        ("longest gap s", None if cov.max_gap_s is None else f"{cov.max_gap_s:.0f}"),
        ("tables", ", ".join(cov.tables) or None),
        ("missing required", ", ".join(cov.missing_required) or None),
        ("note", cov.note),
    ]
    if cov.trips_matched_static is not None:
        m = cov.trips_matched_static
        rows.append(("trips matched", f"{m.matched}/{m.total} ({100 * m.share:.1f}%)"))
    return [(label, value) for label, value in rows if value is not None]


def finding_lines(f: Finding) -> list[str]:
    count = f"  {f.count}" + (f"/{f.total}" if f.total is not None else "") if f.count else ""
    lines = [f"  [b]{escape(f.title)}[/b]{count}", f"    {escape(f.explanation)}"]
    lines.append(f"    blocks: {escape(f.blocks)}   fix: {escape(f.recommendation)}")
    if f.samples:
        lines.append("    e.g. " + escape(", ".join(f.samples[:3])))
    return lines


def diagnosis_markup(report: DiagnosisReport | None) -> str:
    """The latest report grouped by severity, or the plain "none yet" line."""
    if report is None:
        return "No diagnosis yet. Press g to run one."
    colour = SEVERITY_STYLE[report.verdict_severity]
    lines = [
        f"[{colour}]{report.verdict_severity.upper()}[/]  {escape(report.verdict)}",
        f"run {report.job_id[:8]} at {report.generated_at:%Y-%m-%d %H:%M}",
    ]
    if not report.groups:
        lines.append("No findings.")
    for group in report.groups:
        style = SEVERITY_STYLE[group.severity]
        lines += ["", f"[{style}][b]{group.severity.upper()}[/b] ({len(group.findings)})[/]"]
        for finding in group.findings:
            lines += finding_lines(finding)
    return "\n".join(lines)


def result_text(job: Job) -> str | None:
    """Readable lines for a succeeded data job's result; None for any other job."""
    if job.state is not JobState.SUCCEEDED or not job.result:
        return None
    try:
        if job.kind is JobKind.DATA_DIAGNOSE:
            return _diagnose_text(DiagnoseResult.model_validate(job.result))
        if job.kind in (JobKind.DATA_ARRIVALS, JobKind.DATA_FRAME):
            return _build_text(BuildResult.model_validate(job.result))
    except ValidationError:
        return None
    return None


def _diagnose_text(r: DiagnoseResult) -> str:
    counts = "  ".join(f"{k} {v}" for k, v in r.counts.items()) or "no findings"
    return (
        f"diagnosis of {escape(r.dataset)}: {r.verdict_severity.upper()}  "
        f"{escape(r.verdict)}\n{counts}"
    )


def _build_text(r: BuildResult) -> str:
    facts = {
        "observations": r.observations, "arrivals": r.arrivals, "rows": r.rows,
        "labeled rows": r.labeled_rows, "train rows": r.train_rows, "val rows": r.val_rows,
        "train days": r.train_days, "val days": r.val_days,
    }  # fmt: skip
    parts = [f"{k} {v:,}" for k, v in facts.items() if v is not None]
    lines = [f"built from {escape(r.source)}: " + ("  ".join(parts) or "done")]
    if r.by_method:
        lines.append("by method: " + "  ".join(f"{k} {v:,}" for k, v in r.by_method.items()))
    lines.append(f"written to {escape(r.out)}")
    if r.registered:
        lines.append(f"registered as {escape(r.registered)}")
    return "\n".join(lines)
