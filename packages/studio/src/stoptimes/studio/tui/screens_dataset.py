"""One dataset: summary, coverage with a per-day sparkline, the latest diagnosis."""

from __future__ import annotations

from rich.markup import escape
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import DatasetDetail, DatasetDiagnosis, DatasetSummary, JobKind
from stoptimes.studio.tui import data_render
from stoptimes.studio.tui.screens_data import date_range, rows_label
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static


def diagnose_config(entry: DatasetSummary) -> dict[str, str] | None:
    """The `data.diagnose` config for this dataset, or None when its kind has no diagnosis."""
    if entry.kind == "static":
        return {"static": entry.name}
    if entry.kind != "observations":
        return None
    key = "trip_updates" if entry.observation_kind == "trip_update" else "dataset"
    return {key: entry.name}


def summary_text(entry: DatasetSummary) -> str:
    lines = [
        f"[b]{escape(entry.name)}[/b]  {entry.kind}  {entry.format or ''}".rstrip(),
        f"source {entry.source_id or '-'}   dates {date_range(entry)}   "
        f"rows {rows_label(entry.row_count)}   added {entry.added_at:%Y-%m-%d}",
        f"location {escape(entry.location)}",
    ]
    if entry.derived_from:
        lines.append(
            "derived from " + escape(", ".join(f"{k}={v}" for k, v in entry.derived_from.items()))
        )
    return "\n".join(lines)


class DatasetScreen(Screen):
    """Summary, coverage and diagnosis of one dataset."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("g", "diagnose", "Diagnose"),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(self, name: str) -> None:
        super().__init__()
        self.dataset = name
        self.entry: DatasetSummary | None = None
        self._starting = False
        self._first_show = True

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Static(f"DATASET  {escape(self.dataset)}", classes="micro-label")
            yield Static("loading...", id="ds-summary")
            yield Static("COVERAGE", classes="micro-label")
            yield DataTable(id="coverage-table", show_header=False, cursor_type="none")
            yield Static("", id="ds-spark")
            yield Static("", id="ds-spark-caption")
            yield Static("DIAGNOSIS", classes="micro-label")
            yield Static("loading...", id="ds-diagnosis")
            yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#coverage-table", DataTable).add_columns("what", "value")
        self.action_refresh()

    def on_screen_resume(self) -> None:
        if self._first_show:  # on_mount has just loaded
            self._first_show = False
        else:  # back from a job: the diagnosis may be new
            self.run_worker(self._load_diagnosis(), exclusive=True, group="ds-diagnosis")

    def action_refresh(self) -> None:
        self.run_worker(self._load_coverage(), exclusive=True, group="ds-coverage")
        self.run_worker(self._load_diagnosis(), exclusive=True, group="ds-diagnosis")

    async def _load_coverage(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            detail = await self.app.client.get_dataset(self.dataset)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cannot load coverage: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        status.update("")
        self._show_detail(detail)

    def _show_detail(self, detail: DatasetDetail) -> None:
        self.entry = detail.dataset
        self.query_one("#ds-summary", Static).update(summary_text(detail.dataset))
        table = self.query_one("#coverage-table", DataTable)
        table.clear()
        for label, value in data_render.coverage_rows(detail.coverage):
            table.add_row(label, value)
        table.styles.height = max(1, table.row_count)
        per_day = detail.coverage.per_day
        self.query_one("#ds-spark", Static).update(data_render.sparkline(per_day))
        caption = data_render.spark_caption(per_day)
        age = "cached" if detail.cached else f"computed in {detail.compute_seconds:.1f}s"
        self.query_one("#ds-spark-caption", Static).update(f"{caption}   ({age})")

    async def _load_diagnosis(self) -> None:
        out = self.query_one("#ds-diagnosis", Static)
        try:
            diag: DatasetDiagnosis = await self.app.client.dataset_diagnosis(self.dataset)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            out.update(f"cannot load the diagnosis: {describe_error(exc)}")
            out.set_classes("status-err")
            return
        out.set_classes("")
        out.update(data_render.diagnosis_markup(diag.report))

    def action_diagnose(self) -> None:
        if self._starting or not self.app.require_operator():  # type: ignore[attr-defined]
            return
        config = diagnose_config(self.entry) if self.entry else None
        if self.entry is None:
            self.notify("The dataset has not loaded yet.", severity="warning")
        elif config is None:
            self.notify(f"A {self.entry.kind} dataset has no diagnosis.", severity="warning")
        else:
            self._starting = True
            self.run_worker(self._start(config), exclusive=True, group="ds-diagnose")

    async def _start(self, config: dict[str, str]) -> None:
        try:
            job = await self.app.client.create_job(  # type: ignore[attr-defined]
                JobKind.DATA_DIAGNOSE, config, f"diagnose {self.dataset}"
            )
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._starting = False
            self.notify(f"Not started: {describe_error(exc)}", severity="error")
            return
        self._starting = False
        from stoptimes.studio.tui.screens_jobs import JobDetailScreen

        self.app.push_screen(JobDetailScreen(job))
