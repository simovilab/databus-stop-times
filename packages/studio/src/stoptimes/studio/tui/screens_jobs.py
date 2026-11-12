"""Jobs table, job detail with a live log, and the cancel confirmation."""

from __future__ import annotations

from rich.text import Text
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import (
    TERMINAL_STATES,
    CurveMessage,
    Job,
    JobState,
    LogMessage,
    ProgressMessage,
    StateMessage,
)
from stoptimes.studio.tui import data_render, fmt
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen, Screen
from textual.widgets import DataTable, Footer, Header, RichLog, Static

STATE_FILTERS: list[JobState | None] = [None, *JobState]
REFRESH_SECONDS = 2.0


class ConfirmScreen(ModalScreen[bool]):
    """Yes/no question; dismisses with a bool."""

    BINDINGS = [
        Binding("y", "answer(True)", "Yes"),
        Binding("n,escape", "answer(False)", "No"),
    ]

    def __init__(self, question: str) -> None:
        super().__init__()
        self._question = question

    def compose(self) -> ComposeResult:
        yield Static(
            f"{self._question}\n\n[b]y[/b] yes   [b]n[/b] no",
            id="confirm-box",
            classes="panel",
        )

    def action_answer(self, value: bool) -> None:
        self.dismiss(value)


class JobsScreen(Screen):
    """Every job, newest first, auto-refreshing."""

    BINDINGS = [
        Binding("enter", "open_job", "Open"),
        Binding("s", "cycle_filter", "State filter"),
        Binding("n", "new_job", "New job"),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._filter_index = 0
        self.jobs: list[Job] = []

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="filter-line", classes="micro-label")
        yield DataTable(id="jobs-table", cursor_type="row", zebra_stripes=False)
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_columns("State", "Kind", "Label", "Started by", "Started", "Duration")
        self._update_filter_line()
        self.refresh_jobs()
        self.set_interval(REFRESH_SECONDS, self.refresh_jobs)

    @property
    def state_filter(self) -> JobState | None:
        return STATE_FILTERS[self._filter_index]

    def _update_filter_line(self) -> None:
        label = self.state_filter.value if self.state_filter else "all"
        self.query_one("#filter-line", Static).update(f"JOBS  state: {label}  (s to change)")

    def action_cycle_filter(self) -> None:
        self._filter_index = (self._filter_index + 1) % len(STATE_FILTERS)
        self._update_filter_line()
        self.refresh_jobs()

    def action_refresh(self) -> None:
        self.refresh_jobs()

    def action_new_job(self) -> None:
        if not self.app.require_operator():  # type: ignore[attr-defined]
            return
        from stoptimes.studio.tui.screens_job_create import JobCreateScreen

        self.app.push_screen(JobCreateScreen())

    def refresh_jobs(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="jobs-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            jobs = (await self.app.client.list_jobs(state=self.state_filter)).jobs  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cannot load jobs: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        status.update(f"{len(jobs)} job(s)")
        status.set_classes("")
        self._fill_table(jobs)

    def _fill_table(self, jobs: list[Job]) -> None:
        table = self.query_one(DataTable)
        keep = self._selected_id()
        self.jobs = jobs
        table.clear()
        for j in jobs:
            table.add_row(
                fmt.state_text(j.state), j.kind.value, j.label or "", j.started_by,
                fmt.started(j), fmt.duration(j), key=j.id,
            )  # fmt: skip
        if keep is not None:
            for index, j in enumerate(jobs):
                if j.id == keep:
                    table.move_cursor(row=index)
                    break

    def _selected_id(self) -> str | None:
        table = self.query_one(DataTable)
        if not self.jobs or table.row_count == 0:
            return None
        row = table.cursor_row
        return self.jobs[row].id if 0 <= row < len(self.jobs) else None

    def action_open_job(self) -> None:
        job_id = self._selected_id()
        job = next((j for j in self.jobs if j.id == job_id), None)
        if job is not None:
            self.app.push_screen(JobDetailScreen(job))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        self.action_open_job()


class JobDetailScreen(Screen):
    """One job: state, progress, live log, result or error."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("c", "cancel_job", "Cancel job"),
        Binding("end", "follow", "Latest"),
    ]

    def __init__(self, job: Job) -> None:
        super().__init__()
        self.job = job
        self._partial = ""
        self._curve = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            yield Static("", id="job-head", classes="panel")
            yield Static("", id="job-progress")
            yield Static("", id="job-curve")
            yield RichLog(id="job-log", wrap=True, markup=False, highlight=False)
            yield Static("", id="job-result")
            yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self._show_job(self.job)
        self.run_worker(self._follow_stream(), exclusive=True, group="job-stream")

    def _show_job(self, job: Job) -> None:
        self.job = job
        head = (
            f"[b]{job.kind.value}[/b]  {job.label or ''}\n"
            f"id {job.id}   by {job.started_by}   started {fmt.started(job)}   "
            f"duration {fmt.duration(job)}"
        )
        self.query_one("#job-head", Static).update(
            Text.from_markup(head).append("\nstate ").append_text(fmt.state_text(job.state))
        )
        self.query_one("#job-progress", Static).update(fmt.progress_line(job.progress))
        result = self.query_one("#job-result", Static)
        if job.error:
            result.update(f"error: {job.error}")
            result.set_classes("status-err")
        elif (text := data_render.result_text(job)) is not None:
            result.update(text)
            result.set_classes("status-ok")
        elif job.result:
            result.update("result: " + ", ".join(f"{k}={v}" for k, v in job.result.items()))
            result.set_classes("status-ok")
        else:
            result.update("")

    def _write_log(self, text: str) -> None:
        log = self.query_one(RichLog)
        # Follow the tail only if the user has not scrolled up.
        at_end = log.scroll_y >= log.max_scroll_y - 1
        data = self._partial + text
        *lines, self._partial = data.split("\n")
        for line in lines:
            log.write(Text(line.rstrip("\r")), scroll_end=at_end)

    def _flush_partial(self) -> None:
        if self._partial:
            self.query_one(RichLog).write(Text(self._partial))
            self._partial = ""

    async def _follow_stream(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            async for msg in self.app.client.stream_job(self.job.id):  # type: ignore[attr-defined]
                if isinstance(msg, LogMessage):
                    self._write_log(msg.text)
                elif isinstance(msg, StateMessage):
                    self._show_job(msg.job)
                elif isinstance(msg, CurveMessage):
                    self._curve = fmt.merge_curve(self._curve, msg)
                    self.query_one("#job-curve", Static).update(fmt.curve_line(self._curve))
                elif isinstance(msg, ProgressMessage):
                    self.query_one("#job-progress", Static).update(fmt.progress_line(msg.progress))
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"log stream stopped: {describe_error(exc)}")
            status.set_classes("status-err")
        self._flush_partial()
        try:
            self._show_job(await self.app.client.get_job(self.job.id))  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - last known state stays on screen
            pass

    def action_follow(self) -> None:
        self.query_one(RichLog).scroll_end(animate=False)

    def action_cancel_job(self) -> None:
        if not self.app.require_operator():  # type: ignore[attr-defined]
            return
        if self.job.state in TERMINAL_STATES:
            self.notify("Job already finished.", severity="warning")
            return
        question = f"Cancel {self.job.kind.value} {self.job.id[:8]}?"
        self.app.push_screen(ConfirmScreen(question), self._after_confirm)

    def _after_confirm(self, confirmed: bool | None) -> None:
        if confirmed:
            self.run_worker(self._cancel(), group="job-cancel")

    async def _cancel(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            job = await self.app.client.cancel_job(self.job.id)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cancel failed: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        status.update("cancel requested")
        status.set_classes("status-warn")
        self._show_job(job)
