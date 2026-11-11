"""Training runs: the jobs of kind `train.run`, with their test error."""

from __future__ import annotations

from pydantic import ValidationError
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import TERMINAL_STATES, Job, JobKind, JobState, TrainResult
from stoptimes.studio.tui import fmt
from stoptimes.studio.tui.screens_jobs import REFRESH_SECONDS, JobDetailScreen
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static

METRIC = "test_mae_seconds"


def train_result(job: Job) -> TrainResult | None:
    """The job's result as a TrainResult, when it succeeded with one."""
    if job.state is not JobState.SUCCEEDED or not job.result:
        return None
    try:
        return TrainResult.model_validate(job.result)
    except ValidationError:
        return None


class TrainRunsScreen(Screen):
    """Every training run, newest first, refreshing while one is active."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("enter", "open_job", "Open"),
        Binding("m", "open_model", "Model card"),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.jobs: list[Job] = []

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("TRAINING RUNS  Enter opens the job   m opens the model", id="filter-line",
                     classes="micro-label")  # fmt: skip
        yield DataTable(id="runs-table", cursor_type="row", zebra_stripes=False)
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(DataTable).add_columns(
            "State", "Experiment", "Started", "Duration", "Test MAE s", "Artifact"
        )
        self.action_refresh()
        self.set_interval(REFRESH_SECONDS, self.action_refresh)

    def action_refresh(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="runs-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            data = await self.app.client.list_jobs(kind=JobKind.TRAIN_RUN, limit=100)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cannot load training runs: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        active = sum(1 for j in data.jobs if j.state not in TERMINAL_STATES)
        status.update(
            f"{len(data.jobs)} training run(s)" + (f", {active} active" if active else "")
            if data.jobs
            else "no training runs yet: t on an experiment starts one"
        )
        status.set_classes("")
        self._fill(data.jobs)

    def _fill(self, jobs: list[Job]) -> None:
        table = self.query_one(DataTable)
        keep = table.cursor_row
        self.jobs = jobs
        table.clear()
        for j in jobs:
            result = train_result(j)
            mae = result.metrics.get(METRIC) if result else None
            table.add_row(
                fmt.state_text(j.state), str(j.config.get("experiment", j.label or "-")),
                fmt.started(j), fmt.duration(j), fmt.seconds(mae),
                result.artifact_id if result else "-",
            )  # fmt: skip
        if 0 <= keep < len(jobs):
            table.move_cursor(row=keep)

    def _selected(self) -> Job | None:
        row = self.query_one(DataTable).cursor_row
        return self.jobs[row] if self.jobs and 0 <= row < len(self.jobs) else None

    def action_open_job(self) -> None:
        job = self._selected()
        if job is not None:
            self.app.push_screen(JobDetailScreen(job))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        self.action_open_job()

    def action_open_model(self) -> None:
        job = self._selected()
        result = train_result(job) if job else None
        if result is None:
            self.notify("Only a succeeded run has a model to open.", severity="warning")
            return
        from stoptimes.studio.tui.screens_card import ModelCardScreen

        self.app.push_screen(ModelCardScreen(result.artifact_id, None, None))
