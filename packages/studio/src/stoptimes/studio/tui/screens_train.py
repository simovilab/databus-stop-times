"""Train: the saved experiments, and the typed delete confirmation."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import ExperimentSummary, TrainOptions
from stoptimes.studio.tui import fmt
from stoptimes.studio.tui.screens_actions import TypedConfirmModal
from stoptimes.studio.tui.screens_plan import block_reason, run_experiment
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static


class DeleteExperimentModal(TypedConfirmModal):
    """Delete the experiment file. Confirm by typing its name."""

    TITLE_TEXT = "Delete experiment"
    ACTION_LABEL = "Delete"

    def __init__(self, name: str) -> None:
        super().__init__()
        self.exp = name

    def expected(self) -> str:
        return self.exp

    def change_text(self) -> str:
        return (
            f"This deletes the saved experiment [b]{self.exp}[/b].\n"
            "Artifacts it already trained are not touched."
        )

    async def perform(self) -> str:
        await self.app.client.delete_experiment(self.exp)  # type: ignore[attr-defined]
        return self.exp

    def result_text(self, result: str) -> str:
        return f"Done. {result} is deleted."


def data_label(e: ExperimentSummary) -> str:
    return ", ".join([*e.sources, *e.datasets]) or "-"


class TrainScreen(Screen):
    """Saved experiments, newest first. Enter opens one in the builder."""

    BINDINGS = [
        Binding("enter", "open", "Open"),
        Binding("n", "new", "New"),
        Binding("d", "delete", "Delete"),
        Binding("p", "plan", "Plan"),
        Binding("t", "run", "Run"),
        Binding("R", "runs", "Training runs"),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.experiments: list[ExperimentSummary] = []
        self.options: TrainOptions | None = None
        self._first_show = True

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("TRAIN  experiments", id="filter-line", classes="micro-label")
        yield DataTable(id="experiments-table", cursor_type="row", zebra_stripes=False)
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(DataTable).add_columns(
            "Name", "Family", "Target", "Data", "Features", "Split", "Modified"
        )
        self.action_refresh()

    def on_screen_resume(self) -> None:
        if self._first_show:  # on_mount has just loaded
            self._first_show = False
            return
        self.action_refresh()

    def action_refresh(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="experiments-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        client = self.app.client  # type: ignore[attr-defined]
        try:
            self.options = await client.train_options()
        except Exception:  # noqa: BLE001 - the list does not depend on the options
            self.options = None
        try:
            data = await client.list_experiments()
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cannot load experiments: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        block = block_reason(None, self.options)
        if block is None and self.options is not None and not self.options.can_run:
            block = "Runs are off here: this server cannot run training."
        count = (
            f"{len(data.experiments)} experiment(s)"
            if data.experiments
            else ("no experiments yet: n creates one")
        )
        status.update(f"{count}. {block}" if block else count)
        status.set_classes("status-warn" if block else "")
        self._fill(data.experiments)

    def _fill(self, rows: list[ExperimentSummary]) -> None:
        table = self.query_one(DataTable)
        keep = self._selected_name()
        self.experiments = rows
        table.clear()
        for e in rows:
            if e.valid:
                cells: list[Any] = [
                    e.name, e.family or "-", e.target or "-", data_label(e), str(e.n_features),
                    e.split_kind or "-", fmt.day(e.modified_at),
                ]  # fmt: skip
            else:
                problem = f"invalid: {e.problem or 'does not load'}"
                cells = [Text(c, style="dim") for c in (e.name, "-", "-", problem, "-", "-", "-")]
                cells[6] = Text(fmt.day(e.modified_at), style="dim")
            table.add_row(*cells, key=e.name)
        for index, e in enumerate(rows):
            if e.name == keep:
                table.move_cursor(row=index)
                break

    def _selected(self) -> ExperimentSummary | None:
        table = self.query_one(DataTable)
        row = table.cursor_row
        return (
            self.experiments[row] if self.experiments and 0 <= row < len(self.experiments) else None
        )

    def _selected_name(self) -> str | None:
        found = self._selected()
        return found.name if found else None

    # Actions -----------------------------------------------------------------

    def action_open(self) -> None:
        found = self._selected()
        if found is None:
            return
        if not found.valid:
            self.notify(
                f"{found.name} does not load: {found.problem or 'invalid'}", severity="warning"
            )
            return
        from stoptimes.studio.tui.screens_builder import BuilderScreen

        self.app.push_screen(BuilderScreen(found.name))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        self.action_open()

    def action_new(self) -> None:
        if not self.app.require_operator():  # type: ignore[attr-defined]
            return
        from stoptimes.studio.tui.screens_builder import BuilderScreen

        self.app.push_screen(BuilderScreen(None))

    def action_delete(self) -> None:
        found = self._selected()
        if found is not None and self.app.require_operator():  # type: ignore[attr-defined]
            self.app.push_screen(DeleteExperimentModal(found.name), self._after_delete)

    def _after_delete(self, result: object | None) -> None:
        if result is not None:
            self.action_refresh()

    def action_plan(self) -> None:
        found = self._selected()
        if found is not None and found.valid:
            from stoptimes.studio.tui.screens_plan import PlanScreen

            self.app.push_screen(PlanScreen(found.name))

    def action_run(self) -> None:
        found = self._selected()
        if found is None or not found.valid:
            return
        reason = block_reason(None, self.options)
        if reason:
            self.notify(reason, severity="warning")
            return
        run_experiment(self.app, found.name, None, self.options)

    def action_runs(self) -> None:
        from stoptimes.studio.tui.screens_train_runs import TrainRunsScreen

        self.app.push_screen(TrainRunsScreen())
