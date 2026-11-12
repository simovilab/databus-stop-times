"""Data: the registered datasets, and the typed remove confirmation."""

from __future__ import annotations

from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import DatasetSummary
from stoptimes.studio.tui.screens_actions import TypedConfirmModal
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static


class RemoveDatasetModal(TypedConfirmModal):
    """Remove the catalog entry. Confirm by typing the dataset name."""

    TITLE_TEXT = "Remove dataset"
    ACTION_LABEL = "Remove"

    def __init__(self, name: str) -> None:
        super().__init__()
        self.dataset = name

    def expected(self) -> str:
        return self.dataset

    def change_text(self) -> str:
        return (
            f"This removes [b]{self.dataset}[/b] from the catalog only.\n"
            "The files stay where they are; you can register them again."
        )

    async def perform(self) -> str:
        await self.app.client.remove_dataset(self.dataset)  # type: ignore[attr-defined]
        return self.dataset

    def result_text(self, result: str) -> str:
        return f"Done. {result} is no longer in the catalog (its files were not touched)."


def date_range(entry: DatasetSummary) -> str:
    start, end = (d[:10] if d else None for d in (entry.date_start, entry.date_end))
    if start is None and end is None:
        return "-"
    return f"{start or '?'} to {end or '?'}"


def rows_label(count: int | None) -> str:
    return "-" if count is None else f"{count:,}"


class DataScreen(Screen):
    """The data catalog. Enter opens a dataset."""

    BINDINGS = [
        Binding("enter", "open", "Open"),
        Binding("n", "register", "Register"),
        Binding("d", "remove", "Remove"),
        Binding("b", "build", "Build"),
        Binding("c", "recorders", "Recorders"),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.datasets: list[DatasetSummary] = []
        self._first_show = True

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("DATA  datasets", id="filter-line", classes="micro-label")
        yield DataTable(id="datasets-table", cursor_type="row", zebra_stripes=False)
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(DataTable).add_columns("Name", "Kind", "Format", "Dates", "Rows")
        self.action_refresh()

    def on_screen_resume(self) -> None:
        if self._first_show:  # on_mount has just loaded
            self._first_show = False
            return
        self.action_refresh()

    def action_refresh(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="datasets-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            data = await self.app.client.list_datasets()  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cannot load datasets: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        count = (
            f"{len(data.datasets)} dataset(s)" if data.datasets else "no datasets: n registers one"
        )
        status.update(count)
        status.set_classes("")
        self._fill(data.datasets)

    def _fill(self, rows: list[DatasetSummary]) -> None:
        table = self.query_one(DataTable)
        keep = self._selected_name()
        self.datasets = rows
        table.clear()
        for d in rows:
            table.add_row(
                d.name, d.kind, d.format or "-", date_range(d), rows_label(d.row_count), key=d.name
            )
        for index, d in enumerate(rows):
            if d.name == keep:
                table.move_cursor(row=index)
                break

    def _selected(self) -> DatasetSummary | None:
        row = self.query_one(DataTable).cursor_row
        return self.datasets[row] if self.datasets and 0 <= row < len(self.datasets) else None

    def _selected_name(self) -> str | None:
        found = self._selected()
        return found.name if found else None

    def action_open(self) -> None:
        found = self._selected()
        if found is not None:
            from stoptimes.studio.tui.screens_dataset import DatasetScreen

            self.app.push_screen(DatasetScreen(found.name))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        self.action_open()

    def action_register(self) -> None:
        if self.app.require_operator():  # type: ignore[attr-defined]
            from stoptimes.studio.tui.screens_data_register import RegisterScreen

            self.app.push_screen(RegisterScreen())

    def action_remove(self) -> None:
        found = self._selected()
        if found is not None and self.app.require_operator():  # type: ignore[attr-defined]
            self.app.push_screen(RemoveDatasetModal(found.name), self._after_remove)

    def _after_remove(self, result: object | None) -> None:
        if result is not None:
            self.action_refresh()

    def action_build(self) -> None:
        from stoptimes.studio.tui.screens_data_build import BuildScreen

        self.app.push_screen(BuildScreen())

    def action_recorders(self) -> None:
        from stoptimes.studio.tui.screens_recorder import RecorderScreen

        self.app.push_screen(RecorderScreen())
