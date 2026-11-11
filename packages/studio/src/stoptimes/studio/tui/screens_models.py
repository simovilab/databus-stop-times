"""Models: the registry list, filtered by source and family."""

from __future__ import annotations

from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import ModelSummary, RegistryInfo
from stoptimes.studio.tui import fmt
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static


def pinned_label(model: ModelSummary) -> str:
    return ", ".join(f"{p.source}:{p.pin}" for p in model.pinned_as) or "-"


class ModelsScreen(Screen):
    """Every trained model in the registry, with its pins."""

    BINDINGS = [
        Binding("enter", "open_card", "Model card"),
        Binding("f", "cycle_family", "Family"),
        Binding("s", "cycle_source", "Source"),
        Binding("r", "refresh", "Refresh"),
        Binding("P", "open_pins", "Pins"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.models: list[ModelSummary] = []
        self.registry: RegistryInfo | None = None
        self._families: list[str] = []
        self._sources: list[str] = []
        self._family: str | None = None
        self._source: str | None = None
        self._force_refresh = False

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="filter-line", classes="micro-label")
        yield DataTable(id="models-table", cursor_type="row", zebra_stripes=False)
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_columns("Artifact", "Family", "Scope / routes", "MAE s", "Created", "Pinned as")
        self._update_filter_line()
        self.run_worker(self._load_sources(), group="sources")
        self.reload()

    # Filters -----------------------------------------------------------------

    def _update_filter_line(self) -> None:
        self.query_one("#filter-line", Static).update(
            f"MODELS  family: {self._family or 'all'} (f)   source: {self._source or 'all'} (s)"
        )

    @staticmethod
    def _next(options: list[str], current: str | None) -> str | None:
        cycle: list[str | None] = [None, *options]
        index = cycle.index(current) if current in cycle else 0
        return cycle[(index + 1) % len(cycle)]

    def action_cycle_family(self) -> None:
        self._family = self._next(self._families, self._family)
        self._update_filter_line()
        self.reload()

    def action_cycle_source(self) -> None:
        self._source = self._next(self._sources, self._source)
        self._update_filter_line()
        self.reload()

    # Loading -----------------------------------------------------------------

    def action_refresh(self) -> None:
        self._force_refresh = True
        self.reload()

    def reload(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="models-load")

    async def _load_sources(self) -> None:
        try:
            pins = await self.app.client.list_pins()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - the source filter is optional detail
            return
        self._sources = list(pins.sources)

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        refresh, self._force_refresh = self._force_refresh, False
        try:
            data = await self.app.client.list_models(  # type: ignore[attr-defined]
                source=self._source, family=self._family, refresh=refresh
            )
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cannot load models: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        self.registry = data.registry
        self._families = sorted({*self._families, *(m.family for m in data.models)})
        note = f"; {len(data.skipped)} unreadable and skipped" if data.skipped else ""
        status.update(f"{len(data.models)} model(s)  registry: {data.registry.uri}{note}")
        status.set_classes("")
        self._fill(data.models)

    def _fill(self, models: list[ModelSummary]) -> None:
        table = self.query_one(DataTable)
        keep = self._selected_id()
        self.models = models
        table.clear()
        for m in models:
            table.add_row(
                m.artifact_id, m.family, fmt.routes_label(m.scope, m.routes),
                fmt.seconds(m.metric), fmt.day(m.created), pinned_label(m), key=m.artifact_id,
            )  # fmt: skip
        for index, m in enumerate(models):
            if m.artifact_id == keep:
                table.move_cursor(row=index)
                break

    def _selected_id(self) -> str | None:
        table = self.query_one(DataTable)
        if not self.models or table.row_count == 0:
            return None
        row = table.cursor_row
        return self.models[row].artifact_id if 0 <= row < len(self.models) else None

    # Navigation --------------------------------------------------------------

    def action_open_card(self) -> None:
        artifact_id = self._selected_id()
        if artifact_id is not None:
            from stoptimes.studio.tui.screens_card import ModelCardScreen

            self.app.push_screen(ModelCardScreen(artifact_id, self.registry, self._source))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        self.action_open_card()

    def action_open_pins(self) -> None:
        from stoptimes.studio.tui.screens_pins import PinsScreen

        self.app.push_screen(PinsScreen(self.registry, self._source))
