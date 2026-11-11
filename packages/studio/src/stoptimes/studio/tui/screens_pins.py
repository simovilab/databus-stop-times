"""Pins: which artifact each pin points at, per source, and rollback."""

from __future__ import annotations

from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import Pin, RegistryInfo
from stoptimes.studio.tui import access
from stoptimes.studio.tui.screens_actions import RollbackModal
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static


class PinsScreen(Screen):
    """Pins of one source (or all). `b` rolls the selected pin back."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("s", "cycle_source", "Source"),
        Binding("b", "rollback", "Roll back"),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(self, registry: RegistryInfo | None, source: str | None = None) -> None:
        super().__init__()
        self.registry = registry
        self._source = source
        self._sources: list[str] = []
        self.pins: list[Pin] = []

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="filter-line", classes="micro-label")
        yield DataTable(id="pins-table", cursor_type="row", zebra_stripes=False)
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(DataTable).add_columns("Source", "Pin", "Artifact", "Promotions", "Exists")
        self._update_filter_line()
        self.action_refresh()

    def _update_filter_line(self) -> None:
        self.query_one("#filter-line", Static).update(
            f"PINS  source: {self._source or 'all'} (s)   b rolls back the selected pin"
        )

    def action_cycle_source(self) -> None:
        cycle: list[str | None] = [None, *self._sources]
        index = cycle.index(self._source) if self._source in cycle else 0
        self._source = cycle[(index + 1) % len(cycle)]
        self._update_filter_line()
        self.action_refresh()

    def action_refresh(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="pins-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            data = await self.app.client.list_pins(self._source)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cannot load pins: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        self._sources = list(data.sources)
        status.update(f"{len(data.pins)} pin(s)" if data.pins else "no pins for this source yet")
        status.set_classes("")
        self._fill(data.pins)

    def _fill(self, pins: list[Pin]) -> None:
        table = self.query_one(DataTable)
        keep = table.cursor_row
        self.pins = pins
        table.clear()
        for p in pins:
            table.add_row(
                p.source, p.pin, p.artifact_id or "-", str(p.promotions),
                "yes" if p.artifact_exists else "missing",
            )  # fmt: skip
        if 0 <= keep < len(pins):
            table.move_cursor(row=keep)

    def _selected(self) -> Pin | None:
        table = self.query_one(DataTable)
        row = table.cursor_row
        return self.pins[row] if self.pins and 0 <= row < len(self.pins) else None

    def action_rollback(self) -> None:
        reason = access.registry_block(self.app.me, self.registry)  # type: ignore[attr-defined]
        pin = self._selected()
        if reason is None and pin is not None and not pin.can_rollback:
            reason = "Nothing to roll back to: this pin has fewer than two promotions."
        if reason:
            self.notify(reason, severity="warning")
            return
        if pin is not None:
            self.app.push_screen(
                RollbackModal(pin.source, pin.pin, pin.artifact_id, pin.previous_artifact_id),
                self._after,
            )

    def _after(self, result: object | None) -> None:
        if result is not None:
            self.action_refresh()
