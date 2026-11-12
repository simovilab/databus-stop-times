"""Recorder status (per recorder and feed) and the compact job form."""

from __future__ import annotations

from rich.markup import escape
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import (
    RecorderStatus,
    RecorderSummary,
)
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static

KNOWN_FEEDS = ("mbta_vp", "bucr_navsat")
STALE_AFTER_S = 300.0
STALE_STATES = {"stopped", "crashed"}


def is_stale(item: RecorderSummary) -> bool:
    """No status file, a stopped/crashed state, or a last poll older than five minutes."""
    if not item.has_status or (item.state or "") in STALE_STATES:
        return True
    return item.last_poll_age_s is not None and item.last_poll_age_s > STALE_AFTER_S


def age_label(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 90:
        return f"{seconds:.0f}s ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m ago"
    return f"{seconds / 3600:.1f}h ago"


def state_label(item: RecorderSummary) -> str:
    if not item.has_status:
        return "no status yet"
    state = item.state or "unknown"
    return f"{state} (stale)" if is_stale(item) else state


def status_markup(st: RecorderStatus) -> str:
    """Per-feed counters, spools and the problems the status files really hold."""
    s = st.summary
    lines = [f"[b]{escape(s.name)}[/b]  {escape(state_label(s))}   updated {s.updated_at or '-'}"]
    lines.append(f"last poll {s.last_poll_utc or '-'} ({age_label(s.last_poll_age_s)})")
    for text in (st.error, st.stopped_reason, st.spool_error, st.last_event):
        if text:
            lines.append(escape(text))
    if not st.feeds:
        lines.append("no feed counters yet")
    for feed, f in st.feeds.items():
        lines.append(
            f"  {escape(feed)}  polls {f.polls}  written {f.written}  unchanged "
            f"{f.skipped_unchanged}  errors {f.errors}  last success {f.last_success_utc or '-'}"
        )
        if f.last_error:
            lines.append(f"    last error: {escape(f.last_error)}")
    for sp in st.spools:
        lines.append(
            f"  spool {sp.feed}  {sp.rows:,} rows  {sp.bytes:,} bytes  "
            f"{sp.oldest_ts or '-'} to {sp.newest_ts or '-'}"
        )
    return "\n".join(lines)


class RecorderScreen(Screen):
    """Every recorder with its status; `c` opens the compact form."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("c", "compact", "Compact"),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.recorders: list[RecorderSummary] = []

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("RECORDERS", id="filter-line", classes="micro-label")
        yield DataTable(id="recorders-table", cursor_type="row", zebra_stripes=False)
        with VerticalScroll(id="recorder-detail"):
            yield Static("", id="rec-detail")
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(DataTable).add_columns("Recorder", "State", "Last poll", "Updated")
        self.action_refresh()

    def on_screen_resume(self) -> None:
        if self.recorders:
            self.action_refresh()

    def action_refresh(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="recorders-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            data = await self.app.client.list_recorders()  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cannot load recorders: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        self.recorders = data.recorders
        status.update(
            f"{len(data.recorders)} recorder(s)  status dir {data.status_dir}"
            if data.recorders
            else f"no recorders found in {data.status_dir}"
        )
        status.set_classes("")
        self._fill(data.recorders)
        await self._show_selected()

    def _fill(self, rows: list[RecorderSummary]) -> None:
        table = self.query_one(DataTable)
        table.clear()
        for r in rows:
            table.add_row(r.name, state_label(r), age_label(r.last_poll_age_s), r.updated_at or "-",
                          key=r.name)  # fmt: skip
        if not rows:
            self.query_one("#rec-detail", Static).update("No recorder has written a status file.")

    def _selected(self) -> RecorderSummary | None:
        row = self.query_one(DataTable).cursor_row
        return self.recorders[row] if self.recorders and 0 <= row < len(self.recorders) else None

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        event.stop()
        self.run_worker(self._show_selected(), exclusive=True, group="recorder-detail")

    async def _show_selected(self) -> None:
        found = self._selected()
        if found is None:
            return
        detail = self.query_one("#rec-detail", Static)
        try:
            status = await self.app.client.get_recorder(found.name)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            detail.update(f"cannot load {escape(found.name)}: {describe_error(exc)}")
            return
        detail.update(status_markup(status))

    def action_compact(self) -> None:
        if self.app.require_operator():  # type: ignore[attr-defined]
            self.run_worker(self._open_compact(), group="compact-open")

    async def _open_compact(self) -> None:
        try:
            options = await self.app.client.data_options()  # type: ignore[attr-defined]
            feeds = options.recorder_feeds
        except Exception as exc:  # noqa: BLE001 - the form still works with the known feeds
            self.notify(f"Could not load the feeds: {describe_error(exc)}", severity="warning")
            feeds = list(KNOWN_FEEDS)
        from stoptimes.studio.tui.screens_compact import CompactScreen

        self.app.push_screen(CompactScreen(feeds))
