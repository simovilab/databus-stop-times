"""The `record.compact` form. Dry run is on by default; a real run writes to the object store."""

from __future__ import annotations

from typing import Any

from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import JobKind, RecordCompactConfig
from stoptimes.studio.tui import data_forms as forms
from stoptimes.studio.tui.screens_jobs import JobDetailScreen
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Checkbox, Footer, Header, Input, Static

P = "c"
FIELDS = ("feeds", "since", "until", "workers")
WARNING = "A real run (dry run off) writes to the object store. Leave dry run on to preview."


def compact_config(values: dict[str, str], dry_run: bool, force: bool) -> dict[str, Any]:
    """Form strings to a `record.compact` config; empty fields are omitted."""
    config: dict[str, Any] = {"dry_run": dry_run, "force": force}
    feeds = [f.strip() for f in values.get("feeds", "").split(",") if f.strip()]
    if feeds:
        config["feeds"] = feeds
    forms.put_if(config, "since", values.get("since", ""))
    forms.put_if(config, "until", values.get("until", ""))
    workers = values.get("workers", "")
    if workers:
        config["workers"] = int(workers) if workers.isdigit() else workers
    return config


class CompactScreen(Screen):
    """Start a `record.compact` job (operators only); on success jump to the job."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Cancel"),
        Binding("ctrl+s", "submit", "Start"),
    ]

    def __init__(self, feeds: list[str]) -> None:
        super().__init__()
        self.feeds = feeds
        self._submitting = False

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="create-form"):
            yield Static("COMPACT RECORDINGS", classes="micro-label")
            yield from forms.field_rows(
                P, "feeds", f"comma-separated: {', '.join(self.feeds)}; blank = all"
            )
            yield from forms.field_rows(P, "since", "YYYY-MM-DD, inclusive, optional")
            yield from forms.field_rows(P, "until", "YYYY-MM-DD, inclusive, optional")
            yield from forms.field_rows(P, "workers", "1-64, optional")
            yield Checkbox("Dry run (preview only)", value=True, id="c-dry_run")
            yield Checkbox("Force (redo days already compacted)", id="c-force")
            yield Static(WARNING, id="compact-warning", classes="status-warn")
            yield Static("Enter or Ctrl+S starts   Esc cancels", classes="micro-label")
            yield Static("", id="status-line")
        yield Footer()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        event.stop()
        if event.checkbox.id == "c-dry_run":
            warning = self.query_one("#compact-warning", Static)
            warning.update(WARNING if event.value else f"[b]LIVE RUN[/b]. {WARNING}")
            warning.set_classes("status-warn" if event.value else "status-err")

    def _say(self, text: str, css: str = "") -> None:
        status = self.query_one("#status-line", Static)
        status.update(text)
        status.set_classes(css)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_submit()

    def action_submit(self) -> None:
        if self._submitting or not self.app.require_operator():  # type: ignore[attr-defined]
            return
        values = {n: forms.read_text(self, P, n) for n in FIELDS}
        config = compact_config(
            values, forms.read_check(self, "c-dry_run"), forms.read_check(self, "c-force")
        )
        errors = self._check(config)
        forms.show_errors(self, P, FIELDS, errors)
        if errors:
            self._say("fix the marked fields", "status-err")
            return
        self._submitting = True
        self._say("starting", "")
        self.run_worker(self._create(config), exclusive=True, group="compact")

    @staticmethod
    def _check(config: dict[str, Any]) -> forms.FieldErrors:
        from pydantic import ValidationError

        try:
            RecordCompactConfig.model_validate(config)
        except ValidationError as exc:
            return forms.model_errors(exc, FIELDS)
        return {}

    async def _create(self, config: dict[str, Any]) -> None:
        mode = "dry run" if config["dry_run"] else "run"
        try:
            job = await self.app.client.create_job(  # type: ignore[attr-defined]
                JobKind.RECORD_COMPACT, config, f"compact ({mode})"
            )
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._submitting = False
            fields, general = forms.http_errors(exc, FIELDS)
            forms.show_errors(self, P, FIELDS, fields)
            self._say(general or f"could not start: {describe_error(exc)}", "status-err")
            return
        self.app.pop_screen()
        self.app.push_screen(JobDetailScreen(job))
