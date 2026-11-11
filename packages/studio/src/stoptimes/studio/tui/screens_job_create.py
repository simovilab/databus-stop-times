"""New-job form for `val.replay` (the web UI's "New job", in the terminal)."""

from __future__ import annotations

from typing import Any

import httpx
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import Job
from stoptimes.studio.tui.screens_jobs import JobDetailScreen
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Footer, Header, Input, OptionList, Select, Static
from textual.widgets.option_list import Option

REPLAY_KIND = "val.replay"
TEXT_FIELDS = ("archive", "gtfs", "archive_tu", "start", "end", "routes", "predictors", "seed")
ALL_FIELDS = ("source", *TEXT_FIELDS, "label")
HINTS = {
    "archive": "registered VehiclePositions dataset",
    "gtfs": "registered static GTFS dataset",
    "archive_tu": "optional, registered TripUpdates dataset",
    "start": "YYYY-MM-DD or ISO 8601, optional",
    "end": "YYYY-MM-DD or ISO 8601, optional",
    "routes": "comma-separated, optional",
    "predictors": "comma-separated, optional",
    "seed": "integer, optional",
    "label": "optional",
}


def split_csv(text: str) -> list[str]:
    return [p for p in (s.strip() for s in text.split(",")) if p]


def build_config(values: dict[str, str]) -> tuple[dict[str, Any], dict[str, str]]:
    """Form strings -> (job config, local field errors). Empty optionals are omitted."""
    config: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for name in ("source", "archive", "gtfs"):
        if values.get(name, "").strip():
            config[name] = values[name].strip()
        else:
            errors[name] = "required"
    for name in ("archive_tu", "start", "end"):
        if values.get(name, "").strip():
            config[name] = values[name].strip()
    for name in ("routes", "predictors"):
        items = split_csv(values.get(name, ""))
        if items:
            config[name] = items
    seed = values.get("seed", "").strip()
    if seed:
        try:
            config["seed"] = int(seed)
        except ValueError:
            errors["seed"] = "must be an integer"
    return config, errors


def parse_http_errors(exc: BaseException) -> tuple[dict[str, str], str | None]:
    """Split a 422 into (per-field messages, general message); (-, None) if not a 422."""
    if not (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 422):
        return {}, None
    try:
        detail = exc.response.json().get("detail")
    except (ValueError, AttributeError):
        return {}, "the server rejected the job"
    if isinstance(detail, str):
        return {}, detail
    fields: dict[str, str] = {}
    general: list[str] = []
    for item in detail if isinstance(detail, list) else []:
        msg = str(item.get("msg", "invalid")) if isinstance(item, dict) else str(item)
        loc = [str(p) for p in item.get("loc", [])] if isinstance(item, dict) else []
        name = next((p for p in reversed(loc) if p in ALL_FIELDS), None)
        if name is None:
            general.append(msg)
        elif name in fields:
            fields[name] += f"; {msg}"
        else:
            fields[name] = msg
    return fields, "; ".join(general) or (None if fields else "the server rejected the job")


class JobCreateScreen(Screen):
    """Start a `val.replay` job; on success jump to its detail view."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Cancel"),
        Binding("ctrl+s", "submit", "Submit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.kind: str | None = None
        self._submitting = False

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="create-form"):
            yield Static("NEW JOB", classes="micro-label")
            yield OptionList(id="kind-list")
            yield Static("", id="kind-reason")
            yield Static("source", classes="field-label")
            yield Select([], prompt="loading sources", id="f-source", allow_blank=True)
            yield Static("", id="e-source", classes="field-error")
            for name in TEXT_FIELDS:
                yield Static(f"{name}  [dim]{HINTS[name]}[/dim]", classes="field-label")
                yield Input(id=f"f-{name}", type="integer" if name == "seed" else "text")
                yield Static("", id=f"e-{name}", classes="field-error")
            yield Static(f"label  [dim]{HINTS['label']}[/dim]", classes="field-label")
            yield Input(id="f-label", max_length=120)
            yield Static("", id="e-label", classes="field-error")
            yield Static("Enter submits   Ctrl+S submit   Esc cancel", classes="micro-label")
            yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="create-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            caps = await self.app.client.capabilities()  # type: ignore[attr-defined]
            sources = await self.app.client.get_sources()  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._say(status, f"cannot load the form: {describe_error(exc)}", "status-err")
            return
        self._fill_kinds(caps.get("jobs", []))
        select = self.query_one("#f-source", Select)
        names = [str(s.get("name")) for s in sources if s.get("name")]
        select.set_options([(n, n) for n in names])
        select.prompt = "choose a source" if names else "no sources configured"

    def _fill_kinds(self, jobs: list[dict[str, Any]]) -> None:
        option_list = self.query_one("#kind-list", OptionList)
        option_list.clear_options()
        self._reasons: dict[str, str] = {}
        first = None
        for index, job in enumerate(jobs):
            kind, ok = str(job["kind"]), bool(job.get("available"))
            reason = job.get("reason") or "unavailable"
            label = kind if ok else f"{kind}  (unavailable: {reason})"
            option_list.add_option(Option(label, id=kind, disabled=not ok))
            if not ok:
                self._reasons[kind] = reason
            elif first is None:
                first = index
        option_list.styles.height = max(2, min(len(jobs), 6)) + 2
        if first is not None:
            option_list.highlighted = first
            self.kind = str(jobs[first]["kind"])
        else:
            reason = self.query_one("#kind-reason", Static)
            self._say(reason, "no job kind is available", "status-warn")

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option.id is not None and not event.option.disabled:
            self.kind = event.option.id

    @staticmethod
    def _say(widget: Static, text: str, css: str = "") -> None:
        widget.update(text)
        widget.set_classes(css)

    def _values(self) -> dict[str, str]:
        values = {n: self.query_one(f"#f-{n}", Input).value for n in (*TEXT_FIELDS, "label")}
        source = self.query_one("#f-source", Select).value
        values["source"] = "" if source is Select.BLANK else str(source)
        return values

    def _show_errors(self, errors: dict[str, str]) -> None:
        for name in ALL_FIELDS:
            self._say(self.query_one(f"#e-{name}", Static), errors.get(name, ""), "field-error")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_submit()

    def action_submit(self) -> None:
        if self._submitting:
            return
        status = self.query_one("#status-line", Static)
        if self.kind != REPLAY_KIND:
            self._say(status, "choose an available job kind", "status-err")
            return
        values = self._values()
        config, errors = build_config(values)
        self._show_errors(errors)
        if errors:
            self._say(status, "fix the marked fields", "status-err")
            return
        self._submitting = True
        self._say(status, "submitting", "")
        label = values["label"].strip() or None
        self.run_worker(self._create(config, label), exclusive=True, group="create-job")

    async def _create(self, config: dict[str, Any], label: str | None) -> None:
        status = self.query_one("#status-line", Static)
        try:
            job: Job = await self.app.client.create_job(REPLAY_KIND, config, label)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._submitting = False
            fields, general = parse_http_errors(exc)
            self._show_errors(fields)
            if fields or general:
                text = general or "fix the marked fields"
            else:
                text = f"could not start the job: {describe_error(exc)}"
            self._say(status, text, "status-err")
            return
        self.app.pop_screen()
        self.app.push_screen(JobDetailScreen(job))
