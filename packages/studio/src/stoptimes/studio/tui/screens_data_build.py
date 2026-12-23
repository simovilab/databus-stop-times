"""Build: the arrivals and training-frame forms; each starts a job and jumps to it."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ValidationError
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import (
    DataArrivalsConfig,
    DataFrameConfig,
    DataOptions,
    JobKind,
)
from stoptimes.studio.tui import data_forms as forms
from stoptimes.studio.tui.screens_jobs import JobDetailScreen
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Checkbox, Footer, Header, Input, Static, TabbedContent, TabPane

ARRIVALS_FIELDS = ("source", "observations", "static", "name")
FRAME_SELECTS = ("source", "observations", "static", "arrivals")
FRAME_TEXT = (
    "name", "max_stops_ahead", "train_days", "val_days", "rows_per_day", "seed", "arrival_radius_m",
)  # fmt: skip
FRAME_FIELDS = (*FRAME_SELECTS, *FRAME_TEXT)  # the fields with an error line
LIVE_ONLY = ("train_days", "val_days", "rows_per_day", "arrival_radius_m")
INT_FIELDS = ("max_stops_ahead", "rows_per_day", "seed")
HINTS = {
    "name": "the dataset to register",
    "max_stops_ahead": "default 5",
    "train_days": "live only, START:END as YYYY-MM-DD, inclusive",
    "val_days": "live only, START:END",
    "rows_per_day": "live only",
    "seed": "default 42",
    "arrival_radius_m": "live only, metres; default 30, 0 = crossing only",
    "arrivals": "needed unless live",
}


def arrivals_config(values: dict[str, str], overwrite: bool) -> dict[str, Any]:
    config: dict[str, Any] = {"overwrite": overwrite}
    for name, value in values.items():
        forms.put_if(config, name, value)
    return config


def frame_config(values: dict[str, str], flags: dict[str, bool]) -> dict[str, Any]:
    """Frame config for the chosen mode: live-only fields and `arrivals` never mix."""
    live = flags["live"]
    config: dict[str, Any] = dict(flags)
    for name, value in values.items():
        if name in LIVE_ONLY and not live:
            continue
        if name == "arrivals" and live:
            continue
        forms.put_if(config, name, int(value) if name in INT_FIELDS and value else value)
    return config


def validate(
    model: type[BaseModel], config: dict[str, Any], names: tuple[str, ...]
) -> forms.FieldErrors:
    try:
        model.model_validate(config)
    except ValidationError as exc:
        return forms.model_errors(exc, names)
    return {}


def mode_errors(config: dict[str, Any]) -> forms.FieldErrors:
    """The two live-mode rules the server checks too, caught before the round trip."""
    if config.get("live") and "train_days" not in config:
        return {"train_days": "required with live"}
    if not config.get("live") and "arrivals" not in config:
        return {"arrivals": "required unless live"}
    return {}


class BuildScreen(Screen):
    """Two forms in tabs; Ctrl+S submits the one in view."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("ctrl+s", "submit", "Start build"),
        Binding("f5", "tab('arrivals')", "Arrivals"),
        Binding("f6", "tab('frame')", "Frame"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._submitting = False

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="arrivals", id="build-tabs"):
            with TabPane("Arrivals (F5)", id="arrivals"), VerticalScroll(classes="build-form"):
                for name in ARRIVALS_FIELDS[:3]:
                    yield from forms.field_rows("a", name, select=True)
                yield from forms.field_rows("a", "name", HINTS["name"])
                yield Checkbox("Overwrite an existing file", id="a-overwrite")
            with TabPane("Training frame (F6)", id="frame"), VerticalScroll(classes="build-form"):
                for name in FRAME_SELECTS:
                    yield from forms.field_rows("f", name, HINTS.get(name, ""), select=True)
                for name in FRAME_TEXT:
                    yield from forms.field_rows("f", name, HINTS.get(name, ""))
                yield Checkbox("Live mode (arrivals come from the pings)", id="f-live")
                yield Checkbox("Keep unlabeled rows", id="f-keep_unlabeled")
                yield Checkbox("Overwrite an existing file", id="f-overwrite")
        yield Static("Ctrl+S starts the build   Esc back", classes="micro-label")
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="build-load")

    async def _load(self) -> None:
        try:
            options: DataOptions = await self.app.client.data_options()  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._say(f"cannot load the choices: {describe_error(exc)}", "status-err")
            return
        choices = {
            "source": options.sources, "observations": options.observations,
            "static": options.static, "arrivals": options.arrivals,
        }  # fmt: skip
        for prefix in ("a", "f"):
            for name, names in choices.items():
                if self._has(f"{prefix}-{name}"):
                    forms.fill_select(self, f"{prefix}-{name}", names, f"no {name} registered")

    def _has(self, widget_id: str) -> bool:
        return bool(self.query(f"#{widget_id}"))

    def _say(self, text: str, css: str = "") -> None:
        status = self.query_one("#status-line", Static)
        status.update(text)
        status.set_classes(css)

    def action_tab(self, name: str) -> None:
        self.query_one(TabbedContent).active = name

    @property
    def active(self) -> str:
        return self.query_one(TabbedContent).active

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_submit()

    def action_submit(self) -> None:
        if self._submitting or not self.app.require_operator():  # type: ignore[attr-defined]
            return
        if self.active == "arrivals":
            kind, prefix, names = JobKind.DATA_ARRIVALS, "a", ARRIVALS_FIELDS
            overwrite = forms.read_check(self, "a-overwrite")
            config = arrivals_config(self._values("a", names), overwrite)
            errors = validate(DataArrivalsConfig, config, names)
        else:
            kind, prefix, names = JobKind.DATA_FRAME, "f", FRAME_FIELDS
            config = frame_config(self._values("f", names), self._flags())
            errors = {**validate(DataFrameConfig, config, names), **mode_errors(config)}
        forms.show_errors(self, prefix, names, errors)
        if errors:
            self._say("fix the marked fields", "status-err")
            return
        self._submitting = True
        self._say("starting", "")
        label = f"{kind.value} {config['name']}"
        self.run_worker(
            self._create(kind, prefix, names, config, label), exclusive=True, group="build"
        )

    def _flags(self) -> dict[str, bool]:
        return {
            n: forms.read_check(self, f"f-{n}") for n in ("live", "keep_unlabeled", "overwrite")
        }

    def _values(self, prefix: str, names: tuple[str, ...]) -> dict[str, str]:
        values: dict[str, str] = {}
        for name in names:
            widget = self.query_one(f"#{prefix}-{name}")
            reader = forms.read_text if isinstance(widget, Input) else forms.read_select
            values[name] = reader(self, prefix, name)
        return values

    async def _create(
        self, kind: JobKind, prefix: str, names: tuple[str, ...], config: dict[str, Any], label: str
    ) -> None:
        try:
            job = await self.app.client.create_job(kind, config, label)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._submitting = False
            fields, general = forms.http_errors(exc, names)
            forms.show_errors(self, prefix, names, fields)
            text = general or ("fix the marked fields" if fields else None)
            self._say(text or f"could not start the build: {describe_error(exc)}", "status-err")
            return
        self._submitting = False
        self.app.push_screen(JobDetailScreen(job))
