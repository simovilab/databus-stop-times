"""Register a dataset in the catalog (`stoptimes data add`), with per-field server errors."""

from __future__ import annotations

from pydantic import ValidationError
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import DatasetRegister
from stoptimes.studio.tui import data_forms as forms
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Checkbox, Footer, Header, Input, Select, Static

P = "r"
TEXT_FIELDS = ("name", "location", "mapping", "start_date", "end_date")
HINTS = {
    "name": "catalog name, e.g. mbta-vp-2026-10",
    "location": "path, s3:// URI or feed URL",
    "mapping": "avl_csv only: column-mapping YAML path",
    "start_date": "archive_parquet only, YYYY-MM-DD",
    "end_date": "archive_parquet only, YYYY-MM-DD",
}
ALL_FIELDS = (
    "name", "location", "source", "kind", "format", "observation_kind",
    "mapping", "start_date", "end_date",
)  # fmt: skip
KINDS = ("observations", "arrivals", "static")
OBSERVATION_KINDS = ("vehicle_position", "trip_update")
FORMATS = ("gtfsrt_json", "gtfsrt_pb", "archive_parquet", "avl_csv")


def build_body(values: dict[str, str], overwrite: bool) -> DatasetRegister:
    """Form strings to the request model; empty optionals are left out. Raises ValidationError."""
    data: dict[str, object] = {"overwrite": overwrite}
    for key, value in values.items():
        forms.put_if(data, key, value)
    return DatasetRegister.model_validate(data)


class RegisterScreen(Screen):
    """Register a dataset; on success go back to the list."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Cancel"),
        Binding("ctrl+s", "submit", "Submit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._submitting = False

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="create-form"):
            yield Static("REGISTER DATASET", classes="micro-label")
            yield from forms.field_rows(P, "name", HINTS["name"])
            yield from forms.field_rows(P, "location", HINTS["location"])
            yield from forms.field_rows(P, "source", "agency id", select=True)
            yield from self._select("kind", KINDS, "observations")
            yield from self._select("format", FORMATS, None, "observations only; blank detects")
            yield from self._select(
                "observation_kind", OBSERVATION_KINDS, "vehicle_position", "observations only"
            )
            for name in ("mapping", "start_date", "end_date"):
                yield from forms.field_rows(P, name, HINTS[name])
            yield Checkbox("Overwrite an existing entry", id="r-overwrite")
            yield Static("Enter or Ctrl+S submits   Esc cancels", classes="micro-label")
            yield Static("", id="status-line")
        yield Footer()

    @staticmethod
    def _select(name: str, choices: tuple[str, ...], value: str | None, hint: str = ""):
        yield Static(f"{name}  [dim]{hint}[/dim]" if hint else name, classes="field-label")
        initial: dict[str, object] = {} if value is None else {"value": value}
        yield Select(
            [(c, c) for c in choices],
            allow_blank=value is None,
            prompt="auto-detect",
            id=f"{P}-{name}",
            **initial,
        )
        yield Static("", id=f"e{P}-{name}", classes="field-error")

    def on_mount(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="register-load")

    async def _load(self) -> None:
        try:
            options = await self.app.client.data_options()  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._say(f"cannot load the sources: {describe_error(exc)}", "status-err")
            return
        forms.fill_select(self, f"{P}-source", options.sources, "no sources configured")

    def _say(self, text: str, css: str = "") -> None:
        status = self.query_one("#status-line", Static)
        status.update(text)
        status.set_classes(css)

    def _values(self) -> dict[str, str]:
        values = {n: forms.read_text(self, P, n) for n in TEXT_FIELDS}
        for name in ("source", "kind", "format", "observation_kind"):
            values[name] = forms.read_select(self, P, name)
        return values

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_submit()

    def action_submit(self) -> None:
        if self._submitting:
            return
        try:
            body = build_body(self._values(), forms.read_check(self, "r-overwrite"))
        except ValidationError as exc:
            forms.show_errors(self, P, ALL_FIELDS, forms.model_errors(exc, ALL_FIELDS))
            self._say("fix the marked fields", "status-err")
            return
        forms.show_errors(self, P, ALL_FIELDS, {})
        self._submitting = True
        self._say("registering", "")
        self.run_worker(self._register(body), exclusive=True, group="register")

    async def _register(self, body: DatasetRegister) -> None:
        try:
            await self.app.client.register_dataset(body)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._submitting = False
            fields, general = forms.client_errors(exc, ALL_FIELDS)
            forms.show_errors(self, P, ALL_FIELDS, fields)
            self._say(general or f"not registered: {describe_error(exc)}", "status-err")
            return
        self.app.pop_screen()
        self.app.notify(f"registered {body.name}")
