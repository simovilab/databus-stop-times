"""Promote and rollback modals: say exactly what changes, then ask for a typed confirmation."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import (
    Pin,
    PromoteRequest,
    PromoteResult,
    RollbackRequest,
    RollbackResult,
)
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static


class TypedConfirmModal(ModalScreen[Any]):
    """A change that needs the exact name typed before the button works.

    Dismisses with the server's result after a success, or None when closed
    without changing anything.
    """

    BINDINGS = [Binding("escape", "close", "Close")]

    TITLE_TEXT = ""
    ACTION_LABEL = "Confirm"

    def __init__(self) -> None:
        super().__init__()
        self._result: Any = None
        self._busy = False

    # Subclass hooks ---------------------------------------------------------

    def expected(self) -> str:
        raise NotImplementedError

    def change_text(self) -> str:
        raise NotImplementedError

    def request_valid(self) -> bool:
        return True

    async def perform(self) -> Any:
        raise NotImplementedError

    def result_text(self, result: Any) -> str:
        raise NotImplementedError

    def extra_fields(self) -> ComposeResult:
        yield from ()

    # Layout -----------------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Vertical(id="action-box", classes="panel"):
            yield Static(self.TITLE_TEXT.upper(), classes="micro-label")
            yield from self.extra_fields()
            yield Static("", id="action-change")
            yield Static("", id="confirm-label", classes="field-label")
            yield Input(id="confirm-input", placeholder="type it exactly")
            yield Static("", id="action-result")
            with Horizontal(id="action-buttons"):
                yield Button(
                    self.ACTION_LABEL, id="confirm-button", variant="warning", disabled=True
                )
                yield Button("Cancel", id="close-button")

    def on_mount(self) -> None:
        self._refresh()
        self.query_one("#confirm-input", Input).focus()

    # State ------------------------------------------------------------------

    @property
    def confirm_enabled(self) -> bool:
        typed = self.query_one("#confirm-input", Input).value
        return (not self._busy and self._result is None and typed == self.expected()
                and self.request_valid())  # fmt: skip

    def _refresh(self) -> None:
        self.query_one("#action-change", Static).update(self.change_text())
        self.query_one("#confirm-label", Static).update(
            f"Type [b]{self.expected()}[/b] to confirm" if self.expected() else ""
        )
        self.query_one("#confirm-button", Button).disabled = not self.confirm_enabled

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self._refresh()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if event.input.id == "confirm-input" and self.confirm_enabled:
            self._start()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "confirm-button" and self.confirm_enabled:
            self._start()
        elif event.button.id == "close-button":
            self.action_close()

    def action_close(self) -> None:
        self.dismiss(self._result)

    # Doing it ---------------------------------------------------------------

    def _start(self) -> None:
        self._busy = True
        self._refresh()
        self.run_worker(self._run(), group="action", exclusive=True)

    async def _run(self) -> None:
        out = self.query_one("#action-result", Static)
        try:
            result = await self.perform()
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._busy = False
            out.update(f"Not done: {describe_error(exc)}")
            out.set_classes("status-err")
            self._refresh()
            return
        self._busy = False
        self._result = result
        out.update(self.result_text(result))
        out.set_classes("status-ok")
        self.query_one("#confirm-input", Input).disabled = True
        self.query_one("#close-button", Button).label = "Close"
        self._refresh()


class PromoteModal(TypedConfirmModal):
    """Pin a model for a source. Confirm by typing the artifact id."""

    TITLE_TEXT = "Promote model"
    ACTION_LABEL = "Promote"

    def __init__(self, artifact_id: str, source: str | None, sources: list[str]) -> None:
        super().__init__()
        self.artifact_id = artifact_id
        self._source = source or (sources[0] if len(sources) == 1 else "")
        self._known = sources
        self._pins: list[Pin] = []

    def extra_fields(self) -> ComposeResult:
        yield Static("Source", classes="field-label")
        yield Input(self._source, id="f-source", placeholder="agency profile, e.g. mbta")
        yield Static("Pin", classes="field-label")
        yield Input("global", id="f-pin", placeholder="global, route:<id>, route:<id>/0, trip:<id>")

    def on_mount(self) -> None:
        super().on_mount()
        self.run_worker(self._load_pins(), group="pins")

    async def _load_pins(self) -> None:
        try:
            self._pins = (await self.app.client.list_pins()).pins  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - the current pin is only extra detail
            return
        self._refresh()

    def _field(self, name: str) -> str:
        return self.query_one(f"#f-{name}", Input).value.strip()

    def expected(self) -> str:
        return self.artifact_id

    def request_valid(self) -> bool:
        try:
            PromoteRequest(source=self._field("source"), pin=self._field("pin"), confirm="x")
        except ValidationError:
            return False
        return True

    def change_text(self) -> str:
        source, pin = self._field("source"), self._field("pin")
        if not self.request_valid():
            return "Enter a source (letters, digits, . _ -) and a pin such as global or route:1."
        current = next(
            (p.artifact_id for p in self._pins if p.source == source and p.pin == pin), None
        )
        before = current or "nothing pinned yet"
        return (
            f"Source [b]{source}[/b], pin [b]{pin}[/b]\n"
            f"{before}  ->  [b]{self.artifact_id}[/b]\n"
            "This edits the agency profile and records the change in its history."
        )

    async def perform(self) -> PromoteResult:
        return await self.app.client.promote(  # type: ignore[attr-defined]
            self.artifact_id,
            self._field("source"),
            self._field("pin"),
            self.query_one("#confirm-input", Input).value,
        )

    def result_text(self, result: PromoteResult) -> str:
        return (
            f"Done. {result.artifact_id} is now pinned at {result.pin} for {result.source} "
            f"({result.promotions_for_pin} promotion(s) for this pin).\n"
            f"Profile: {result.profile_path}"
        )


class RollbackModal(TypedConfirmModal):
    """Restore the previous artifact for a pin. Confirm by typing the pin key."""

    TITLE_TEXT = "Roll back pin"
    ACTION_LABEL = "Roll back"

    def __init__(
        self, source: str, pin: str, current: str | None, previous: str | None = None
    ) -> None:
        super().__init__()
        self.source, self.pin, self.current, self.previous = source, pin, current, previous

    def expected(self) -> str:
        return self.pin

    def request_valid(self) -> bool:
        try:
            RollbackRequest(source=self.source, pin=self.pin, confirm=self.pin)
        except ValidationError:
            return False
        return True

    def change_text(self) -> str:
        now = self.current or "(unknown)"
        return (
            f"Source [b]{self.source}[/b], pin [b]{self.pin}[/b]\n"
            f"{now}  ->  {self.previous or 'the artifact promoted before it'}\n"
            "This edits the agency profile and records the change in its history."
        )

    async def perform(self) -> RollbackResult:
        return await self.app.client.rollback(  # type: ignore[attr-defined]
            self.source, self.pin, self.query_one("#confirm-input", Input).value
        )

    def result_text(self, result: RollbackResult) -> str:
        text = f"Done. {result.pin} for {result.source} is back on {result.restored_artifact_id}."
        return f"{text}\nWarning: {result.warning}" if result.warning else text
