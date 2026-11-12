"""Overview, placeholder and help screens."""

from __future__ import annotations

from typing import Any

from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import JobState
from stoptimes.studio.tui import access
from stoptimes.studio.tui.screens_data import DataScreen
from stoptimes.studio.tui.screens_models import ModelsScreen
from stoptimes.studio.tui.screens_train import TrainScreen
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen, Screen
from textual.widgets import Footer, Header, Static

SECTION_KEYS: list[tuple[str, str, str]] = [
    ("1", "overview", "Overview"),
    ("2", "data", "Data"),
    ("3", "train", "Train"),
    ("4", "models", "Models"),
    ("5", "console", "Validate"),
    ("6", "jobs", "Jobs"),
]

__all__ = [
    "SECTION_KEYS",
    "DataScreen",
    "HelpScreen",
    "ModelsScreen",
    "OverviewScreen",
    "TrainScreen",
]

VALIDATE_KEYS = "F1 Console  F2 Leaderboard  F3 Explorer  F4 Telemetry"


class OverviewScreen(Screen):
    """Running jobs and API health."""

    BINDINGS = [Binding("r", "refresh", "Refresh")]

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(classes="panel"):
            yield Static("API", classes="micro-label")
            yield Static("checking...", id="health")
            yield Static("RUNNING JOBS", classes="micro-label")
            yield Static("", id="running")
            yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_overview()
        self.set_interval(3.0, self.refresh_overview)

    def action_refresh(self) -> None:
        self.refresh_overview()

    def refresh_overview(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="overview")

    async def _load(self) -> None:
        client = self.app.client  # type: ignore[attr-defined]
        health = self.query_one("#health", Static)
        running = self.query_one("#running", Static)
        try:
            jobs = (await client.list_jobs(state=JobState.RUNNING)).jobs
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            health.update(f"[b]unreachable[/b]: {describe_error(exc)} ({client.api_url})")
            health.set_classes("status-err")
            running.update("")
            return
        who = await self._whoami(client)
        health.update(f"reachable at {client.api_url}{who}")
        health.set_classes("status-ok")
        if not jobs:
            running.update("none")
            return
        running.update("\n".join(f"{j.id[:8]}  {j.kind.value:<18} {j.label or ''}" for j in jobs))

    @staticmethod
    async def _whoami(client: Any) -> str:
        try:
            me = await client.me()
        except Exception:  # noqa: BLE001 - identity is optional detail
            return ""
        line = access.identity_line(me)
        return f"  signed in as {line}" if line else ""


class PlaceholderScreen(Screen):
    """A section that a later phase delivers. Deliberately has no features."""

    SECTION = ""
    PHASE = 0

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(classes="panel"):
            yield Static(self.SECTION.upper(), classes="micro-label")
            yield Static(
                f"{self.SECTION} arrives in phase {self.PHASE} of the Studio plan "
                "(docs/UI_DESIGN.md section 8).\nNothing to do here yet.",
                id="placeholder",
            )
        yield Footer()


class HelpScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape,question_mark,q", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        sections = "\n".join(f"  {k}  {label}" for k, _, label in SECTION_KEYS)
        yield Static(
            "[b]KEYS[/b]\n\nSections\n"
            f"{sections}\n\nValidate\n  {VALIDATE_KEYS}\n\n"
            "Jobs\n  Enter open job   n new job   s state filter   r refresh\n"
            "  In a job: c cancel   End jump to latest   Esc back\n\n"
            "Data\n  Enter open   n register   d remove   b build   c recorders   r refresh\n"
            "  In a dataset: g diagnose   r refresh   Esc back\n"
            "  In build: F5 arrivals   F6 frame   Ctrl+S start   In recorders: c compact\n"
            "  Remove asks you to type the name; only the catalog entry goes.\n"
            "  Compact is a dry run unless you untick it; a real run writes to the store.\n\n"
            "Train\n  Enter open   n new   d delete   p plan   t run   R runs   r refresh\n"
            "  In the builder: Ctrl+S save   Esc back   In runs: Enter job   m model card\n"
            "  Delete asks you to type the name. A viewer token can look, not change.\n\n"
            "Models\n  Enter open card   f family   s source   r refresh   P pins\n"
            "  In a card: p promote   Esc back\n"
            "  In pins: s source   b roll back   r refresh   Esc back\n"
            "  Promote and roll back ask you to type the id or pin to confirm.\n"
            "  A viewer token is read-only: n, c, p and b explain why instead.\n\n"
            "?  this help   q  quit",
            id="help-box",
            classes="panel",
        )
