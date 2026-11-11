"""StudioApp: the terminal UI for Studio (docs/UI_DESIGN.md section 6)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import stoptimes.val.tui.app as val_app
from stoptimes.studio.client import StudioClient, describe_error
from stoptimes.studio.schemas import Me
from stoptimes.studio.tui import access
from stoptimes.studio.tui.screens_jobs import JobsScreen
from stoptimes.studio.tui.screens_misc import (
    SECTION_KEYS,
    DataScreen,
    HelpScreen,
    OverviewScreen,
    TrainScreen,
)
from stoptimes.studio.tui.screens_models import ModelsScreen
from stoptimes.val.tui.screens import (
    ConsoleScreen,
    ExplorerScreen,
    LeaderboardScreen,
    TelemetryScreen,
)
from textual.app import App
from textual.binding import Binding

_VAL_CSS = Path(val_app.__file__).parent / "styles.tcss"
_STUDIO_CSS = Path(__file__).parent / "styles.tcss"


class StudioApp(App):
    """Six sections; Validate hosts the four existing val screens unchanged."""

    CSS_PATH = [str(_VAL_CSS), str(_STUDIO_CSS)]
    TITLE = "Studio"

    BINDINGS = [
        *(Binding(key, f"section('{name}')", label) for key, name, label in SECTION_KEYS),
        Binding("f1", "section('console')", "Console", show=False),
        Binding("f2", "section('leaderboard')", "Leaderboard", show=False),
        Binding("f3", "section('explorer')", "Explorer", show=False),
        Binding("f4", "section('telemetry')", "Telemetry", show=False),
        Binding("question_mark", "help", "Help"),
        Binding("q", "quit", "Quit"),
    ]

    SCREENS = {
        "overview": OverviewScreen,
        "data": DataScreen,
        "train": TrainScreen,
        "models": ModelsScreen,
        "jobs": JobsScreen,
        "console": ConsoleScreen,
        "leaderboard": LeaderboardScreen,
        "explorer": ExplorerScreen,
        "telemetry": TelemetryScreen,
    }

    def __init__(
        self,
        client: Any | None = None,
        api_url: str | None = None,
        token: str | None = None,
    ) -> None:
        super().__init__()
        # The token comes from the caller (main reads $STUDIO_TOKEN), never from argv.
        self.client = client if client is not None else StudioClient(api_url, token)
        self.me: Me | None = None

    def on_mount(self) -> None:
        self.run_worker(self.load_identity(), group="identity")

    async def load_identity(self) -> None:
        """Ask the server who we are and show it in the header."""
        try:
            self.me = await self.client.me()
        except Exception as exc:  # noqa: BLE001 - shown in the header, not raised
            self.me = None
            message = describe_error(exc)
            self.sub_title = message if "STUDIO_TOKEN" in message else ""
            return
        self.sub_title = access.identity_line(self.me)

    def operator_block(self) -> str | None:
        """Reason the caller cannot run operator actions, or None."""
        return access.operator_block(self.me)

    def require_operator(self) -> bool:
        """True when allowed; otherwise tells the user why in one line."""
        reason = self.operator_block()
        if reason:
            self.notify(reason, severity="warning")
        return reason is None

    def get_default_screen(self) -> OverviewScreen:
        # Overview is the base of the stack, so Esc in a pushed screen lands here.
        return OverviewScreen()

    def action_section(self, name: str) -> None:
        # Drop modals and sub-screens so the stack never grows as the user hops.
        while len(self.screen_stack) > 1:
            self.pop_screen()
        if name != "overview":
            self.push_screen(name)

    def action_help(self) -> None:
        if not isinstance(self.screen, HelpScreen):
            self.push_screen(HelpScreen())

    async def on_unmount(self) -> None:
        close = getattr(getattr(self, "client", None), "aclose", None)
        if close is not None:
            await close()


def main() -> None:
    """Entry point: ``studio-tui [--api-url URL]``."""
    parser = argparse.ArgumentParser(prog="studio-tui")
    parser.add_argument(
        "--api-url",
        default=None,
        help="Studio API base URL (default: $STUDIO_API_URL or http://localhost:8020)",
    )
    args = parser.parse_args()
    try:
        app = StudioApp(api_url=args.api_url, token=os.environ.get("STUDIO_TOKEN"))
    except ValueError as exc:
        sys.exit(f"STUDIO_TOKEN is not usable: {exc}")
    app.run()


if __name__ == "__main__":
    main()
