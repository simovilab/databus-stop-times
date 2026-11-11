"""`stoptimes studio` — the API behind the web and terminal UIs (docs/UI_DESIGN.md).

`api` runs the studio API (the val routes plus jobs); `tui` runs the terminal
UI. Both import lazily, and a missing `studio` part prints the install hint
instead of a traceback, as `stoptimes val` does.
"""

from __future__ import annotations

import sys

import typer
from stoptimes.cli._util import PASSTHROUGH, require

STUDIO_HELP = "Studio: one API and UI for data, training, models and validation."

app = typer.Typer(help=STUDIO_HELP, no_args_is_help=True)


@app.command("api")
def studio_api() -> None:
    """Run the studio REST + WebSocket API (STUDIO_HOST, STUDIO_PORT; default 127.0.0.1:8020)."""
    require("stoptimes.studio", "studio")
    from stoptimes.studio.app import main as api_main

    api_main()


@app.command("tui", context_settings=PASSTHROUGH)
def studio_tui(ctx: typer.Context) -> None:
    """Launch the studio terminal UI."""
    require("stoptimes.studio", "studio")
    require("textual", "studio")
    from stoptimes.studio.tui.app import main as tui_main

    sys.argv = ["stoptimes studio tui", *ctx.args]
    tui_main()
