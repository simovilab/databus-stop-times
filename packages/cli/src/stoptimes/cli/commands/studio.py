"""`stoptimes studio` — the API behind the web and terminal UIs (docs/UI_DESIGN.md).

`api` runs the studio API (the val routes plus jobs); `tui` runs the terminal
UI; `token new` prints a line for the hosted-mode tokens file. `api` and `tui`
import lazily, and a missing `studio` part prints the install hint instead of
a traceback, as `stoptimes val` does.
"""

from __future__ import annotations

import sys

import typer
from stoptimes.cli._util import PASSTHROUGH, require

STUDIO_HELP = "Studio: one API and UI for data, training, models and validation."

app = typer.Typer(help=STUDIO_HELP, no_args_is_help=True)
token_app = typer.Typer(
    help="Hosted-mode access tokens (STUDIO_TOKENS_FILE).", no_args_is_help=True
)
app.add_typer(token_app, name="token")

TOKEN_ROLES = ("viewer", "operator")
TOKEN_BYTES = 32


@app.command("api")
def studio_api() -> None:
    """Run the studio REST + WebSocket API (STUDIO_HOST, STUDIO_PORT; default 127.0.0.1:8020).

    Local mode by default: loopback only, no login. Set STUDIO_TOKENS_FILE to a file of
    `token role name` lines (see `stoptimes studio token new`) for hosted mode: every /api
    request then needs a bearer token, and a non-loopback STUDIO_HOST is allowed.
    """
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


@app.command("openapi")
def studio_openapi() -> None:
    """Print the studio API's OpenAPI schema as JSON (no server is started)."""
    require("stoptimes.studio", "studio")
    import json
    import os
    import tempfile

    from stoptimes.core.config import reset_config
    from stoptimes.studio.app import create_app

    # The schema does not depend on state. Build the app against a throwaway home so the
    # real job store and data directory are never created or touched.
    with tempfile.TemporaryDirectory() as scratch:
        saved = {k: os.environ.get(k) for k in ("STOPTIMES_HOME", "ETAVAL_DATA_DIR")}
        os.environ["STOPTIMES_HOME"] = scratch
        os.environ["ETAVAL_DATA_DIR"] = scratch
        reset_config()
        try:
            schema = create_app().openapi()
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            reset_config()
    sys.stdout.write(json.dumps(schema, indent=2, sort_keys=True) + "\n")


@token_app.command("new")
def studio_token_new(
    role: str = typer.Option(..., "--role", help="viewer (read only) or operator (everything)."),
    name: str = typer.Option(
        ..., "--name", help="Who holds the token; shown as a job's started_by."
    ),
) -> None:
    """Print one `token role name` line to append to STUDIO_TOKENS_FILE. Writes no file."""
    import secrets

    clean_name = " ".join(name.split())
    if role not in TOKEN_ROLES:
        typer.secho(f"✗ --role must be viewer or operator, got {role!r}", fg="red", err=True)
        raise typer.Exit(2)
    if not clean_name or clean_name.startswith("#"):
        typer.secho("✗ --name must be a non-empty name", fg="red", err=True)
        raise typer.Exit(2)
    sys.stdout.write(f"{secrets.token_urlsafe(TOKEN_BYTES)} {role} {clean_name}\n")
