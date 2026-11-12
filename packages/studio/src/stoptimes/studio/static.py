"""Serve a built web app (the output of `nuxt generate`) from `STUDIO_WEB_DIR`.

Files are served as they are; any other non-`/api` GET falls back to the SPA shell
(`200.html`, else `index.html`). Unset, nothing is mounted.

Cache headers: `_nuxt/*` files are content-hashed, so they are `immutable` for a year; HTML
(the shell and every page) is `no-cache`, so a new build shows up on the next load; anything
else is revalidated. A missing `_nuxt/*` file is a 404, never the shell.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

WEB_DIR_ENV = "STUDIO_WEB_DIR"
SHELL_CANDIDATES = ("200.html", "index.html")
ASSET_PREFIX = "_nuxt/"
CACHE_IMMUTABLE = "public, max-age=31536000, immutable"
CACHE_REVALIDATE = "no-cache"


def _serve(path: Path, *, hashed: bool) -> FileResponse:
    return FileResponse(
        path, headers={"Cache-Control": CACHE_IMMUTABLE if hashed else CACHE_REVALIDATE}
    )


def web_dir_from_env() -> Path | None:
    raw = os.environ.get(WEB_DIR_ENV, "").strip()
    if not raw:
        return None
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"{WEB_DIR_ENV}={raw!r} is not a directory")
    return root


def _file_for(root: Path, rel: str) -> Path | None:
    """The file under `root` for URL path `rel` (or its `index.html`), never outside it."""
    target = (root / rel).resolve()
    if not target.is_relative_to(root):
        return None
    if target.is_dir():
        target = target / "index.html"
    return target if target.is_file() else None


def mount_web(app: FastAPI, root: Path) -> None:
    """Add the static + SPA-fallback GET route. Register it after every API route."""
    shell = next((root / n for n in SHELL_CANDIDATES if (root / n).is_file()), None)

    @app.get("/{path:path}", include_in_schema=False)
    async def web(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not Found")
        found = _file_for(root, path)
        if found is not None:
            return _serve(found, hashed=path.startswith(ASSET_PREFIX))
        if shell is None or path.startswith(ASSET_PREFIX):
            raise HTTPException(status_code=404, detail="Not Found")
        return _serve(shell, hashed=False)
