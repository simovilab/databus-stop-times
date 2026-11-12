"""Studio settings, read from the environment (docs/UI_DESIGN.md §3.4, §5).

| Variable | Default |
|---|---|
| `STUDIO_HOST` | `127.0.0.1` (local mode) |
| `STUDIO_PORT` | `8020` |
| `STUDIO_CORS_ORIGINS` | `http://localhost:3000` (comma-separated) |
| `STUDIO_MAX_HEAVY_JOBS` | `1` |
| `STUDIO_MAX_LIGHT_JOBS` | `2` |
| `STUDIO_TOKENS_FILE` | unset (local mode); set: hosted mode with bearer tokens (`auth.py`) |
| `STUDIO_SPOOL_DIR` | unset; set: recorder spool sizes are shown in `/api/recorders/{name}` |
| `STUDIO_MAX_UPLOAD_MB` | `200` (largest static GTFS zip accepted by upload) |
| `STUDIO_MAX_FETCH_MB` | `200` (largest download the server makes from a URL) |
| `STUDIO_ALLOW_PRIVATE_FETCH` | unset; `1`: hosted mode may fetch private addresses too |

Uploaded static GTFS zips live in `$STOPTIMES_HOME/studio/uploads/<name>.zip`.
Jobs live in `$STOPTIMES_HOME/studio/jobs`, falling back to
`./artifacts/studio/jobs` exactly as the data catalog falls back to
`./artifacts/catalog.json` (`stoptimes.core.catalog.store.catalog_path`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from stoptimes.core.config import get_config

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8020
DEFAULT_CORS_ORIGINS = "http://localhost:3000"
DEFAULT_MAX_HEAVY_JOBS = 1
DEFAULT_MAX_LIGHT_JOBS = 2
DEFAULT_MAX_UPLOAD_MB = 200
DEFAULT_MAX_FETCH_MB = 200
TOKENS_FILE_ENV = "STUDIO_TOKENS_FILE"


class SettingsError(ValueError):
    """An environment variable holds a value studio cannot use."""


@dataclass(frozen=True)
class StudioSettings:
    host: str
    port: int
    cors_origins: tuple[str, ...]
    jobs_dir: Path
    max_heavy_jobs: int
    max_light_jobs: int
    tokens_file: Path | None = None
    max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB
    max_fetch_mb: int = DEFAULT_MAX_FETCH_MB
    allow_private_fetch: bool = False

    @property
    def hosted(self) -> bool:
        """Hosted mode: bearer tokens are on, so callers are not all the local operator."""
        return self.tokens_file is not None

    @property
    def db_path(self) -> Path:
        """The SQLite file holding job rows, next to the job folders."""
        return self.jobs_dir / "jobs.sqlite"


def _positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise SettingsError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise SettingsError(f"{name} must be at least 1, got {value}")
    return value


def stoptimes_root() -> Path:
    """`$STOPTIMES_HOME`, or `./artifacts` when it is unset (the catalog's fallback)."""
    home = get_config().stoptimes_home
    return home if home is not None else Path.cwd() / "artifacts"


def experiments_dir() -> Path:
    """Saved experiments: `$STOPTIMES_HOME/experiments/<name>.yaml`."""
    return stoptimes_root() / "experiments"


def data_dir() -> Path:
    """Where build jobs write parquet files: `<root>/studio/data/<name>.parquet`."""
    return stoptimes_root() / "studio" / "data"


def diagnosis_dir() -> Path:
    """Latest stored `diagnose` report per dataset: `<root>/studio/diagnosis/<name>.json`."""
    return stoptimes_root() / "studio" / "diagnosis"


def uploads_dir() -> Path:
    """Uploaded or downloaded static GTFS zips: `<root>/studio/uploads/<name>.zip`."""
    return stoptimes_root() / "studio" / "uploads"


def spool_dir() -> Path | None:
    """`STUDIO_SPOOL_DIR`: where the recorder's spools live, if the server may read them."""
    return _optional_path("STUDIO_SPOOL_DIR")


def default_jobs_dir() -> Path:
    return stoptimes_root() / "studio" / "jobs"


def _optional_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw).expanduser() if raw else None


def get_settings() -> StudioSettings:
    """Read settings now (not cached, so tests and the CLI can change the environment)."""
    raw_origins = os.environ.get("STUDIO_CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
    return StudioSettings(
        host=os.environ.get("STUDIO_HOST", DEFAULT_HOST),
        port=_positive_int("STUDIO_PORT", DEFAULT_PORT),
        cors_origins=origins,
        jobs_dir=default_jobs_dir(),
        max_heavy_jobs=_positive_int("STUDIO_MAX_HEAVY_JOBS", DEFAULT_MAX_HEAVY_JOBS),
        max_light_jobs=_positive_int("STUDIO_MAX_LIGHT_JOBS", DEFAULT_MAX_LIGHT_JOBS),
        tokens_file=_optional_path(TOKENS_FILE_ENV),
        max_upload_mb=_positive_int("STUDIO_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB),
        max_fetch_mb=_positive_int("STUDIO_MAX_FETCH_MB", DEFAULT_MAX_FETCH_MB),
        allow_private_fetch=os.environ.get("STUDIO_ALLOW_PRIVATE_FETCH", "").strip() == "1",
    )
