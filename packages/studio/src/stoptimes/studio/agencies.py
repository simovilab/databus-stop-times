"""Agency files (`<name>.yaml` in the sources directory) created, replaced and deleted by the API.

The body is the agency config as JSON. It is checked with the contract the loader uses
(`stoptimes.core.domain.models.SourceConfig`, as `val.feeds.source_config` builds it) plus the
profile keys `stoptimes.core.config` reads (timezone, holiday region, serving pins) and the
per-feed formats `val` reads. Problems come back as FastAPI-style 422 `detail` lists with `loc`
relative to the config. Files are written atomically; names match `SOURCE_ID_PATTERN` so a path
can only ever be `<directory>/<name>.yaml`.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import ValidationError
from stoptimes.core.catalog.store import Catalog
from stoptimes.core.config import sources_search_path
from stoptimes.core.domain.models import SourceConfig
from stoptimes.studio.schemas import SOURCE_ID_PATTERN, SourceDoc, SourcesCapability

SUFFIX = ".yaml"
RESERVED = frozenset({"check"})  # would clash with `POST /api/sources/check`
FEED_FORMATS = ("json", "pb", "auto")
PROFILE_KEYS = frozenset({"timezone", "holiday_region", "serving"})
FORMAT_KEYS = frozenset({"vehicle_positions_format", "trip_updates_format"})
SECRET_KEYS = ("headers", "auth")
_NAME = re.compile(SOURCE_ID_PATTERN)


class AgencyError(RuntimeError):
    """A failure the API reports with `status_code` and `detail` (a string or a 422 list)."""

    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


def problem(loc: list[str | int], msg: str, kind: str = "value_error") -> dict[str, Any]:
    return {"loc": loc, "msg": msg, "type": kind}


def check_name(name: str) -> str:
    if not _NAME.fullmatch(name) or name in RESERVED:
        raise AgencyError(422, [problem(["name"], f"{name!r} is not a valid source name")])
    return name


# --- where files live --------------------------------------------------------------------


def write_dir(app_state: object) -> Path:
    """Where new files go: the app's `sources_dir`, else the first `STOPTIMES_SOURCES` entry,
    else `./examples/agencies` (the search path's own order)."""
    explicit = getattr(app_state, "sources_dir", None)
    return sources_search_path(explicit)[0]


def _search_dirs(app_state: object) -> list[Path]:
    return sources_search_path(getattr(app_state, "sources_dir", None))


def writable_problem(directory: Path) -> str | None:
    if not directory.is_dir():
        return f"the sources directory {str(directory)!r} does not exist"
    if not os.access(directory, os.W_OK | os.X_OK):
        return f"the sources directory {str(directory)!r} is not writable"
    return None


def capability(directory: Path) -> SourcesCapability:
    reason = writable_problem(directory)
    return SourcesCapability(can_edit=reason is None, directory=str(directory), reason=reason)


def _path_of(directory: Path, name: str) -> Path:
    path = directory / f"{check_name(name)}{SUFFIX}"
    if path.parent != directory:  # cannot happen with the pattern; stay safe
        raise AgencyError(422, [problem(["name"], "invalid source name")])
    return path


# --- validation --------------------------------------------------------------------------


def _pydantic_problems(exc: ValidationError) -> list[dict[str, Any]]:
    return [
        problem(list(err["loc"]), err["msg"], err["type"])
        for err in exc.errors(include_url=False, include_context=False, include_input=False)
    ]


def _extra_problems(raw: dict[str, Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    known = set(SourceConfig.model_fields) | PROFILE_KEYS | FORMAT_KEYS
    for key in raw:
        if key not in known:
            found.append(problem([str(key)], f"unknown key {key!r}", "extra_forbidden"))
    for key in ("vehicle_positions_url", "trip_updates_url"):
        value = raw.get(key)
        if isinstance(value, str) and not value.startswith(("http://", "https://")):
            found.append(problem([key], "must be an http:// or https:// URL"))
    for key in FORMAT_KEYS:
        if key in raw and raw[key] not in FEED_FORMATS:
            found.append(problem([key], f"must be one of {', '.join(FEED_FORMATS)}"))
    tz = raw.get("timezone")
    if tz is not None:
        try:
            ZoneInfo(str(tz))
        except (ZoneInfoNotFoundError, ValueError, OSError):
            found.append(problem(["timezone"], f"{tz!r} is not an IANA time zone name"))
    region = raw.get("holiday_region")
    if region is not None and not isinstance(region, str):
        found.append(problem(["holiday_region"], "must be text or null"))
    found.extend(_serving_problems(raw.get("serving")))
    for key in ("poll_interval_s",):
        if isinstance(raw.get(key), int) and raw[key] < 1:
            found.append(problem([key], "must be at least 1"))
    for key in ("arrival_radius_m", "dwell_s", "shape_threshold_m"):
        if isinstance(raw.get(key), int | float) and raw[key] < 0:
            found.append(problem([key], "must not be negative"))
    return found


def _serving_problems(serving: Any) -> list[dict[str, Any]]:
    if serving is None:
        return []
    if not isinstance(serving, dict):
        return [problem(["serving"], "must be an object")]
    found = []
    for key, value in serving.items():
        if key not in ("primary_model", "fallback_model"):
            found.append(problem(["serving", str(key)], f"unknown key {key!r}", "extra_forbidden"))
        elif value is not None and not isinstance(value, str):
            found.append(problem(["serving", key], "must be text or null"))
    return found


def validate(raw: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    """The dict to write for `raw`, or `AgencyError(422, [...])` listing every problem."""
    found: list[dict[str, Any]] = []
    try:
        config = SourceConfig.model_validate(raw)
    except ValidationError as exc:
        found.extend(_pydantic_problems(exc))
        config = None
    found.extend(_extra_problems(raw))
    if config is not None:
        if not _NAME.fullmatch(config.name) or config.name in RESERVED:
            found.append(problem(["name"], f"{config.name!r} is not a valid source name"))
        elif name is not None and config.name != name:
            msg = f"name must equal the path name {name!r}, got {config.name!r}"
            found.insert(0, problem(["name"], msg))
    if found or config is None:
        raise AgencyError(422, found)
    data = config.model_dump(mode="json", exclude_none=True)
    extras = {k: raw[k] for k in (*PROFILE_KEYS, *FORMAT_KEYS) if k in raw}
    return {**data, **extras}


# --- reading -----------------------------------------------------------------------------


def _redact(config: dict[str, Any]) -> dict[str, Any]:
    out = dict(config)
    for key in SECRET_KEYS:
        value = out.get(key)
        if isinstance(value, dict):
            out[key] = {k: "***" for k in value}
    return out


def _find(app_state: object, name: str) -> Path:
    for directory in _search_dirs(app_state):
        candidate = _path_of(Path(directory), name)
        if candidate.is_file():
            return candidate
    raise AgencyError(404, f"no source named {name!r}")


def get(app_state: object, name: str, *, reveal: bool) -> SourceDoc:
    path = _find(app_state, name)
    try:
        text = path.read_text(encoding="utf-8")
        config = yaml.safe_load(text) or {}
        modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    except (OSError, yaml.YAMLError) as exc:
        raise AgencyError(409, f"source {name!r} cannot be read: {type(exc).__name__}") from None
    if not isinstance(config, dict):
        raise AgencyError(409, f"source {name!r} is not a YAML mapping")
    if reveal:
        return SourceDoc(name=name, config=config, yaml=text, modified_at=modified)
    return SourceDoc(name=name, config=_redact(config), modified_at=modified, redacted=True)


# --- writing -----------------------------------------------------------------------------


def _require_writable(directory: Path) -> None:
    reason = writable_problem(directory)
    if reason is not None:
        raise AgencyError(409, reason)


def _write_tmp(directory: Path, name: str, data: dict[str, Any]) -> Path:
    tmp = directory / f".{name}{SUFFIX}.{os.getpid()}.tmp"
    try:
        tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise AgencyError(409, f"cannot write to the sources directory: {exc.strerror}") from None
    return tmp


def create(app_state: object, raw: dict[str, Any]) -> SourceDoc:
    data = validate(raw)
    name = data["name"]
    directory = write_dir(app_state)
    _require_writable(directory)
    path = _path_of(directory, name)
    tmp = _write_tmp(directory, name, data)
    try:
        os.link(tmp, path)  # fails if the file exists, so two creates cannot both win
    except FileExistsError:
        raise AgencyError(409, f"a source named {name!r} already exists") from None
    except OSError as exc:
        raise AgencyError(409, f"cannot write to the sources directory: {exc.strerror}") from None
    finally:
        tmp.unlink(missing_ok=True)
    return get(app_state, name, reveal=True)


def replace(app_state: object, name: str, raw: dict[str, Any]) -> SourceDoc:
    check_name(name)
    data = validate(raw, name)
    directory = write_dir(app_state)
    _require_writable(directory)
    path = _path_of(directory, name)
    if not path.is_file():
        raise AgencyError(404, f"no source named {name!r} in the sources directory")
    tmp = _write_tmp(directory, name, data)
    try:
        os.replace(tmp, path)
    except OSError as exc:
        raise AgencyError(409, f"cannot write to the sources directory: {exc.strerror}") from None
    finally:
        tmp.unlink(missing_ok=True)
    return get(app_state, name, reveal=True)


def datasets_using(name: str) -> list[str]:
    try:
        return sorted(e.name for e in Catalog().list() if e.source_id == name)
    except (OSError, ValueError) as exc:
        raise AgencyError(500, f"the data catalog cannot be read: {exc}") from exc


def delete(app_state: object, name: str) -> None:
    check_name(name)
    directory = write_dir(app_state)
    _require_writable(directory)
    path = _path_of(directory, name)
    if not path.is_file():
        raise AgencyError(404, f"no source named {name!r} in the sources directory")
    users = datasets_using(name)
    if users:
        listed = ", ".join(users[:10]) + (" ..." if len(users) > 10 else "")
        raise AgencyError(409, f"source {name!r} is still used by dataset(s): {listed}")
    try:
        path.unlink()
    except OSError as exc:
        raise AgencyError(409, f"cannot delete the file: {exc.strerror}") from None
