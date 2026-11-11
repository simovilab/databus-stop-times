"""Agency profiles and their pins, read the way `stoptimes models pins` reads them.

The profile directory is `$STOPTIMES_SOURCES`, else `examples/agencies` (relative to the
working directory), exactly as in the CLI. It is read at call time, never at import time.
Promote and rollback never write here directly: they run the CLI (`models_cli.py`).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

SOURCES_ENV = "STOPTIMES_SOURCES"
DEFAULT_SOURCES_DIR = "examples/agencies"
PROFILE_SUFFIX = ".yaml"


class ProfileError(ValueError):
    """An agency profile or its promotion history cannot be read."""


@dataclass(frozen=True)
class PinRow:
    """One row of `stoptimes models pins --json` for one source."""

    source: str
    pin: str
    artifact_id: str | None
    promotions: int
    in_profile: bool  # False for a history-only row
    previous_artifact_id: str | None = None  # the entry a rollback would restore


def sources_dir() -> Path:
    """`$STOPTIMES_SOURCES`, else `examples/agencies`, as the CLI resolves it."""
    return Path(os.environ.get(SOURCES_ENV) or DEFAULT_SOURCES_DIR)


def list_sources(directory: Path) -> list[str]:
    """Agency ids with a profile (`<id>.yaml`) in `directory`, sorted."""
    if not directory.is_dir():
        return []
    return sorted(p.stem for p in directory.glob(f"*{PROFILE_SUFFIX}") if p.is_file())


def profile_path(directory: Path, source: str) -> Path:
    return directory / f"{source}{PROFILE_SUFFIX}"


def _profile_pins(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ProfileError(f"cannot read agency profile {path.name}: {exc}") from None
    if not isinstance(data, dict):
        raise ProfileError(f"agency profile {path.name} is not a mapping")
    pins = ((data.get("serving") or {}).get("selection") or {}).get("pins") or {}
    if not isinstance(pins, dict):
        raise ProfileError(f"agency profile {path.name}: serving.selection.pins is not a mapping")
    return pins


def _history(path: Path) -> dict[str, list[dict[str, Any]]]:
    from stoptimes.models.common.promotion import load_history, promotions_path

    try:
        return load_history(promotions_path(path))
    except (OSError, ValueError) as exc:
        raise ProfileError(f"cannot read the promotion history of {path.name}: {exc}") from None


def pin_rows(directory: Path, source: str) -> list[PinRow]:
    """The rows `stoptimes models pins --source <source> --json` prints, in the same order."""
    from stoptimes.models.common.promotion import current_promotion

    path = profile_path(directory, source)
    pins = _profile_pins(path)
    history = _history(path)
    rows = [
        PinRow(source, pin, artifact_id, len(history.get(pin, [])), True, _previous(history, pin))
        for pin, artifact_id in sorted(pins.items())
    ]
    for pin in sorted(set(history) - set(pins)):
        entry = current_promotion(history, pin)
        artifact_id = entry["artifact_id"] if entry else None
        rows.append(
            PinRow(source, pin, artifact_id, len(history[pin]), False, _previous(history, pin))
        )
    return rows


def _previous(history: dict[str, list[dict[str, Any]]], pin: str) -> str | None:
    """The artifact `rollback_target` would restore: the entry under the current one."""
    entries = history.get(pin) or []
    if len(entries) < 2:
        return None
    value = entries[-2].get("artifact_id")
    return str(value) if value is not None else None


def current_pins(directory: Path) -> list[PinRow]:
    """Every pin set in any profile (not history-only rows); unreadable profiles are skipped."""
    rows: list[PinRow] = []
    for source in list_sources(directory):
        try:
            pins = _profile_pins(profile_path(directory, source))
        except ProfileError as exc:
            logger.warning("skipping pins of %s: %s", source, exc)
            continue
        rows.extend(PinRow(source, pin, aid, 0, True) for pin, aid in sorted(pins.items()))
    return rows
