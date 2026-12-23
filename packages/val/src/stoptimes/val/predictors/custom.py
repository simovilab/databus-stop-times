"""`custom:<name>` predictors: any Python model, one folder each.

A folder holds `predictor.py`, whose `build()` returns an object with the usual
`predict(trip, upcoming_stops, latest_position, trip_updates)`, next to the model's own files
and an optional `model.yaml` description. Folders live in `$STOPTIMES_CUSTOM_MODELS`, else
`$STOPTIMES_HOME/custom-models`, else `./artifacts/custom-models`.

The code runs inside the validator with its full rights: only put models there that you trust.

Three things keep a comparison fair and a run alive:

- the agency's own predictions are never handed to the model (`trip_updates` is always None);
- a model that cannot load is reported as that predictor's error; the others still run;
- a SHA-256 of the folder is recorded with every run.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import re
import sys
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml
from stoptimes.core.config import get_config
from stoptimes.val.predictors.base import StopPrediction

log = logging.getLogger(__name__)

PREFIX = "custom:"
CUSTOM_MODELS_ENV = "STOPTIMES_CUSTOM_MODELS"
ENTRY_FILE = "predictor.py"
CARD_FILE = "model.yaml"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}")
# Loading swaps sys.path and sys.modules, which are shared by the whole process.
_LOAD_LOCK = threading.Lock()


# ── Folders ───────────────────────────────────────────────────────────────────


def custom_models_dir() -> Path:
    explicit = os.environ.get(CUSTOM_MODELS_ENV)
    if explicit:
        return Path(explicit).expanduser().resolve()
    home = get_config().stoptimes_home
    return (home or Path("artifacts").resolve()) / "custom-models"


def custom_model_folder(name: str) -> Path | None:
    """The folder of model *name*, or None if the name is unsafe or has no `predictor.py`."""
    if not _NAME.fullmatch(name):
        return None
    folder = custom_models_dir() / name
    return folder if (folder / ENTRY_FILE).is_file() else None


@dataclass(frozen=True)
class CustomModel:
    """What `model.yaml` says about one model. `problem` is set when it cannot be read."""

    name: str
    description: str | None = None
    author: str | None = None
    routes: tuple[str, ...] = ()
    first_day: str | None = None
    last_day: str | None = None
    problem: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "predictor_id": f"{PREFIX}{self.name}",
            "name": self.name,
            "description": self.description,
            "author": self.author,
            "routes": list(self.routes),
            "first_day": self.first_day,
            "last_day": self.last_day,
            "problem": self.problem,
        }


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _read_card(folder: Path) -> CustomModel:
    path = folder / CARD_FILE
    if not path.is_file():
        return CustomModel(folder.name)
    try:
        card = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(card, dict):
            raise ValueError("expected `key: value` lines")
        days = card.get("training_data") or {}
        if not isinstance(days, dict):
            raise ValueError("training_data needs first_day and last_day")
        routes = card.get("routes") or []
        return CustomModel(
            name=folder.name,
            description=_text(card.get("description")),
            author=_text(card.get("author")),
            routes=tuple(str(r) for r in (routes if isinstance(routes, list) else [routes])),
            first_day=_text(days.get("first_day")),
            last_day=_text(days.get("last_day")),
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        reason = str(exc).splitlines()[0]
        return CustomModel(folder.name, problem=f"{CARD_FILE} could not be read: {reason}")


def list_custom_models() -> list[CustomModel]:
    root = custom_models_dir()
    if not root.is_dir():
        return []
    folders = (custom_model_folder(p.name) for p in sorted(root.iterdir()))
    return [_read_card(folder) for folder in folders if folder is not None]


def fingerprint(folder: Path) -> str:
    """SHA-256 over every file's path and content, leaving out caches and hidden files."""
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        skipped = any(part == "__pycache__" or part.startswith(".") for part in relative.parts)
        if skipped or not path.is_file():
            continue
        with path.open("rb") as fh:
            content = hashlib.file_digest(fh, "sha256").hexdigest()
        digest.update(f"{relative.as_posix()}\0{content}\n".encode())
    return digest.hexdigest()


# ── Loading ───────────────────────────────────────────────────────────────────


def _own_module_names(folder: Path) -> set[str]:
    files = {p.stem for p in folder.glob("*.py")}
    return files | {p.parent.name for p in folder.glob("*/__init__.py")}


@contextmanager
def _own_imports(folder: Path) -> Iterator[None]:
    """Let the model import its own files without them meeting another model's.

    Two models may both ship a `features.py`. Each one's modules are importable only while it
    loads; afterwards the model keeps its own references and the names are free again.
    """

    def is_own(name: str) -> bool:
        return name.partition(".")[0] in own_names

    own_names = _own_module_names(folder)
    path_before = list(sys.path)
    hidden = {n: m for n, m in list(sys.modules.items()) if is_own(n)}
    for name in hidden:
        del sys.modules[name]
    sys.path.insert(0, str(folder))
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for name in [n for n in list(sys.modules) if is_own(n)]:
            del sys.modules[name]
        sys.modules.update(hidden)
        sys.path[:] = path_before


def _import_entry(name: str, folder: Path) -> ModuleType:
    module_name = f"_stoptimes_custom_{re.sub(r'[^A-Za-z0-9]', '_', name)}"
    spec = importlib.util.spec_from_file_location(module_name, folder / ENTRY_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {ENTRY_FILE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclasses look their module up while being defined
    spec.loader.exec_module(module)
    return module


def _load(name: str, folder: Path) -> Any:
    with _LOAD_LOCK, _own_imports(folder):
        build = getattr(_import_entry(name, folder), "build", None)
        if not callable(build):
            raise TypeError(f"{ENTRY_FILE} has no build() function")
        model = build()
    if not callable(getattr(model, "predict", None)):
        raise TypeError("build() returned an object without predict()")
    return model


class CustomModelPredictor:
    """Runs one custom model. Never raises while being built: see `load_error`."""

    accepts_position_history = True

    def __init__(self, name: str) -> None:
        self.predictor_id = f"{PREFIX}{name}"
        self.fingerprint: str | None = None
        self.load_error: str | None = None
        self._model: Any = None
        folder = custom_model_folder(name)
        if folder is None:
            self.load_error = f"no custom model {name!r} in {custom_models_dir()}"
            return
        try:
            self.fingerprint = fingerprint(folder)
            self._model = _load(name, folder)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - someone else's code
            self._fail("could not load", exc)

    def _fail(self, what: str, exc: BaseException) -> None:
        log.warning("%s %s", self.predictor_id, what, exc_info=exc)
        self.load_error = f"{what}: {type(exc).__name__}: {exc}"

    def attach_static_loader(self, static_loader: Any) -> None:
        attach = getattr(self._model, "attach_static_loader", None)
        if self.load_error or not callable(attach):
            return
        try:
            attach(static_loader)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - someone else's code
            self._fail("could not read the schedule", exc)

    def predict(
        self,
        trip: Any,
        upcoming_stops: list[Any],
        latest_position: Any,
        trip_updates: Any = None,  # noqa: ARG002 - withheld from the model on purpose
        *,
        position_history: list[Any] | None = None,
    ) -> list[StopPrediction]:
        if self.load_error:
            raise RuntimeError(self.load_error)
        extra = (
            {"position_history": position_history}
            if getattr(self._model, "accepts_position_history", False)
            else {}
        )
        return self._model.predict(trip, upcoming_stops, latest_position, None, **extra)


def custom_fingerprints(predictors: Iterable[Any]) -> dict[str, str]:
    """`{predictor_id: sha256}` of the custom models among *predictors*."""
    return {
        p.predictor_id: p.fingerprint
        for p in predictors
        if isinstance(p, CustomModelPredictor) and p.fingerprint
    }


def installed_fingerprints(predictor_ids: Iterable[str]) -> dict[str, str]:
    """Like `custom_fingerprints`, from the folders as they are now (for `val backtest`)."""
    folders = {
        pid: custom_model_folder(pid.removeprefix(PREFIX))
        for pid in predictor_ids
        if pid.startswith(PREFIX)
    }
    return {pid: fingerprint(folder) for pid, folder in folders.items() if folder}
