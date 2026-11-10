"""Where the engine's model and static GTFS come from, and how it notices they changed.

* **Model.** ``mlflow:<name>@<alias>`` / ``mlflow:<name>/<version>`` against ``$STOPTIMES_MLFLOW``
  (credentials from MLflow's own ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD``),
  or ``stoptimes:<artifact_id>`` / a bare artifact id in ``$STOPTIMES_REGISTRY`` (a directory, the
  local fallback). Resolved and loaded **once**; :meth:`ModelSource.check` re-resolves the alias
  (one registry call, no download unless the version moved). MLflow is never called per prediction.
* **Static GTFS.** databus's ``/feed/schedule/feed.zip`` (or a local path). Downloaded into a cache
  directory and identified by its sha256, so a reload only happens when the bytes change.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MLFLOW_PREFIX = "mlflow:"
LOCAL_PREFIX = "stoptimes:"


@dataclass(frozen=True)
class LoadedModel:
    ref: str
    version_key: str
    """Identity of what the ref resolved to (``name/version`` or the artifact id): a change means reload."""
    label: str
    """What ``:meta.model`` says, e.g. ``stoptimes-bucr/1``."""
    meta: Any
    registry: Any
    model: Any


def _resolve(ref: str) -> tuple[Any, str, Any]:
    """``(registry, version_key, meta)`` for *ref* (no model download)."""
    from stoptimes.core.registry import MLFLOW_ENV, RegistryError, mlflow_registry, open_registry

    if ref.startswith(MLFLOW_PREFIX):
        registry = mlflow_registry()
        if registry is None:
            raise RegistryError(f"model {ref!r} needs an MLflow server: set {MLFLOW_ENV}=https://<host>")
        version = registry.resolve(ref[len(MLFLOW_PREFIX) :])  # type: ignore[attr-defined]
        return registry, f"{version.name}/{version.version}", version.meta
    artifact_id = ref[len(LOCAL_PREFIX) :] if ref.startswith(LOCAL_PREFIX) else ref
    registry = open_registry()
    meta = registry.get(artifact_id)
    if meta is None:
        raise RegistryError(f"artifact {artifact_id!r} not found in registry {registry.uri}")
    return registry, meta.artifact_id, meta


class ModelSource:
    """Holds the loaded model for one ref; see the module docstring."""

    def __init__(self, ref: str) -> None:
        self.ref = ref
        self.current: LoadedModel | None = None

    def load(self) -> LoadedModel:
        from stoptimes.serve.model_loading import load_artifact_model

        registry, version_key, meta = _resolve(self.ref)
        model = load_artifact_model(meta, registry)
        self.current = LoadedModel(self.ref, version_key, version_key, meta, registry, model)
        log.info("model %s -> %s (artifact %s)", self.ref, version_key, meta.artifact_id)
        return self.current

    def check(self) -> LoadedModel | None:
        """The newly loaded model when the ref now resolves elsewhere, else None.

        A failure (registry down, refused artifact) keeps the current model and is re-raised
        for the caller to count; the caller keeps serving.
        """
        _registry, version_key, _meta = _resolve(self.ref)
        if self.current is not None and version_key == self.current.version_key:
            return None
        previous = self.current
        loaded = self.load()
        log.info("model %s moved: %s -> %s", self.ref, previous.version_key if previous else None, version_key)
        return loaded


class StaticSource:
    """The static GTFS feed, cached by content hash."""

    def __init__(self, location: str, cache_dir: Path, *, source_id: str = "databus", timeout_s: float = 30.0) -> None:
        self.location = location
        self.cache_dir = Path(cache_dir)
        self.source_id = source_id
        self.timeout_s = timeout_s
        self.sha256: str | None = None
        self.loader: Any = None

    def _fetch(self) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_dir / "feed.zip.part"
        if self.location.startswith(("http://", "https://")):
            with urllib.request.urlopen(self.location, timeout=self.timeout_s) as resp, open(tmp, "wb") as fh:  # noqa: S310 - configured URL
                shutil.copyfileobj(resp, fh)
        else:
            shutil.copyfile(self.location, tmp)
        return tmp

    def refresh(self) -> bool:
        """Fetch the feed; True when it is new (first load or changed bytes) and a new loader is ready.

        Raises on fetch/parse failure; the previous loader (if any) is left in place.
        """
        from stoptimes.core.readers import read_static

        tmp = self._fetch()
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest == self.sha256:
            tmp.unlink(missing_ok=True)
            return False
        final = self.cache_dir / f"feed-{digest[:16]}.zip"
        tmp.replace(final)
        loader, feed = read_static(str(final), self.source_id)
        if loader is None:
            raise ValueError(f"static feed {self.location!r} lacks required tables: {feed.missing_required()}")
        for old in self.cache_dir.glob("feed-*.zip"):
            if old != final:
                old.unlink(missing_ok=True)
        self.sha256, self.loader = digest, loader
        log.info("static feed %s loaded (sha256 %s)", self.location, digest[:12])
        return True
