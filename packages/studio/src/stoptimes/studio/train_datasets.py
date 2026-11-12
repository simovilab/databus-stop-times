"""Which features a dataset can train on (the Train builder's guard and picker data).

A live frame (`stoptimes data frame --live`) holds only `LIVE_FEATURES`; `train run` picks the
live trainer when a selected dataset has `<frame>.assets/live.json` next to its parquet, and that
trainer refuses any other feature late. This module spots the same datasets up front, by the same
rule and without reading any data. For other frames nothing is checked: their feature columns are
derived by the registry, so the parquet schema alone does not say what is usable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from stoptimes.core.catalog.models import DatasetEntry
from stoptimes.core.catalog.store import Catalog
from stoptimes.core.features.live import LIVE_FEATURES
from stoptimes.studio.experiments import ExperimentError, problem
from stoptimes.studio.schemas import TrainDataset

log = logging.getLogger(__name__)
LIVE_MANIFEST = "live.json"  # `stoptimes.train.live_frame.LIVE_ASSETS_MANIFEST`
SHOWN = 8


def is_live_frame(location: str | Path) -> bool:
    frame = Path(location)
    return frame.exists() and (frame.with_suffix(".assets") / LIVE_MANIFEST).is_file()


def _candidates(name: str, entry: DatasetEntry | None) -> list[Path]:
    if entry is not None:
        return [Path(entry.location)]
    try:
        from stoptimes.models.common.data import _default_dataset_search_paths
    except ImportError:
        return []
    return [Path(p) for p in _default_dataset_search_paths(name)]


def live_frame_name(names: list[str]) -> str | None:
    """The first selected dataset that is a live frame (the one `train run` would use), or None."""
    try:
        catalog = Catalog()
        for name in names:
            if any(is_live_frame(p) for p in _candidates(name, catalog.get(name))):
                return name
    except Exception:  # noqa: BLE001 - a check never blocks on an unreadable catalog
        log.warning("live frame check skipped: the catalog could not be read", exc_info=True)
    return None


def refusal(name: str, features: list[str]) -> str | None:
    """Plain words for features a live frame lacks, or None when all are there."""
    bad = [f for f in features if f not in LIVE_FEATURES]
    if not bad:
        return None
    shown = ", ".join(bad[:SHOWN]) + (f" and {len(bad) - SHOWN} more" if len(bad) > SHOWN else "")
    return (
        f"not available in live frame {name}: {shown}; a live frame has: {', '.join(LIVE_FEATURES)}"
    )


def check_features(experiment: dict[str, Any]) -> None:
    """Raise `ExperimentError(422)` on `features` when the experiment's live frame lacks any."""
    features = [str(f) for f in experiment.get("features") or []]
    data = experiment.get("data") or {}
    names = [*(data.get("datasets") or []), *(data.get("sources") or [])]
    if not features or not names:
        return
    live = live_frame_name(names)
    message = refusal(live, features) if live else None
    if message:
        raise ExperimentError(422, [problem(["features"], message)])


def trainable_datasets() -> list[TrainDataset]:
    """Registered frames, for the builder's dataset picker; live ones list their features."""
    out: list[TrainDataset] = []
    for entry in Catalog().list():
        if entry.kind.value != "frame":
            continue
        live = is_live_frame(entry.location)
        out.append(
            TrainDataset(
                name=entry.name,
                kind=entry.kind.value,
                live=live,
                features=list(LIVE_FEATURES) if live else None,
                date_start=entry.date_start,
                date_end=entry.date_end,
                row_count=entry.row_count,
            )
        )
    return sorted(out, key=lambda d: d.name)
