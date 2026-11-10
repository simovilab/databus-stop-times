"""Turn one run's live predictions into databus's five-field ``stop_time_updates`` list and write it.

Rules (DATABUS_INTEGRATION §3/§5, decided 2026-11-10):

* **Never a passed stop.** With databus's ``run:<id>:vehicle_stop_status`` the vehicle is at or
  before ``current_stop_sequence``: every stop before it is dropped, and the current stop too
  when the status is ``STOPPED_AT`` (its arrival already happened). This is what makes loop
  sections safe: the live matcher may sit on the wrong lap, databus's stop status may not.
* **Horizon cap.** Only stops predicted at most ``max_horizon_s`` (default 20 min) ahead.
* **No past arrivals.** A negative horizon is published as "now".
* **Non-decreasing times.** Along the trip a stop's arrival is lifted to the previous kept stop's
  (GTFS-RT validators reject decreasing times); counted as ``monotone_adjusted``. ``val`` scores
  the raw model output, so this is the one place the engine may differ from a ``val`` preview,
  and only by making a later stop no earlier than the one before it.
* **Uncertainty.** The artifact's ``scores_by_horizon`` MAE for the prediction's horizon bucket;
  without one, :data:`DEFAULT_UNCERTAINTY_S` (databus's ``ETA_DEFAULT_UNCERTAINTY_S``).
* **Last good value.** A run with no entries is *not* written: the previous value stays until
  its TTL expires (databus's producer does the same).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from stoptimes.serve.databus.ingest import STOPPED_AT
from stoptimes.serve.databus.resp import RedisLike
from stoptimes.serve.databus.vendored import keys, stop_time_updates

DEFAULT_UNCERTAINTY_S: int = 120
"""Fallback ``uncertainty`` (s) when the artifact has no per-horizon scores; equals databus's
``ETA_DEFAULT_UNCERTAINTY_S`` so the published value does not change meaning at G2c."""

META_SUFFIX = ":meta"
HEARTBEAT_KEY = "prediction-engine:heartbeat"


@dataclass(frozen=True)
class HorizonUncertainty:
    """``uncertainty`` from horizon-bucket MAE (``ArtifactMetadata.scores_by_horizon``)."""

    buckets: tuple[tuple[float, float, int], ...] = ()
    default_s: int = DEFAULT_UNCERTAINTY_S

    @classmethod
    def from_meta(cls, meta: Any, default_s: int = DEFAULT_UNCERTAINTY_S) -> HorizonUncertainty:
        buckets = []
        for score in getattr(meta, "scores_by_horizon", None) or ():
            hi = math.inf if score.horizon_max_s is None else float(score.horizon_max_s)
            if score.n > 0 and math.isfinite(score.mae_s):
                buckets.append((float(score.horizon_min_s), hi, max(1, int(round(score.mae_s)))))
        return cls(tuple(sorted(buckets)), int(default_s))

    @property
    def source(self) -> str:
        return "scores_by_horizon" if self.buckets else "constant"

    def __call__(self, horizon_s: float) -> int:
        for lo, hi, mae in self.buckets:
            if lo <= horizon_s < hi:
                return mae
        return self.default_s


@dataclass(frozen=True)
class StopRow:
    stop_sequence: int
    stop_id: str
    horizon_s: float


def is_passed(stop_sequence: int, current_stop_sequence: int | None, current_status: str | None) -> bool:
    if current_stop_sequence is None:
        return False
    if stop_sequence < current_stop_sequence:
        return True
    return stop_sequence == current_stop_sequence and current_status == STOPPED_AT


def build_entries(
    rows: Iterable[StopRow],
    t: float,
    *,
    current_stop_sequence: int | None,
    current_status: str | None,
    max_horizon_s: float,
    uncertainty: HorizonUncertainty,
) -> tuple[list[dict], dict[str, int]]:
    """The five-field entries (sorted, one per stop_sequence) and counts of what was dropped."""
    dropped = {"passed": 0, "beyond_horizon": 0, "invalid": 0, "monotone_adjusted": 0}
    horizons: dict[int, tuple[str, float]] = {}
    for row in rows:
        if not math.isfinite(row.horizon_s):
            dropped["invalid"] += 1
            continue
        if is_passed(row.stop_sequence, current_stop_sequence, current_status):
            dropped["passed"] += 1
            continue
        horizons[int(row.stop_sequence)] = (str(row.stop_id), max(0.0, float(row.horizon_s)))
    entries: list[dict] = []
    floor = 0.0
    for seq in sorted(horizons):
        stop_id, horizon = horizons[seq]
        if horizon < floor:  # GTFS-RT: times must not decrease along the trip
            dropped["monotone_adjusted"] += 1
            horizon = floor
        floor = horizon
        if horizon > max_horizon_s:
            dropped["beyond_horizon"] += 1
            continue
        arrival = int(round(t + horizon))
        entries.append(
            {
                stop_time_updates.STOP_SEQUENCE: seq,
                stop_time_updates.STOP_ID: stop_id,
                stop_time_updates.ARRIVAL_TIME: arrival,
                stop_time_updates.DEPARTURE_TIME: arrival,
                stop_time_updates.UNCERTAINTY: uncertainty(horizon),
            }
        )
    return entries, dropped


def output_key(run_id: str, suffix: str) -> str:
    return keys.stop_time_updates_key(run_id) + suffix


def write_run(
    client: RedisLike,
    run_id: str,
    entries: Sequence[dict],
    *,
    suffix: str,
    ttl_s: int,
    source_ts: float,
    computed_at: float,
    model: str,
) -> bool:
    """SET the projection and its ``:meta`` sibling (both EX ``ttl_s``). False (nothing written) when empty."""
    if not entries:
        return False
    payload = stop_time_updates.to_redis(list(entries))  # strict: raises on a malformed entry
    key = output_key(run_id, suffix)
    meta = {"source_ts": int(source_ts), "computed_at": int(computed_at), "model": model}
    client.set(key, payload, ex=int(ttl_s))
    client.set(key + META_SUFFIX, json.dumps(meta), ex=int(ttl_s))
    return True


def write_heartbeat(client: RedisLike, payload: dict, *, ttl_s: int) -> None:
    client.set(HEARTBEAT_KEY, json.dumps(payload, sort_keys=True), ex=int(ttl_s))
