"""The databus prediction engine (O3): Redis in, ``run:<id>:stop_time_updates[<suffix>]`` out.

Every ``interval_s`` (default 10 s):

1. read every in-progress run's latest ping from Redis (:mod:`.ingest`);
2. feed the pings to one run-scoped :class:`~stoptimes.serve.live_session.LiveSession`, the
   same object and the same ``observe`` → ``predict`` calls ``val`` scores (:func:`observe_records`);
3. per run, drop passed stops and stops beyond the horizon cap, write the five-field list and its
   ``:meta`` with a TTL (:mod:`.publish`); a run without predictions keeps its last value;
4. write ``prediction-engine:heartbeat`` (EX ≈ 3 × interval) with run / published / skipped /
   error counts.

The model is loaded once and its ref (alias) re-resolved every ``model_recheck_s``; on a move the
new version is loaded and swapped in, keeping the trip state (D8). The static feed is re-fetched
every ``static_recheck_s`` and, when its bytes changed, the session is rebuilt.

Configuration is environment-first (the container) -- see :meth:`EngineConfig.from_env`.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from stoptimes.core.realtime.gtfsrt_json import VehiclePositionRecord
from stoptimes.serve.databus.ingest import RunPing, read_snapshot
from stoptimes.serve.databus.publish import (
    DEFAULT_UNCERTAINTY_S,
    HorizonUncertainty,
    StopRow,
    build_entries,
    output_key,
    write_heartbeat,
    write_run,
)
from stoptimes.serve.databus.resp import RedisLike

log = logging.getLogger(__name__)

SHADOW_SUFFIX = ":shadow"
DEFAULT_MODEL_REF = "mlflow:stoptimes-bucr@staging"
DEFAULT_STATIC_URL = "http://orchestrator:8000/feed/schedule/feed.zip"


class EngineConfigError(ValueError):
    pass


def _env_float(env: dict[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    return float(raw) if raw not in (None, "") else default


@dataclass(frozen=True)
class EngineConfig:
    model_ref: str = DEFAULT_MODEL_REF
    static_location: str = DEFAULT_STATIC_URL
    interval_s: float = 10.0
    max_horizon_s: float = 20 * 60.0
    key_suffix: str = SHADOW_SUFFIX
    allow_primary_key: bool = False
    """Writing the real key (empty suffix) is G2c: databus's own producer must be removed first."""
    ttl_s: int = 60
    model_recheck_s: float = 300.0
    static_recheck_s: float = 300.0
    evict_every_s: float = 300.0
    default_uncertainty_s: int = DEFAULT_UNCERTAINTY_S
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "stoptimes" / "prediction-engine")
    source_id: str = "databus"
    fallback_timezone: str | None = None
    fallback_holiday_region: str | None = None

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None, **overrides: Any) -> EngineConfig:
        """``STOPTIMES_ENGINE_*`` variables; unset ones keep the defaults above.

        ``STOPTIMES_ENGINE_KEY_SUFFIX`` *unset* means ``:shadow``; set to the empty string it
        means the real key, which also needs ``STOPTIMES_ENGINE_ALLOW_PRIMARY_KEY=1``.
        """
        env = dict(os.environ if environ is None else environ)
        base = cls()
        cfg = cls(
            model_ref=env.get("STOPTIMES_ENGINE_MODEL") or base.model_ref,
            static_location=env.get("STOPTIMES_ENGINE_STATIC") or base.static_location,
            interval_s=_env_float(env, "STOPTIMES_ENGINE_INTERVAL_S", base.interval_s),
            max_horizon_s=_env_float(env, "STOPTIMES_ENGINE_MAX_HORIZON_S", base.max_horizon_s),
            key_suffix=env["STOPTIMES_ENGINE_KEY_SUFFIX"] if "STOPTIMES_ENGINE_KEY_SUFFIX" in env else base.key_suffix,
            allow_primary_key=env.get("STOPTIMES_ENGINE_ALLOW_PRIMARY_KEY", "") in ("1", "true", "yes"),
            ttl_s=int(_env_float(env, "STOPTIMES_ENGINE_TTL_S", base.ttl_s)),
            model_recheck_s=_env_float(env, "STOPTIMES_ENGINE_MODEL_RECHECK_S", base.model_recheck_s),
            static_recheck_s=_env_float(env, "STOPTIMES_ENGINE_STATIC_RECHECK_S", base.static_recheck_s),
            default_uncertainty_s=int(_env_float(env, "STOPTIMES_ENGINE_DEFAULT_UNCERTAINTY_S", base.default_uncertainty_s)),
            cache_dir=Path(env["STOPTIMES_ENGINE_CACHE_DIR"]) if env.get("STOPTIMES_ENGINE_CACHE_DIR") else base.cache_dir,
            fallback_timezone=env.get("STOPTIMES_ENGINE_TIMEZONE") or None,
            fallback_holiday_region=env.get("STOPTIMES_ENGINE_HOLIDAY_REGION") or None,
        )
        cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.interval_s <= 0 or not math.isfinite(self.interval_s):
            raise EngineConfigError(f"interval must be > 0 s, got {self.interval_s}")
        if self.max_horizon_s <= 0:
            raise EngineConfigError(f"max horizon must be > 0 s, got {self.max_horizon_s}")
        if self.ttl_s <= 0:
            raise EngineConfigError(f"ttl must be > 0 s, got {self.ttl_s}")
        if self.key_suffix and not self.key_suffix.startswith(":"):
            raise EngineConfigError(f"key suffix must start with ':' (e.g. ':shadow'), got {self.key_suffix!r}")
        if not self.key_suffix and not self.allow_primary_key:
            raise EngineConfigError(
                "an empty key suffix writes databus's real run:<id>:stop_time_updates (G2c cutover); "
                "set STOPTIMES_ENGINE_ALLOW_PRIMARY_KEY=1 only once databus no longer runs produce_stop_times"
            )

    @property
    def heartbeat_ttl_s(self) -> int:
        return max(1, int(math.ceil(3 * self.interval_s)))


# -- the shared val/engine step ------------------------------------------------------------


def observe_records(session: Any, records: Iterable[VehiclePositionRecord]) -> list[Hashable | Exception]:
    """Feed VehiclePositions records to *session* in epoch order, exactly as ``val`` does.

    Returns, per input record (input order), the session's vehicle-trip key or the
    ``LiveSessionError`` that made the trip unservable.
    """
    from stoptimes.core.features.trip_state import Ping
    from stoptimes.serve.live_session import LiveSessionError

    items = list(records)
    out: list[Hashable | Exception] = [None] * len(items)  # type: ignore[list-item]
    for i in sorted(range(len(items)), key=lambda i: items[i].state.epoch):
        rec = items[i]
        state = rec.state
        try:
            out[i] = session.observe(
                rec.trip_id,
                rec.route_id,
                rec.start_date or None,
                rec.vehicle_id,
                Ping(
                    epoch=state.epoch,
                    lat=state.lat,
                    lon=state.lon,
                    speed=state.speed,
                    status=state.current_status,
                    current_stop_sequence=state.current_stop_sequence,
                ),
            )
        except LiveSessionError as exc:
            out[i] = exc
    return out


def rows_by_key(frame: Any) -> dict[Hashable, list[StopRow]]:
    """``LiveSession.predict`` output grouped by vehicle-trip key ``(trip_id, service_date, vehicle_id)``."""
    grouped: dict[Hashable, list[StopRow]] = {}
    if frame is None or len(frame) == 0:
        return grouped
    cols = zip(
        frame["trip_id"].astype(str),
        frame["start_date"].astype(str),
        frame["vehicle_id"].astype(str),
        frame["stop_sequence_id"].astype(int),
        frame["stop_id"].astype(str),
        frame["horizon_s"].astype(float),
    )
    for trip_id, date, vehicle, seq, stop_id, horizon in cols:
        grouped.setdefault((trip_id, date, vehicle), []).append(StopRow(int(seq), stop_id, float(horizon)))
    return grouped


# -- the engine ------------------------------------------------------------------------------


SessionFactory = Callable[[Any, Any, Any | None], Any]
"""``(loaded_model, static_loader, previous_session) -> LiveSession``."""


def default_session_factory(config: EngineConfig) -> SessionFactory:
    def build(loaded: Any, static_loader: Any, previous: Any | None) -> Any:
        from stoptimes.serve.live_session import LiveSession

        return LiveSession.from_artifact(
            loaded.meta,
            loaded.registry,
            static_loader,
            fallback_timezone=config.fallback_timezone,
            fallback_holiday_region=config.fallback_holiday_region,
            store=previous.store if previous is not None else None,
        )

    return build


class PredictionEngine:
    """See the module docstring. ``model_source`` / ``static_source`` follow :mod:`.sources`."""

    def __init__(
        self,
        config: EngineConfig,
        client: RedisLike,
        model_source: Any,
        static_source: Any,
        *,
        session_factory: SessionFactory | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        config.validate()
        self.config = config
        self.client = client
        self.model_source = model_source
        self.static_source = static_source
        self.session_factory = session_factory or default_session_factory(config)
        self.clock = clock
        self.session: Any = None
        self.loaded: Any = None
        self.uncertainty = HorizonUncertainty(default_s=config.default_uncertainty_s)
        self._next_model_check = 0.0
        self._next_static_check = 0.0
        self._next_evict = 0.0
        self.cycles = 0
        self._adjusted: Counter = Counter()
        self.last_error: str | None = None

    # -- lifecycle -------------------------------------------------------------------

    def start(self) -> None:
        """Load model and static feed (raises: a container that cannot start should exit)."""
        now = self.clock()
        self.static_source.refresh()
        self._install(self.model_source.load(), keep_state=False)
        self._next_model_check = now + self.config.model_recheck_s
        self._next_static_check = now + self.config.static_recheck_s
        self._next_evict = now + self.config.evict_every_s

    def _install(self, loaded: Any, *, keep_state: bool) -> None:
        previous = self.session if keep_state else None
        session = self.session_factory(loaded, self.static_source.loader, previous)
        self.loaded, self.session = loaded, session
        self.uncertainty = HorizonUncertainty.from_meta(loaded.meta, self.config.default_uncertainty_s)

    def _refresh(self, now: float, errors: Counter) -> None:
        if now >= self._next_static_check:
            self._next_static_check = now + self.config.static_recheck_s
            try:
                if self.static_source.refresh():
                    self._install(self.loaded, keep_state=False)  # new trips/shapes: fresh contexts and state
            except Exception as exc:  # noqa: BLE001 - keep serving the previous feed
                errors["static_reload"] += 1
                self.last_error = f"static reload: {exc}"
                log.warning("static reload failed, keeping the previous feed: %s", exc)
        if now >= self._next_model_check:
            self._next_model_check = now + self.config.model_recheck_s
            try:
                moved = self.model_source.check()
                if moved is not None:
                    self._install(moved, keep_state=True)  # trip state is pings, not model output (D8)
            except Exception as exc:  # noqa: BLE001 - keep serving the current version
                errors["model_recheck"] += 1
                self.last_error = f"model recheck: {exc}"
                log.warning("model re-check failed, keeping %s: %s", getattr(self.loaded, "label", None), exc)

    # -- one cycle ---------------------------------------------------------------------

    def cycle(self) -> dict:
        """One read → predict → write pass; returns (and writes) the heartbeat payload."""
        started = self.clock()
        errors: Counter = Counter()
        skipped: Counter = Counter()
        self._adjusted = Counter()
        self._refresh(started, errors)
        published = 0
        n_runs = 0
        try:
            snapshot = read_snapshot(self.client)
            n_runs = snapshot.n_runs
            skipped.update(snapshot.skipped)
            published = self._predict_and_write(snapshot.pings, skipped, errors)
        except Exception as exc:  # noqa: BLE001 - a bad cycle must not kill the loop
            errors["cycle"] += 1
            self.last_error = f"cycle: {exc}"
            log.exception("prediction cycle failed")
        finished = self.clock()
        self.cycles += 1
        payload = {
            "ts": int(finished),
            "cycle": self.cycles,
            "cycle_ms": int(round((finished - started) * 1000)),
            "interval_s": self.config.interval_s,
            "model": getattr(self.loaded, "label", None),
            "static_sha256": (getattr(self.static_source, "sha256", None) or "")[:16] or None,
            "key_suffix": self.config.key_suffix,
            "runs": n_runs,
            "published": published,
            "skipped": dict(sorted(skipped.items())),
            "adjusted": dict(sorted(self._adjusted.items())),
            "errors": sum(errors.values()),
            "error_kinds": dict(sorted(errors.items())),
            "last_error": self.last_error,
        }
        try:
            write_heartbeat(self.client, payload, ttl_s=self.config.heartbeat_ttl_s)
        except Exception as exc:  # noqa: BLE001
            log.warning("heartbeat write failed: %s", exc)
        return payload

    def _predict_and_write(self, pings: Sequence[RunPing], skipped: Counter, errors: Counter) -> int:
        session, loaded = self.session, self.loaded
        t = self.clock()
        observed = observe_records(session, [p.record for p in pings])
        run_by_key: dict[Hashable, RunPing] = {}
        for ping, key in zip(pings, observed):
            if isinstance(key, Exception):
                skipped["unservable_trip"] += 1
                log.debug("run %s trip %s unservable: %s", ping.run_id, ping.record.trip_id, key)
                continue
            run_by_key[key] = ping
        if t >= self._next_evict:
            self._next_evict = t + self.config.evict_every_s
            session.evict(t)
        if not run_by_key:
            return 0
        try:
            frame = session.predict(loaded.model, list(run_by_key), t)
        except Exception as exc:  # noqa: BLE001
            errors["predict"] += 1
            self.last_error = f"predict: {exc}"
            log.exception("model predict failed")
            return 0
        grouped = rows_by_key(frame)
        published = 0
        for key, ping in run_by_key.items():
            rows = grouped.get(_normalize_key(key))
            if not rows:
                skipped["stale_or_no_rows"] += 1
                continue
            state = ping.record.state
            entries, dropped = build_entries(
                rows,
                t,
                current_stop_sequence=state.current_stop_sequence,
                current_status=state.current_status,
                max_horizon_s=self.config.max_horizon_s,
                uncertainty=self.uncertainty,
            )
            for reason, n in dropped.items():
                if n:
                    (self._adjusted if reason == "monotone_adjusted" else skipped)[f"stops_{reason}"] += n
            if not entries:
                skipped["no_entries_kept_last"] += 1
                continue
            try:
                if write_run(
                    self.client,
                    ping.run_id,
                    entries,
                    suffix=self.config.key_suffix,
                    ttl_s=self.config.ttl_s,
                    source_ts=state.epoch,
                    computed_at=t,
                    model=loaded.label,
                ):
                    published += 1
            except Exception as exc:  # noqa: BLE001
                errors["write"] += 1
                self.last_error = f"write {output_key(ping.run_id, self.config.key_suffix)}: {exc}"
                log.warning("write failed for run %s: %s", ping.run_id, exc)
        return published

    # -- loop ------------------------------------------------------------------------

    def run_forever(self, *, max_cycles: int | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        """Cycle every ``interval_s`` (fixed rate; a slow cycle is not followed by a burst)."""
        n = 0
        while max_cycles is None or n < max_cycles:
            begin = self.clock()
            payload = self.cycle()
            log.info(
                "cycle %s: runs=%s published=%s errors=%s skipped=%s (%s ms)",
                payload["cycle"], payload["runs"], payload["published"], payload["errors"],
                payload["skipped"], payload["cycle_ms"],
            )
            n += 1
            if max_cycles is not None and n >= max_cycles:
                break
            sleep(max(0.0, self.config.interval_s - (self.clock() - begin)))


def _normalize_key(key: Hashable) -> Hashable:
    if isinstance(key, tuple) and len(key) == 3:
        return tuple(str(k) for k in key)
    return key
