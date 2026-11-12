"""`POST /api/sources/check`: fetch a URL and say what it is. Nothing is stored.

The download goes through `stoptimes.studio.fetch.fetch` (its safety rules apply). Recognises
GTFS-realtime (JSON or protobuf) and static GTFS zips; anything else is reported plainly.
"""

from __future__ import annotations

import json
import tempfile
import time
from datetime import UTC, datetime
from typing import Any

from stoptimes.studio import fetch as fetcher
from stoptimes.studio.gtfs_zip import NotAGtfsZip, inspect_zip
from stoptimes.studio.schemas import FeedCheck, RealtimeFindings, StaticFindings

SPOOL_BYTES = 8 * 2**20
RT_MAX_BYTES = 64 * 2**20  # a realtime feed bigger than this is not read
ZIP_MAGIC = b"PK\x03\x04"
SAMPLE_ROUTES = 5


def _first(d: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in d:
            return d[key]
    return None


def _decode_json(data: bytes) -> dict[str, Any] | None:
    try:
        doc = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return None
    if isinstance(doc, dict) and isinstance(doc.get("header"), dict):
        return doc
    return None


def _decode_pb(data: bytes) -> dict[str, Any] | None:
    try:
        from stoptimes.val.feeds.pb import feed_message_to_dict

        doc = feed_message_to_dict(data)
    except Exception:  # noqa: BLE001 - DecodeError, ImportError: either way "not a pb feed"
        return None
    header = doc.get("header") or {}
    return doc if header.get("gtfs_realtime_version") else None


def _realtime(doc: dict[str, Any], fmt: str) -> RealtimeFindings:
    entities = [e for e in (doc.get("entity") or []) if isinstance(e, dict)]
    counts = {"vehicle_positions": 0, "trip_updates": 0, "alerts": 0}
    routes: list[str] = []
    for entity in entities:
        vehicle = entity.get("vehicle")
        update = _first(entity, "trip_update", "tripUpdate")
        counts["vehicle_positions"] += isinstance(vehicle, dict)
        counts["trip_updates"] += isinstance(update, dict)
        counts["alerts"] += isinstance(entity.get("alert"), dict)
        for part in (vehicle, update):
            trip = _first(part, "trip") if isinstance(part, dict) else None
            route = _first(trip, "route_id", "routeId") if isinstance(trip, dict) else None
            if route is not None and str(route) not in routes and len(routes) < SAMPLE_ROUTES:
                routes.append(str(route))
    header = doc.get("header") or {}
    stamp: datetime | None = None
    age: float | None = None
    raw_ts = header.get("timestamp")
    try:
        if raw_ts is not None and int(raw_ts) > 0:
            stamp = datetime.fromtimestamp(int(raw_ts), tz=UTC)
            age = round(time.time() - int(raw_ts), 1)
    except (ValueError, OverflowError, OSError):
        stamp = None
    return RealtimeFindings(
        format=fmt,  # type: ignore[arg-type]
        version=_first(header, "gtfs_realtime_version", "gtfsRealtimeVersion"),
        header_timestamp=stamp,
        age_s=age,
        entities=len(entities),
        counts=counts,
        sample_route_ids=routes,
    )


def _try_realtime(data: bytes) -> RealtimeFindings | None:
    if len(data) > RT_MAX_BYTES:
        return None
    for decode, fmt in ((_decode_json, "json"), (_decode_pb, "pb")):
        doc = decode(data)
        if doc is not None:
            return _realtime(doc, fmt)
    return None


def _realtime_summary(rt: RealtimeFindings) -> str:
    c = rt.counts
    text = (
        f"GTFS-realtime ({rt.format}): {c['vehicle_positions']} vehicle position(s), "
        f"{c['trip_updates']} trip update(s), {c['alerts']} alert(s)"
    )
    if rt.age_s is not None:
        text += f"; the feed header is {rt.age_s:.0f} s old"
    return text + "."


def check_feed(url: str, kind: str | None = None) -> FeedCheck:
    """Fetch `url` and describe it. Raises `fetch.FetchError` if it cannot be fetched."""
    with tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES) as sink:
        got = fetcher.fetch(url, sink)
        base = {
            "host": got.host,
            "status": got.status,
            "content_type": got.content_type,
            "size_bytes": got.size,
        }
        if not 200 <= got.status < 300:
            return FeedCheck(
                **base,
                kind="unknown",
                recognised=False,
                summary=f"The server answered HTTP {got.status}, so nothing was read.",
            )
        sink.seek(0)
        head = sink.read(4)
        sink.seek(0)
        is_zip = head == ZIP_MAGIC
        if is_zip or kind == "static":
            return _static_result(sink, base)
        realtime = _try_realtime(sink.read())
    if realtime is not None:
        return FeedCheck(
            **base,
            kind="gtfs_realtime",
            recognised=True,
            summary=_realtime_summary(realtime),
            realtime=realtime,
        )
    return _unknown(base)


def _static_result(sink: Any, base: dict[str, Any]) -> FeedCheck:
    try:
        listing = inspect_zip(sink)
    except NotAGtfsZip as exc:
        return FeedCheck(
            **base, kind="unknown", recognised=False, summary=f"Not recognised: {exc}."
        )
    findings = StaticFindings(
        size_bytes=base["size_bytes"],
        members=listing.members,
        tables=listing.tables,
        missing_required=listing.missing_required,
    )
    if not listing.tables:
        return FeedCheck(
            **base,
            kind="unknown",
            recognised=False,
            summary="A zip archive, but it holds no GTFS tables (stops.txt, trips.txt, ...).",
        )
    summary = f"GTFS static zip with {len(listing.tables)} table(s): {', '.join(listing.tables)}."
    if listing.missing_required:
        summary += " Missing required: " + ", ".join(listing.missing_required) + "."
    return FeedCheck(**base, kind="gtfs_static", recognised=True, summary=summary, static=findings)


def _unknown(base: dict[str, Any]) -> FeedCheck:
    ctype = base["content_type"] or "unknown content type"
    summary = (
        f"Not recognised. The server answered HTTP {base['status']} with {ctype} and "
        f"{base['size_bytes']} byte(s); it is not a GTFS-realtime feed or a GTFS static zip."
    )
    return FeedCheck(**base, kind="unknown", recognised=False, summary=summary)
