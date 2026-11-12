"""Tiny synthetic data for the Data tests: a one-trip feed, one vehicle's pings, an agency."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

AGENCY = (
    "name: demo\n"
    "gtfs_static_url: unused.zip\n"
    "vehicle_positions_url: http://example.invalid/vp.json\n"
    "trip_updates_url: http://example.invalid/tu.json\n"
    "poll_interval_s: 15\n"
    "timezone: UTC\n"
    "arrival_radius_m: 60.0\n"
    "dwell_s: 0.0\n"
    "shape_threshold_m: 50.0\n"
)


def write_static_zip(path: Path) -> Path:
    """One trip, three stops on a straight west-to-east line."""
    files = {
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\ns1,One,0.0,0.0\n"
        "s2,Two,0.0,0.01\ns3,Three,0.0,0.02\n",
        "trips.txt": "route_id,service_id,trip_id,direction_id,shape_id\nr1,svc,t1,0,sh1\n",
        "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence,"
        "shape_dist_traveled\nt1,08:00:00,08:00:00,s1,1,0\n"
        "t1,08:02:00,08:02:00,s2,2,1113\nt1,08:04:00,08:04:00,s3,3,2226\n",
        "shapes.txt": "shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence,shape_dist_traveled\n"
        "sh1,0.0,0.0,1,0\nsh1,0.0,0.01,2,1113\nsh1,0.0,0.02,3,2226\n",
        "routes.txt": "route_id,route_short_name,route_long_name\nr1,1,Line One\n",
    }
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    return path


def write_positions(root: Path, days: int = 1) -> Path:
    """A vehicle driving that line every 30 s on `days` consecutive days (from 2026-09-17), in
    the recorder's partitioned archive layout."""
    lons = [0.0, 0.002, 0.005, 0.008, 0.01, 0.012, 0.015, 0.018, 0.02]
    for offset in range(days):
        day = pd.Timestamp("2026-09-17T00:00:00Z") + pd.Timedelta(days=offset)
        rows = [
            {
                "source_id": "demo",
                "kind": "vehicle_position",
                "trip_id": "t1",
                "route_id": "r1",
                "vehicle_id": "v1",
                "start_date": day.strftime("%Y%m%d"),
                "ts": day + pd.Timedelta(hours=8, seconds=30 * i),
                "lat": 0.0,
                "lon": lon,
            }
            for i, lon in enumerate(lons)
        ]
        partition = (
            root / f"year={day.year}" / f"month={day.month:02d}" / f"day={day.day:02d}"
            / "route_id=r1"
        )  # fmt: skip
        partition.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(partition / "part-0.parquet")
    return root


def write_agency(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "demo.yaml").write_text(AGENCY, encoding="utf-8")
    return directory
