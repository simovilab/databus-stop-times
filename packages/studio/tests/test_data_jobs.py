"""The Data job kinds: argv, validation (422 field errors), collectors, capabilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from stoptimes.core.catalog.store import Catalog
from stoptimes.studio.config import data_dir, diagnosis_dir
from stoptimes.studio.jobs.data_arrivals import build_data_arrivals, collect_build
from stoptimes.studio.jobs.data_diagnose import build_data_diagnose, collect_data_diagnose
from stoptimes.studio.jobs.data_frame import build_data_frame
from stoptimes.studio.jobs.files import CONFIG_FILENAME, LOG_FILENAME
from stoptimes.studio.jobs.record_compact import build_record_compact
from stoptimes.studio.jobs.registry import (
    CLI_PREFIX,
    BuildContext,
    JobConfigError,
    default_registry,
)
from stoptimes.studio.schemas import JobKind

from .test_data_api import client, data, register_all  # noqa: F401  (fixtures)


@pytest.fixture
def ctx(tmp_path: Path) -> BuildContext:
    return BuildContext(job_dir=tmp_path / "job1", dataset_lookup=Catalog().get)


@pytest.fixture
def registered(client, data) -> dict[str, Path]:  # noqa: F811
    register_all(client, data)
    import pandas as pd

    arrivals = data["static"].parent / "arr.parquet"
    pd.DataFrame({"arrival_time": pd.to_datetime(["2026-09-17T08:00Z"])}).to_parquet(arrivals)
    assert (
        client.post(
            "/api/datasets",
            json={"name": "arr", "location": str(arrivals), "source": "demo", "kind": "arrivals"},
        ).status_code
        == 201
    )
    return data


def errors(exc: pytest.ExceptionInfo[JobConfigError]) -> set[tuple[str, ...]]:
    return {tuple(str(p) for p in e["loc"]) for e in exc.value.detail}


def test_arrivals_argv(registered: dict[str, Path], ctx: BuildContext) -> None:
    cfg = {"observations": "vp", "static": "gtfs", "source": "demo", "name": "arr2"}
    built = build_data_arrivals(cfg, ctx)
    assert built.argv == [
        *CLI_PREFIX, "data", "arrivals",
        "--observations", "vp", "--static", str(registered["static"]), "--source", "demo",
        "--out", str(data_dir() / "arr2.parquet"), "--register", "arr2", "--json",
    ]  # fmt: skip
    assert built.config["overwrite"] is False


def test_arrivals_refusals(registered: dict[str, Path], ctx: BuildContext) -> None:
    base = {"observations": "vp", "static": "gtfs", "source": "demo", "name": "arr2"}
    cases: list[tuple[dict[str, Any], tuple[str, ...]]] = [
        ({"observations": "gtfs"}, ("observations",)),  # wrong kind
        ({"observations": "zzz"}, ("observations",)),  # unknown
        ({"static": "vp"}, ("static",)),
        ({"source": "nosuch"}, ("source",)),
        ({"name": "arr"}, ("name",)),  # taken
        ({"name": "../x"}, ("name",)),
        ({"extra": 1}, ("extra",)),
    ]
    for change, field in cases:
        with pytest.raises(JobConfigError) as exc:
            build_data_arrivals({**base, **change}, ctx)
        assert field in errors(exc), change
    taken = {**base, "name": "arr", "overwrite": True}
    assert build_data_arrivals(taken, ctx).argv[-1] == "--overwrite"


def test_frame_argv_plain_and_live(registered: dict[str, Path], ctx: BuildContext) -> None:
    base = {"observations": "vp", "static": "gtfs", "source": "demo", "name": "frm"}
    plain = build_data_frame({**base, "arrivals": "arr", "max_stops_ahead": 3}, ctx)
    out = str(data_dir() / "frm.parquet")
    assert plain.argv == [
        *CLI_PREFIX, "data", "frame",
        "--observations", "vp", "--static", str(registered["static"]), "--source", "demo",
        "--out", out, "--register", "frm", "--json",
        "--arrivals", "arr", "--max-stops-ahead", "3",
    ]  # fmt: skip
    live = build_data_frame(
        {**base, "live": True, "train_days": "2026-09-01:2026-09-10",
         "val_days": "2026-09-11:2026-09-12", "rows_per_day": 500,
         "arrival_radius_m": 40, "seed": 7, "overwrite": True},
        ctx,
    )  # fmt: skip
    assert live.argv[16:] == [
        "--live", "--train-days", "2026-09-01:2026-09-10", "--seed", "7",
        "--val-days", "2026-09-11:2026-09-12", "--rows-per-day", "500",
        "--arrival-radius-m", "40.0", "--overwrite",
    ]  # fmt: skip


def test_frame_argv_arrival_radius_omitted_or_crossing_only(
    registered: dict[str, Path], ctx: BuildContext
) -> None:
    base = {"observations": "vp", "static": "gtfs", "source": "demo", "name": "frm",
            "live": True, "train_days": "2026-09-01:2026-09-10"}  # fmt: skip
    assert "--arrival-radius-m" not in build_data_frame(base, ctx).argv  # the CLI's 30 m
    zero = build_data_frame({**base, "arrival_radius_m": 0}, ctx)
    assert zero.argv[zero.argv.index("--arrival-radius-m") + 1] == "0.0"
    assert zero.config["arrival_radius_m"] == 0.0
    for bad in (-1, "nan", "inf"):
        with pytest.raises(JobConfigError) as exc:
            build_data_frame({**base, "arrival_radius_m": bad}, ctx)
        assert ("arrival_radius_m",) in errors(exc), bad


def test_frame_refusals(registered: dict[str, Path], ctx: BuildContext) -> None:
    base = {"observations": "vp", "static": "gtfs", "source": "demo", "name": "frm"}
    cases: list[tuple[dict[str, Any], str]] = [
        ({}, "arrivals"),  # needed unless live
        ({"arrivals": "vp"}, "arrivals"),  # wrong kind
        ({"arrivals": "arr", "train_days": "2026-09-01:2026-09-02"}, "train_days"),
        ({"live": True}, "train_days"),
        ({"live": True, "train_days": "2026-09-02:2026-09-01"}, "train_days"),
        ({"live": True, "train_days": "2026-13-01:2026-13-02"}, "train_days"),
        ({"live": True, "train_days": "bad"}, "train_days"),
        (
            {"live": True, "train_days": "2026-09-01:2026-09-10",
             "val_days": "2026-09-10:2026-09-12"},
            "val_days",
        ),  # validation starts inside the training days
        ({"live": True, "train_days": "2026-09-01:2026-09-02", "arrivals": "arr"}, "arrivals"),
        ({"arrivals": "arr", "max_stops_ahead": 0}, "max_stops_ahead"),
    ]
    for change, field in cases:
        with pytest.raises(JobConfigError) as exc:
            build_data_frame({**base, **change}, ctx)
        assert (field,) in errors(exc), change


def test_diagnose_argv_and_refusals(registered: dict[str, Path], ctx: BuildContext) -> None:
    built = build_data_diagnose(
        {"dataset": "vp", "static": "gtfs", "start": "2026-09-01",
         "end": "2026-09-30", "max_samples": 5},
        ctx,
    )  # fmt: skip
    assert built.argv == [
        *CLI_PREFIX, "diagnose", "--json",
        "--vehicle-positions", "vp", "--static", str(registered["static"]),
        "--from", "2026-09-01", "--to", "2026-09-30",
        "--gap-threshold-s", "300.0", "--stale-threshold-s", "120.0",
        "--majority-threshold", "0.5", "--max-samples", "5",
    ]  # fmt: skip
    for config, field in [
        ({}, "dataset"),
        ({"dataset": "gtfs"}, "dataset"),
        ({"dataset": "vp", "start": "yesterday"}, "start"),
        ({"dataset": "vp", "majority_threshold": 2}, "majority_threshold"),
        ({"static": "vp"}, "static"),
    ]:
        with pytest.raises(JobConfigError) as exc:
            build_data_diagnose(config, ctx)
        assert (field,) in errors(exc), config


def test_diagnose_collector_stores_the_report(tmp_path: Path, studio_env: Path) -> None:
    job = tmp_path / "jobs" / "j9"
    job.mkdir(parents=True)
    (job / CONFIG_FILENAME).write_text("dataset: vp\n")
    report = {
        "window": {"from": None, "to": None}, "verdict": "ok", "verdict_severity": "info",
        "findings": [{"id": "x", "severity": "info"}, {"id": "y", "severity": "blocker"}],
    }  # fmt: skip
    noise = "warning: something\n"
    (job / LOG_FILENAME).write_text(noise + json.dumps(report, indent=2) + "\n")
    result = collect_data_diagnose(job)
    assert result == {
        "dataset": "vp", "verdict": "ok", "verdict_severity": "info",
        "counts": {"blocker": 1, "degraded": 0, "info": 1},
    }  # fmt: skip
    stored = json.loads((diagnosis_dir() / "vp.json").read_text())
    assert stored["job_id"] == "j9" and stored["report"]["verdict"] == "ok"
    (job / LOG_FILENAME).write_text("Traceback...\n")  # a failed run stores nothing new
    assert collect_data_diagnose(job) is None
    assert json.loads((diagnosis_dir() / "vp.json").read_text())["job_id"] == "j9"


def test_build_collector_reads_pretty_json(tmp_path: Path) -> None:
    summary = {"source": "demo", "observations": 9, "arrivals": 3, "by_method": {"reported": 3},
               "static_tables": ["stops"], "out": "/x/a.parquet", "registered": "a"}  # fmt: skip
    (tmp_path / LOG_FILENAME).write_text("note\n" + json.dumps(summary, indent=2) + "\n")
    result = collect_build(tmp_path)
    assert result is not None and result["arrivals"] == 3 and result["by_method"] == {"reported": 3}
    assert collect_build(tmp_path / "missing") is None


def test_compact_argv_and_refusals(ctx: BuildContext) -> None:
    assert build_record_compact({}, ctx).argv == [*CLI_PREFIX, "record", "compact"]
    built = build_record_compact(
        {"feeds": ["bucr_navsat", "mbta_vp"], "since": "2026-07-01", "until": "2026-07-31",
         "dry_run": True, "force": True, "workers": 4, "alias": "simovilab", "bucket": "transit"},
        ctx,
    )  # fmt: skip
    assert built.argv[5:] == [
        "--feed", "bucr_navsat", "--feed", "mbta_vp", "--since", "2026-07-01",
        "--until", "2026-07-31", "--alias", "simovilab", "--bucket", "transit",
        "--workers", "4", "--dry-run", "--force",
    ]  # fmt: skip
    for config, field in [
        ({"feeds": ["other"]}, "feeds"),
        ({"since": "July"}, "since"),
        ({"since": "2026-07-02", "until": "2026-07-01"}, "until"),
        ({"workers": 0}, "workers"),
        ({"endpoint": "evil.example"}, "endpoint"),
        ({"bucket": "a b"}, "bucket"),
    ]:
        with pytest.raises(JobConfigError) as exc:
            build_record_compact(config, ctx)
        assert any(loc[0] == field for loc in errors(exc)), config


def test_capabilities_list_the_data_kinds(client) -> None:  # noqa: F811
    kinds = {k["kind"]: k for k in client.get("/api/capabilities").json()["jobs"]}
    for kind in (JobKind.DATA_ARRIVALS, JobKind.DATA_FRAME, JobKind.DATA_DIAGNOSE):
        assert kinds[kind.value]["available"] is True, kind
    assert kinds["data.diagnose"]["heavy"] is False and kinds["data.frame"]["heavy"] is True
    assert kinds["record.compact"]["available"] is True and kinds["record.compact"]["heavy"]
    assert default_registry()[JobKind.DATA_FRAME].collector is not None


def test_unknown_dataset_through_the_jobs_api_is_422(client, data) -> None:  # noqa: F811
    body = {"kind": "data.arrivals", "config": {"observations": "x", "static": "y",
            "source": "demo", "name": "o"}}  # fmt: skip
    resp = client.post("/api/jobs", json=body)
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"] == ["observations"]
    assert not data_dir().exists()
