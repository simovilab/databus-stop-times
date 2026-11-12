"""Pilot tests for the dataset, build and recorder screens (fake client)."""

from __future__ import annotations

import httpx
from stoptimes.studio.schemas import (
    DatasetDiagnosis,
    DiagnosisReport,
    Finding,
    FindingGroup,
    JobKind,
    JobState,
    RecorderFeedStats,
    RecorderList,
    RecorderStatus,
    RecorderSummary,
    SpoolStats,
)
from stoptimes.studio.tui import data_render
from stoptimes.studio.tui.screens_compact import CompactScreen
from stoptimes.studio.tui.screens_data import DataScreen
from stoptimes.studio.tui.screens_data_build import BuildScreen
from stoptimes.studio.tui.screens_dataset import DatasetScreen
from stoptimes.studio.tui.screens_jobs import JobDetailScreen
from stoptimes.studio.tui.screens_recorder import RecorderScreen
from textual.widgets import Checkbox, DataTable, Input, Select, Static

from .conftest import make_job
from .test_tui_data import NOW, VIEWER, DataClient, notes, open_data

REPORT = DiagnosisReport(
    job_id="abcdef123456", generated_at=NOW, verdict="not trainable", verdict_severity="blocker",
    static_present=True, vp_present=True, tu_present=False,
    groups=[
        FindingGroup(severity="blocker", findings=[Finding(
            id="f1", severity="blocker", title="No timestamps", explanation="all stale",
            blocks="arrivals", recommendation="re-record", count=3, total=10)]),
        FindingGroup(severity="info", findings=[Finding(
            id="f2", severity="info", title="Few routes", explanation="only two",
            blocks="-", recommendation="none")]),
    ],
)  # fmt: skip


async def open_dataset(pilot, app):
    await open_data(pilot, app)
    await pilot.press("down", "enter")
    await pilot.pause(0.5)
    assert isinstance(app.screen, DatasetScreen)


def text(screen, widget_id: str) -> str:
    return str(screen.query_one(widget_id, Static).render())


async def test_dataset_shows_coverage_sparkline_and_no_diagnosis():
    app = _app(DataClient())
    async with app.run_test() as pilot:
        await open_dataset(pilot, app)
        screen = app.screen
        assert "vp" in text(screen, "#ds-summary")
        assert screen.query_one("#coverage-table", DataTable).row_count >= 3
        assert set(text(screen, "#ds-spark")) <= set("▁▂▃▄▅▆▇█")
        assert len(text(screen, "#ds-spark")) == 7
        assert "No diagnosis yet" in text(screen, "#ds-diagnosis")


async def test_dataset_shows_diagnosis_grouped_by_severity():
    client = DataClient()
    client.diagnosis = DatasetDiagnosis(dataset="vp", report=REPORT)
    app = _app(client)
    async with app.run_test() as pilot:
        await open_dataset(pilot, app)
        body = text(app.screen, "#ds-diagnosis")
        assert body.index("BLOCKER") < body.index("INFO")
        assert "No timestamps" in body and "Few routes" in body and "not trainable" in body


async def test_g_starts_a_diagnose_job_and_jumps_to_it():
    client = DataClient()
    app = _app(client)
    async with app.run_test() as pilot:
        await open_dataset(pilot, app)
        await pilot.press("g")
        await pilot.pause(0.4)
        assert isinstance(app.screen, JobDetailScreen)
    assert client.created == [("data.diagnose", {"dataset": "vp"}, "diagnose vp")]


async def test_viewer_cannot_diagnose():
    client = DataClient(me=VIEWER)
    app = _app(client)
    async with app.run_test() as pilot:
        await open_dataset(pilot, app)
        await pilot.press("g")
        await pilot.pause(0.2)
        assert isinstance(app.screen, DatasetScreen)
        assert any("Read-only" in n for n in notes(app))
    assert client.created == []


def _app(client):
    from stoptimes.studio.tui.app import StudioApp

    return StudioApp(client=client)


async def open_build(pilot, app):
    await open_data(pilot, app)
    await pilot.press("b")
    await pilot.pause(0.4)
    assert isinstance(app.screen, BuildScreen)


def pick(screen, widget_id: str, value: str) -> None:
    screen.query_one(widget_id, Select).value = value


async def test_arrivals_form_submits_job_kind_and_config():
    client = DataClient()
    app = _app(client)
    async with app.run_test() as pilot:
        await open_build(pilot, app)
        s = app.screen
        pick(s, "#a-source", "mbta")
        pick(s, "#a-observations", "vp")
        pick(s, "#a-static", "gtfs")
        s.query_one("#a-name", Input).value = "arr2"
        await pilot.press("ctrl+s")
        await pilot.pause(0.4)
        assert isinstance(app.screen, JobDetailScreen)
    kind, config, _ = client.created[0]
    assert kind == "data.arrivals"
    assert config == {
        "overwrite": False, "source": "mbta", "observations": "vp", "static": "gtfs",
        "name": "arr2",
    }  # fmt: skip


async def test_frame_form_both_modes():
    client = DataClient()
    app = _app(client)
    async with app.run_test() as pilot:
        await open_build(pilot, app)
        s = app.screen
        await pilot.press("f6")
        await pilot.pause(0.2)
        for name, value in (("source", "mbta"), ("observations", "vp"), ("static", "gtfs")):
            pick(s, f"#f-{name}", value)
        s.query_one("#f-name", Input).value = "frame1"
        await pilot.press("ctrl+s")  # not live and no arrivals: caught locally
        await pilot.pause(0.2)
        assert "required" in text(s, "#ef-arrivals")
        assert client.created == []
        pick(s, "#f-arrivals", "arr")
        await pilot.press("ctrl+s")
        await pilot.pause(0.4)
    kind, config, _ = client.created[0]
    assert kind == "data.frame" and config["arrivals"] == "arr" and config["live"] is False
    assert "train_days" not in config


async def test_frame_live_mode_drops_arrivals_and_needs_train_days():
    client = DataClient()
    app = _app(client)
    async with app.run_test() as pilot:
        await open_build(pilot, app)
        s = app.screen
        await pilot.press("f6")
        await pilot.pause(0.2)
        for name, value in (("source", "mbta"), ("observations", "vp"), ("static", "gtfs"),
                            ("arrivals", "arr")):  # fmt: skip
            pick(s, f"#f-{name}", value)
        s.query_one("#f-name", Input).value = "live1"
        s.query_one("#f-live", Checkbox).value = True
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause(0.2)
        assert "required with live" in text(s, "#ef-train_days")
        s.query_one("#f-train_days", Input).value = "2026-10-01:2026-10-20"
        await pilot.press("ctrl+s")
        await pilot.pause(0.4)
    _, config, _ = client.created[0]
    assert config["live"] is True and "arrivals" not in config
    assert config["train_days"] == "2026-10-01:2026-10-20"


async def test_build_server_422_shows_field_errors():
    client = DataClient()

    async def refuse(kind, config=None, label=None):
        body = {"detail": [{"loc": ["body", "config", "name"], "msg": "already exists"}]}
        req = httpx.Request("POST", "http://fake/api/jobs")
        raise httpx.HTTPStatusError("422", request=req, response=httpx.Response(422, json=body))

    client.create_job = refuse
    app = _app(client)
    async with app.run_test() as pilot:
        await open_build(pilot, app)
        s = app.screen
        for name, value in (("source", "mbta"), ("observations", "vp"), ("static", "gtfs")):
            pick(s, f"#a-{name}", value)
        s.query_one("#a-name", Input).value = "arr"
        await pilot.press("ctrl+s")
        await pilot.pause(0.3)
        assert isinstance(app.screen, BuildScreen)
        assert "already exists" in text(s, "#ea-name")


async def test_build_refused_for_viewer():
    client = DataClient(me=VIEWER)
    app = _app(client)
    async with app.run_test() as pilot:
        await open_build(pilot, app)
        await pilot.press("ctrl+s")
        await pilot.pause(0.2)
        assert any("Read-only" in n for n in notes(app))
    assert client.created == []


def recorder_client(**kw) -> DataClient:
    client = DataClient()
    summary = RecorderSummary(
        name="mbta", state="running", updated_at="2026-11-11T09:00:00Z",
        last_poll_utc="2026-11-11T08:59:50Z", last_poll_age_s=4000.0,
    )  # fmt: skip
    client.recorders = RecorderList(status_dir="/tmp/status", recorders=[summary])

    async def get_recorder(name):
        return RecorderStatus(
            summary=summary,
            feeds={"vehicle_positions": RecorderFeedStats(polls=9, written=7, errors=1,
                                                          last_error="HTTP 503")},
            spools=[SpoolStats(feed="vehicle_positions", rows=500, bytes=2048)],
        )  # fmt: skip

    client.get_recorder = get_recorder
    return client


async def test_recorder_status_and_stale_state():
    app = _app(recorder_client())
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.press("c")
        await pilot.pause(0.5)
        assert isinstance(app.screen, RecorderScreen)
        row = str(app.screen.query_one(DataTable).get_row_at(0))
        assert "running (stale)" in row
        detail = text(app.screen, "#rec-detail")
        assert "polls 9" in detail and "500 rows" in detail and "HTTP 503" in detail


async def test_recorder_empty_state():
    app = _app(DataClient())
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.press("c")
        await pilot.pause(0.4)
        assert "No recorder" in text(app.screen, "#rec-detail")
        assert "no recorders found" in text(app.screen, "#status-line")


async def test_compact_defaults_to_dry_run():
    client = recorder_client()
    app = _app(client)
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.press("c")
        await pilot.pause(0.4)
        await pilot.press("c")
        await pilot.pause(0.4)
        screen = app.screen
        assert isinstance(screen, CompactScreen)
        assert screen.query_one("#c-dry_run", Checkbox).value is True
        assert "object store" in text(screen, "#compact-warning")
        screen.query_one("#c-feeds", Input).value = "mbta_vp"
        await pilot.press("ctrl+s")
        await pilot.pause(0.4)
        assert isinstance(app.screen, JobDetailScreen)
    kind, config, _ = client.created[0]
    assert kind == "record.compact"
    assert config == {"dry_run": True, "force": False, "feeds": ["mbta_vp"]}


async def test_compact_refused_for_viewer_and_bad_feed():
    client = recorder_client()
    client._me = VIEWER
    app = _app(client)
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.press("c")
        await pilot.pause(0.4)
        await pilot.press("c")
        await pilot.pause(0.2)
        assert isinstance(app.screen, RecorderScreen)
    assert client.created == []
    client._me = client.__class__().__dict__["_me"]
    app = _app(client)
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.press("c")
        await pilot.pause(0.4)
        await pilot.press("c")
        await pilot.pause(0.4)
        app.screen.query_one("#c-feeds", Input).value = "nope"
        await pilot.press("ctrl+s")
        await pilot.pause(0.2)
        assert text(app.screen, "#ec-feeds") != ""
    assert client.created == []


def test_job_result_text_for_build_and_diagnose():
    build = make_job(
        1, JobState.SUCCEEDED, result={"source": "mbta", "arrivals": 12, "out": "/d/a.parquet",
                                        "registered": "arr2", "by_method": {"gps": 12}},
    ).model_copy(update={"kind": JobKind.DATA_ARRIVALS})  # fmt: skip
    out = data_render.result_text(build)
    assert out and "arrivals 12" in out and "registered as arr2" in out and "gps 12" in out
    diag = make_job(
        2, JobState.SUCCEEDED,
        result={"dataset": "vp", "verdict": "ok", "verdict_severity": "info",
                "counts": {"info": 2}},
    ).model_copy(update={"kind": JobKind.DATA_DIAGNOSE})  # fmt: skip
    assert "diagnosis of vp" in (data_render.result_text(diag) or "")
    assert data_render.result_text(make_job(3, JobState.SUCCEEDED, result={"x": 1})) is None
    assert DataScreen is not None
