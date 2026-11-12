"""Pilot tests for Data: list, register, remove, viewer limits (fake client)."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
from stoptimes.studio.client import StudioError
from stoptimes.studio.schemas import (
    Coverage,
    DataOptions,
    DatasetDetail,
    DatasetDiagnosis,
    DatasetList,
    DatasetRegister,
    DatasetSummary,
    DayCount,
    JobState,
    Me,
    RecorderList,
)
from stoptimes.studio.tui.app import StudioApp
from stoptimes.studio.tui.screens_data import DataScreen, RemoveDatasetModal
from stoptimes.studio.tui.screens_data_register import RegisterScreen
from textual.widgets import Button, DataTable, Input, Select, Static

from .conftest import FakeClient, make_job

NOW = datetime(2026, 11, 1, tzinfo=UTC)
OPERATOR = Me(name="alice", role="operator", auth="token")
VIEWER = Me(name="vic", role="viewer", auth="token")


def entry(name: str, **kw) -> DatasetSummary:
    base = dict(
        name=name, source_id="mbta", kind="observations", location="/data/x",
        date_start="2026-10-01T00:00:00Z", date_end="2026-10-31T00:00:00Z",
        row_count=1234, added_at=NOW, format="gtfsrt_json", observation_kind="vehicle_position",
    )  # fmt: skip
    return DatasetSummary(**{**base, **kw})


def options(**kw) -> DataOptions:
    base = dict(
        sources=["mbta", "bucr"], observations=["vp"], static=["gtfs"], arrivals=["arr"],
        frames=[], formats=["gtfsrt_json"], kinds=["observations"],
        recorder_feeds=["mbta_vp", "bucr_navsat"], spool_dir=False, data_dir="/tmp/none",
    )  # fmt: skip
    return DataOptions(**{**base, **kw})


class DataClient(FakeClient):
    def __init__(self, me: Me = OPERATOR) -> None:
        super().__init__(jobs=[])
        self._me = me
        self.store = [entry("gtfs", kind="static", format=None, row_count=None), entry("vp")]
        self.registered: list[DatasetRegister] = []
        self.removed: list[str] = []
        self.created: list[tuple] = []
        self.register_error: Exception | None = None
        self.diagnosis = DatasetDiagnosis(dataset="vp")
        self.recorders = RecorderList(status_dir="/tmp/status", recorders=[])
        self.opts = options()

    async def me(self) -> Me:
        return self._me

    async def list_datasets(self) -> DatasetList:
        return DatasetList(datasets=list(self.store))

    async def get_dataset(self, name, static=None, gap_threshold_s=300.0) -> DatasetDetail:
        found = next(d for d in self.store if d.name == name)
        cov = Coverage(
            kind="vehicle_position", rows=1234, trips_seen=40,
            per_day=[DayCount(day=f"2026-10-{i:02d}", rows=i * 10) for i in range(1, 8)],
        )  # fmt: skip
        return DatasetDetail(
            dataset=found, coverage=cov, gap_threshold_s=gap_threshold_s, computed_at=NOW,
            cached=True, compute_seconds=1.0,
        )  # fmt: skip

    async def dataset_diagnosis(self, name) -> DatasetDiagnosis:
        return self.diagnosis

    async def register_dataset(self, body: DatasetRegister) -> DatasetSummary:
        if self.register_error:
            raise self.register_error
        self.registered.append(body)
        return entry(body.name)

    async def remove_dataset(self, name) -> None:
        self.removed.append(name)
        self.store = [d for d in self.store if d.name != name]

    async def data_options(self) -> DataOptions:
        return self.opts

    async def list_recorders(self) -> RecorderList:
        return self.recorders

    async def create_job(self, kind, config=None, label=None):
        self.created.append((str(kind), config, label))
        return make_job(9, JobState.QUEUED)


def notes(app) -> list[str]:
    return [n.message for n in app._notifications]


async def open_data(pilot, app):
    await pilot.press("2")
    await pilot.pause(0.3)
    assert isinstance(app.screen, DataScreen)


async def test_list_renders_rows():
    app = StudioApp(client=DataClient())
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        table = app.screen.query_one(DataTable)
        assert table.row_count == 2
        first = str(table.get_row_at(0))
        assert "gtfs" in first and "static" in first
        vp = str(table.get_row_at(1))
        assert "vp" in vp and "gtfsrt_json" in vp and "2026-10-01 to 2026-10-31" in vp
        assert "1,234" in vp


async def fill_register(pilot, screen, **values):
    for name, value in values.items():
        screen.query_one(f"#r-{name}", Input).value = value
    await pilot.pause()


async def test_register_success_sends_the_body():
    client = DataClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.press("n")
        await pilot.pause(0.3)
        assert isinstance(app.screen, RegisterScreen)
        await fill_register(pilot, app.screen, name="new-vp", location="/data/new")
        app.screen.query_one("#r-source", Select).value = "mbta"
        await pilot.press("ctrl+s")
        await pilot.pause(0.4)
        assert isinstance(app.screen, DataScreen)
    sent = client.registered[0]
    assert (sent.name, sent.location, sent.source) == ("new-vp", "/data/new", "mbta")
    assert sent.kind == "observations" and sent.format is None and sent.overwrite is False


async def test_register_local_errors_are_per_field():
    client = DataClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.press("n")
        await pilot.pause(0.3)
        await fill_register(pilot, app.screen, name="bad name", location="/x")
        await pilot.press("ctrl+s")
        await pilot.pause(0.2)
        screen = app.screen
        assert isinstance(screen, RegisterScreen)
        assert str(screen.query_one("#er-name", Static).render()) != ""
        assert str(screen.query_one("#er-source", Static).render()) != ""
        assert str(screen.query_one("#er-location", Static).render()) == ""
    assert client.registered == []


async def test_register_server_422_marks_the_named_field():
    client = DataClient()
    client.register_error = StudioError(
        "the server rejected the request: mapping is required for avl_csv", 422
    )
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.press("n")
        await pilot.pause(0.3)
        await fill_register(pilot, app.screen, name="n1", location="/x")
        app.screen.query_one("#r-source", Select).value = "mbta"
        await pilot.press("ctrl+s")
        await pilot.pause(0.3)
        screen = app.screen
        assert isinstance(screen, RegisterScreen)
        assert "mapping is required" in str(screen.query_one("#er-mapping", Static).render())
        assert "mapping is required" in str(screen.query_one("#status-line", Static).render())
        assert str(screen.query_one("#er-name", Static).render()) == ""


async def test_remove_needs_the_exact_name():
    client = DataClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.press("down", "d")
        await pilot.pause(0.2)
        modal = app.screen
        assert isinstance(modal, RemoveDatasetModal)
        assert "catalog only" in str(modal.query_one("#action-change", Static).render())
        button = modal.query_one("#confirm-button", Button)
        modal.query_one("#confirm-input", Input).value = "VP"
        await pilot.pause()
        assert button.disabled
        modal.query_one("#confirm-input", Input).value = "vp"
        await pilot.pause()
        assert not button.disabled
        await pilot.press("enter")
        await pilot.pause(0.3)
    assert client.removed == ["vp"]


async def test_viewer_cannot_mutate():
    client = DataClient(me=VIEWER)
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_data(pilot, app)
        await pilot.pause(0.3)
        await pilot.press("n")
        await pilot.pause()
        assert isinstance(app.screen, DataScreen)
        await pilot.press("d")
        await pilot.pause()
        assert isinstance(app.screen, DataScreen)
        assert any("Read-only" in n for n in notes(app))
    assert client.removed == [] and client.registered == []


def _unused() -> None:  # keep the import used by sibling tests
    _ = httpx
