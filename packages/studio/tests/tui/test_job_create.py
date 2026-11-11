"""Pilot tests for the New job form."""

from __future__ import annotations

import httpx
from stoptimes.studio.schemas import JobState
from stoptimes.studio.tui.app import StudioApp
from stoptimes.studio.tui.screens_job_create import JobCreateScreen, build_config
from stoptimes.studio.tui.screens_jobs import JobDetailScreen, JobsScreen
from textual.widgets import Input, OptionList, Select, Static

from .conftest import FakeClient, make_job

CAPS = {
    "jobs": [
        {"kind": "train.run", "available": False, "heavy": True, "reason": "train not installed"},
        {"kind": "val.replay", "available": True, "heavy": False, "reason": None},
    ]
}


class CreateClient(FakeClient):
    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.error = error
        self.created: list[tuple] = []

    async def capabilities(self) -> dict:
        return CAPS

    async def get_sources(self) -> list[dict]:
        return [{"name": "mbta"}, {"name": "bucr"}]

    async def create_job(self, kind, config=None, label=None):
        self.created.append((kind, config, label))
        if self.error:
            raise self.error
        job = make_job(
            9,
            JobState.QUEUED,
        )
        self.jobs.append(job)
        return job


def http_422(body) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "http://fake/api/jobs")
    resp = httpx.Response(422, json=body, request=req)
    return httpx.HTTPStatusError("422", request=req, response=resp)


async def open_form(pilot, app):
    await pilot.press("6")
    await pilot.pause(0.2)
    await pilot.press("n")
    await pilot.pause(0.3)
    assert isinstance(app.screen, JobCreateScreen)


def fill(app, **values):
    for name, value in values.items():
        app.screen.query_one(f"#f-{name}", Input).value = value


async def test_n_opens_form_and_shows_disabled_kind():
    app = StudioApp(client=CreateClient())
    async with app.run_test() as pilot:
        await open_form(pilot, app)
        kinds = app.screen.query_one("#kind-list", OptionList)
        train = kinds.get_option("train.run")
        assert train.disabled and "train not installed" in str(train.prompt)
        assert not kinds.get_option("val.replay").disabled
        assert app.screen.kind == "val.replay"
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, JobsScreen)


async def test_valid_submit_builds_config_and_opens_detail():
    client = CreateClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_form(pilot, app)
        app.screen.query_one("#f-source", Select).value = "mbta"
        fill(app, archive="vp", gtfs="static", routes="1, 66 ,", predictors="a,b",
             seed="7", start="2026-01-01", label="")  # fmt: skip
        await pilot.press("ctrl+s")
        await pilot.pause(0.4)
        assert client.created == [
            (
                "val.replay",
                {"source": "mbta", "archive": "vp", "gtfs": "static", "start": "2026-01-01",
                 "routes": ["1", "66"], "predictors": ["a", "b"], "seed": 7},
                None,
            )
        ]  # fmt: skip
        assert isinstance(app.screen, JobDetailScreen)
        assert app.screen.job.id == "job00009"
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, JobsScreen)


async def test_422_shows_field_errors():
    body = {"detail": [{"loc": ["body", "config", "gtfs"], "msg": "no such dataset"}]}
    client = CreateClient(error=http_422(body))
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_form(pilot, app)
        app.screen.query_one("#f-source", Select).value = "mbta"
        fill(app, archive="vp", gtfs="nope")
        await pilot.press("ctrl+s")
        await pilot.pause(0.4)
        assert isinstance(app.screen, JobCreateScreen)
        assert "no such dataset" in str(app.screen.query_one("#e-gtfs", Static).render())


async def test_422_string_detail_and_other_errors_are_one_line():
    for err, expect in (
        (http_422({"detail": "kind unavailable"}), "kind unavailable"),
        (httpx.ConnectError("down"), "cannot reach"),
    ):
        app = StudioApp(client=CreateClient(error=err))
        async with app.run_test() as pilot:
            await open_form(pilot, app)
            app.screen.query_one("#f-source", Select).value = "mbta"
            fill(app, archive="vp", gtfs="s")
            await pilot.press("ctrl+s")
            await pilot.pause(0.4)
            assert expect in str(app.screen.query_one("#status-line", Static).render())


async def test_local_validation_blocks_submit():
    client = CreateClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_form(pilot, app)
        await pilot.press("ctrl+s")
        await pilot.pause(0.2)
        assert client.created == []
        assert "required" in str(app.screen.query_one("#e-archive", Static).render())


def test_build_config_rejects_bad_seed():
    _, errors = build_config({"source": "a", "archive": "b", "gtfs": "c", "seed": "x"})
    assert errors == {"seed": "must be an integer"}
