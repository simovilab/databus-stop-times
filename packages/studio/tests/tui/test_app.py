"""Textual pilot smoke tests against a fake client."""

from __future__ import annotations

from stoptimes.studio.schemas import JobState
from stoptimes.studio.tui.app import StudioApp
from stoptimes.studio.tui.screens_jobs import ConfirmScreen, JobDetailScreen, JobsScreen
from stoptimes.studio.tui.screens_misc import (
    DataScreen,
    HelpScreen,
    ModelsScreen,
    OverviewScreen,
    TrainScreen,
)
from textual.widgets import DataTable, RichLog, Static

from .conftest import FakeClient, make_job


def log_text(log: RichLog) -> str:
    return "\n".join(line.text for line in log.lines)


async def test_starts_on_overview_with_running_jobs(fake_client):
    app = StudioApp(client=fake_client)
    async with app.run_test() as pilot:
        await pilot.pause(0.3)
        assert isinstance(app.screen, OverviewScreen)
        assert "reachable" in str(app.screen.query_one("#health", Static).render())
        assert "train.run" in str(app.screen.query_one("#running", Static).render())


async def test_unreachable_api_shows_message_not_traceback():
    app = StudioApp(client=FakeClient(down=True))
    async with app.run_test() as pilot:
        await pilot.pause(0.3)
        assert "unreachable" in str(app.screen.query_one("#health", Static).render())
        await pilot.press("6")
        await pilot.pause(0.3)
        assert "cannot reach" in str(app.screen.query_one("#status-line", Static).render())


async def test_section_navigation_and_help(fake_client):
    app = StudioApp(client=fake_client)
    async with app.run_test() as pilot:
        for key, cls in (("2", DataScreen), ("3", TrainScreen), ("4", ModelsScreen),
                         ("6", JobsScreen), ("1", OverviewScreen)):  # fmt: skip
            await pilot.press(key)
            await pilot.pause()
            assert isinstance(app.screen, cls)
        assert len(app.screen_stack) == 1  # hopping never grows the stack
        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, HelpScreen)


async def test_placeholders_name_their_phase(fake_client):
    app = StudioApp(client=fake_client)
    async with app.run_test() as pilot:
        for key, phase in (("2", "phase 4"), ("3", "phase 3"), ("4", "phase 2")):
            await pilot.press(key)
            await pilot.pause()
            assert phase in str(app.screen.query_one("#placeholder", Static).render())


async def test_validate_opens_val_console(fake_client):
    from stoptimes.val.tui.screens import ConsoleScreen, TelemetryScreen

    app = StudioApp(client=fake_client)
    async with app.run_test() as pilot:
        await pilot.press("5")
        await pilot.pause()
        assert isinstance(app.screen, ConsoleScreen)
        await pilot.press("f4")
        await pilot.pause()
        assert isinstance(app.screen, TelemetryScreen)


async def test_jobs_table_renders_rows_and_filters(fake_client):
    app = StudioApp(client=fake_client)
    async with app.run_test() as pilot:
        await pilot.press("6")
        await pilot.pause(0.3)
        table = app.screen.query_one(DataTable)
        assert table.row_count == 2
        assert "label-1" in str(table.get_row_at(0))
        await pilot.press("s")  # all -> queued
        await pilot.pause(0.3)
        assert table.row_count == 0
        await pilot.press("s")  # -> running
        await pilot.pause(0.3)
        assert table.row_count == 1
        assert fake_client.states_requested[-1] == JobState.RUNNING


async def test_open_job_shows_log_lines(fake_client):
    app = StudioApp(client=fake_client)
    async with app.run_test() as pilot:
        await pilot.press("6")
        await pilot.pause(0.3)
        await pilot.press("enter")
        await pilot.pause(0.5)
        assert isinstance(app.screen, JobDetailScreen)
        text = log_text(app.screen.query_one(RichLog))
        assert "epoch 1 done" in text
        assert "epoch 2 done" in text  # chunk boundary mid-line is rejoined


async def test_failed_job_shows_error(fake_client):
    app = StudioApp(client=fake_client)
    async with app.run_test() as pilot:
        await pilot.press("6")
        await pilot.pause(0.3)
        await pilot.press("down", "enter")
        await pilot.pause(0.5)
        assert "boom" in str(app.screen.query_one("#job-result", Static).render())


async def test_cancel_asks_for_confirmation(fake_client):
    app = StudioApp(client=fake_client)
    async with app.run_test() as pilot:
        await pilot.press("6")
        await pilot.pause(0.3)
        await pilot.press("enter")
        await pilot.pause(0.3)
        await pilot.press("c")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("n")
        await pilot.pause()
        assert fake_client.cancelled == []
        await pilot.press("c")
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause(0.3)
        assert fake_client.cancelled == ["job00001"]
        assert isinstance(app.screen, JobDetailScreen)


async def test_cancel_on_finished_job_does_not_prompt():
    client = FakeClient([make_job(1, JobState.SUCCEEDED)])
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await pilot.press("6")
        await pilot.pause(0.3)
        await pilot.press("enter")
        await pilot.pause(0.3)
        await pilot.press("c")
        await pilot.pause()
        assert isinstance(app.screen, JobDetailScreen)
        assert client.cancelled == []
