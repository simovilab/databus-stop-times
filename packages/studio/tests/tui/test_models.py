"""Pilot tests for Models, the card, pins, promote and rollback (fake client, no network)."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
from stoptimes.studio.client import StudioError
from stoptimes.studio.schemas import (
    HorizonScoreOut,
    Me,
    ModelDetail,
    ModelList,
    ModelSummary,
    Pin,
    PinList,
    PinRef,
    PromoteResult,
    RegistryInfo,
    RollbackResult,
)
from stoptimes.studio.tui.app import StudioApp
from stoptimes.studio.tui.screens_actions import PromoteModal, RollbackModal
from stoptimes.studio.tui.screens_card import ModelCardScreen
from stoptimes.studio.tui.screens_misc import ModelsScreen as MiscModelsScreen
from stoptimes.studio.tui.screens_models import ModelsScreen
from stoptimes.studio.tui.screens_pins import PinsScreen
from textual.widgets import Button, DataTable, Input, Markdown, Static

from .conftest import FakeClient

NOW = datetime(2026, 11, 1, tzinfo=UTC)
OPERATOR = Me(name="alice", role="operator", auth="token")
VIEWER = Me(name="vic", role="viewer", auth="token")


def summary(i: int, family: str = "gbm", pinned: bool = False) -> ModelSummary:
    return ModelSummary(
        artifact_id=f"model-{i}", family=family, scope="route", routes=["1", "2"],
        metric=40.0 + i, created=NOW,
        pinned_as=[PinRef(source="mbta", pin="global")] if pinned else [],
    )  # fmt: skip


class ModelsClient(FakeClient):
    def __init__(self, me: Me = OPERATOR, can_promote: bool = True) -> None:
        super().__init__()
        self._me = me
        self.registry = RegistryInfo(
            uri="/reg", kind="directory", can_promote=can_promote,
            reason=None if can_promote else "The registry is MLflow; promote from the CLI.",
        )  # fmt: skip
        self.all = [summary(1, "gbm", pinned=True), summary(2, "linear"), summary(3, "gbm")]
        self.pins = [
            Pin(
                source="mbta", pin="global", artifact_id="model-1", promotions=2, can_rollback=True
            ),
            Pin(source="mbta", pin="route:1", artifact_id="model-2", promotions=1),
        ]
        self.list_calls: list[dict] = []
        self.promoted: list[tuple] = []
        self.rolled: list[tuple] = []
        self.promote_error: Exception | None = None

    async def me(self) -> Me:
        return self._me

    async def list_models(self, source=None, route=None, family=None, refresh=False):
        self.list_calls.append({"source": source, "family": family, "refresh": refresh})
        rows = [m for m in self.all if family is None or m.family == family]
        return ModelList(registry=self.registry, models=rows, skipped=["bad: unreadable"])

    async def get_model(self, artifact_id: str) -> ModelDetail:
        s = next(m for m in self.all if m.artifact_id == artifact_id)
        return ModelDetail(
            summary=s, target="eta_seconds", format="joblib", features=["hour", "dow"],
            params={"depth": 4}, data={"window": "2026-09..2026-10"},
            scores_by_horizon=[
                HorizonScoreOut(horizon_min_s=0, horizon_max_s=300, n=10, mae_s=20.0),
                HorizonScoreOut(horizon_min_s=300, horizon_max_s=None, n=8, mae_s=60.0),
            ],
            card="# Card for " + artifact_id, location="/reg/" + artifact_id,
            registry=self.registry,
        )  # fmt: skip

    async def list_pins(self, source=None) -> PinList:
        return PinList(sources=["mbta", "bucr"], pins=self.pins)

    async def promote(self, artifact_id, source, pin, confirm) -> PromoteResult:
        if self.promote_error:
            raise self.promote_error
        self.promoted.append((artifact_id, source, pin, confirm))
        return PromoteResult(
            artifact_id=artifact_id, pin=pin, source=source,
            profile_path="/p", history_path="/h", promotions_for_pin=3,
        )  # fmt: skip

    async def rollback(self, source, pin, confirm) -> RollbackResult:
        self.rolled.append((source, pin, confirm))
        return RollbackResult(
            pin=pin, source=source, restored_artifact_id="model-0",
            profile_path="/p", history_path="/h", warning="model-0 is old",
        )  # fmt: skip


async def to_models(pilot):
    await pilot.press("4")
    await pilot.pause(0.3)


async def type_text(pilot, app, text: str):
    app.screen.query_one("#confirm-input", Input).value = text
    await pilot.pause()


def confirm_disabled(app) -> bool:
    return app.screen.query_one("#confirm-button", Button).disabled


async def test_models_list_renders_and_filters():
    client = ModelsClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await to_models(pilot)
        assert isinstance(app.screen, ModelsScreen) and MiscModelsScreen is ModelsScreen
        table = app.screen.query_one(DataTable)
        assert table.row_count == 3
        row = str(table.get_row_at(0))
        assert "model-1" in row and "mbta:global" in row and "41.0" in row
        assert "unreadable" in str(app.screen.query_one("#status-line", Static).render())
        await pilot.press("f")  # all -> gbm
        await pilot.pause(0.3)
        assert client.list_calls[-1]["family"] == "gbm"
        assert table.row_count == 2
        await pilot.press("r")
        await pilot.pause(0.3)
        assert client.list_calls[-1]["refresh"] is True


async def test_card_opens_with_scores_and_markdown():
    app = StudioApp(client=ModelsClient())
    async with app.run_test() as pilot:
        await to_models(pilot)
        await pilot.press("enter")
        await pilot.pause(0.5)
        assert isinstance(app.screen, ModelCardScreen)
        facts = str(app.screen.query_one("#card-facts", Static).render())
        assert "model-1" in facts and "hour, dow" in facts and "depth=4" in facts
        scores = app.screen.query_one("#scores-table", DataTable)
        assert scores.row_count == 2
        assert "0-5m" in str(scores.get_row_at(0)) and "█" in str(scores.get_row_at(1))
        assert app.screen.query_one(Markdown) is not None
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, ModelsScreen)


async def test_promote_needs_exact_id_then_calls_client():
    client = ModelsClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await to_models(pilot)
        await pilot.press("enter")
        await pilot.pause(0.4)
        await pilot.press("p")
        await pilot.pause(0.3)
        assert isinstance(app.screen, PromoteModal)
        app.screen.query_one("#f-source", Input).value = "mbta"
        await type_text(pilot, app, "model-")
        assert confirm_disabled(app)
        await type_text(pilot, app, "model-11")
        assert confirm_disabled(app)
        await type_text(pilot, app, "model-1")
        assert not confirm_disabled(app)
        change = str(app.screen.query_one("#action-change", Static).render())
        assert "model-1" in change and "mbta" in change
        app.screen.query_one("#confirm-button", Button).press()
        await pilot.pause(0.4)
        assert client.promoted == [("model-1", "mbta", "global", "model-1")]
        assert "Done." in str(app.screen.query_one("#action-result", Static).render())
        assert confirm_disabled(app)  # cannot be fired twice


async def test_promote_bad_pin_keeps_button_disabled_and_error_is_plain():
    client = ModelsClient()
    client.promote_error = StudioError("registry is MLflow", 409)
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await to_models(pilot)
        await pilot.press("enter")
        await pilot.pause(0.4)
        await pilot.press("p")
        await pilot.pause(0.3)
        app.screen.query_one("#f-source", Input).value = "mbta"
        app.screen.query_one("#f-pin", Input).value = "bogus"
        await type_text(pilot, app, "model-1")
        assert confirm_disabled(app)
        app.screen.query_one("#f-pin", Input).value = "route:1"
        await pilot.pause()
        assert not confirm_disabled(app)
        app.screen.query_one("#confirm-button", Button).press()
        await pilot.pause(0.4)
        assert "registry is MLflow" in str(app.screen.query_one("#action-result", Static).render())
        assert isinstance(app.screen, PromoteModal)
        assert not confirm_disabled(app)  # can retry


async def test_viewer_sees_actions_disabled():
    client = ModelsClient(me=VIEWER)
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await pilot.pause(0.3)
        assert "read-only" in app.sub_title and "vic" in app.sub_title
        await pilot.press("6")
        await pilot.pause(0.3)
        await pilot.press("n")
        await pilot.pause()
        assert not any(type(s).__name__ == "JobCreateScreen" for s in app.screen_stack)
        await pilot.press("4")
        await pilot.pause(0.3)
        await pilot.press("enter")
        await pilot.pause(0.4)
        actions = str(app.screen.query_one("#card-actions", Static).render())
        assert "unavailable" in actions and "viewer" in actions
        await pilot.press("p")
        await pilot.pause()
        assert isinstance(app.screen, ModelCardScreen)  # no modal
        assert client.promoted == []


async def test_registry_that_cannot_promote_shows_reason():
    app = StudioApp(client=ModelsClient(can_promote=False))
    async with app.run_test() as pilot:
        await to_models(pilot)
        await pilot.press("enter")
        await pilot.pause(0.4)
        actions = str(app.screen.query_one("#card-actions", Static).render())
        assert "MLflow" in actions
        await pilot.press("p")
        await pilot.pause()
        assert isinstance(app.screen, ModelCardScreen)


async def test_pins_view_and_rollback_needs_pin_key():
    client = ModelsClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await to_models(pilot)
        await pilot.press("P")
        await pilot.pause(0.4)
        assert isinstance(app.screen, PinsScreen)
        table = app.screen.query_one(DataTable)
        assert table.row_count == 2
        assert "global" in str(table.get_row_at(0)) and "yes" in str(table.get_row_at(0))
        await pilot.press("b")
        await pilot.pause(0.3)
        assert isinstance(app.screen, RollbackModal)
        assert "model-1" in str(app.screen.query_one("#action-change", Static).render())
        await type_text(pilot, app, "glob")
        assert confirm_disabled(app)
        await type_text(pilot, app, "global")
        assert not confirm_disabled(app)
        app.screen.query_one("#confirm-button", Button).press()
        await pilot.pause(0.4)
        assert client.rolled == [("mbta", "global", "global")]
        result = str(app.screen.query_one("#action-result", Static).render())
        assert "model-0" in result and "Warning" in result


async def test_rollback_blocked_for_single_promotion_and_viewer():
    app = StudioApp(client=ModelsClient())
    async with app.run_test() as pilot:
        await to_models(pilot)
        await pilot.press("P")
        await pilot.pause(0.4)
        await pilot.press("down", "b")
        await pilot.pause()
        assert isinstance(app.screen, PinsScreen)  # route:1 has one promotion
    app = StudioApp(client=ModelsClient(me=VIEWER))
    async with app.run_test() as pilot:
        await pilot.pause(0.2)
        await to_models(pilot)
        await pilot.press("P")
        await pilot.pause(0.4)
        await pilot.press("b")
        await pilot.pause()
        assert isinstance(app.screen, PinsScreen)


async def test_models_unreachable_shows_message():
    class Down(ModelsClient):
        async def list_models(self, **kw):
            raise httpx.ConnectError("down")

    app = StudioApp(client=Down())
    async with app.run_test() as pilot:
        await to_models(pilot)
        assert "cannot reach" in str(app.screen.query_one("#status-line", Static).render())
