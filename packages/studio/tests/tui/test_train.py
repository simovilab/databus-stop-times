"""Pilot tests for Train: experiments, builder, plan, run and training runs (fake client)."""

from __future__ import annotations

import copy
from datetime import UTC, datetime

from stoptimes.studio.client import ExperimentRejected, StudioError
from stoptimes.studio.schemas import (
    DatasetCheck,
    ExperimentDoc,
    ExperimentList,
    ExperimentPlan,
    ExperimentSummary,
    FamilyOption,
    JobState,
    Me,
    NamedOption,
    ParamOption,
    RegistryInfo,
    TrainOptions,
)
from stoptimes.studio.tui.app import StudioApp
from stoptimes.studio.tui.screens_builder import BuilderScreen
from stoptimes.studio.tui.screens_card import ModelCardScreen
from stoptimes.studio.tui.screens_jobs import JobDetailScreen
from stoptimes.studio.tui.screens_plan import PlanScreen, RunModal
from stoptimes.studio.tui.screens_train import DeleteExperimentModal, TrainScreen
from stoptimes.studio.tui.screens_train_runs import TrainRunsScreen
from textual.widgets import Button, Checkbox, DataTable, Input, Select, SelectionList, Static

from .conftest import FakeClient, make_job

NOW = datetime(2026, 11, 1, tzinfo=UTC)
OPERATOR = Me(name="alice", role="operator", auth="token")
VIEWER = Me(name="vic", role="viewer", auth="token")
REGISTRY = RegistryInfo(uri="/reg", kind="directory", can_promote=True)

EXPERIMENT = {
    "name": "eta-1",
    "target": "eta_seconds",
    "data": {"sources": ["mbta"], "datasets": ["d1"], "start_date": "2026-09-01"},
    "model": {
        "family": "gbm",
        "params": {"depth": 4, "lr": {"kind": "range", "low": 0.01, "high": 0.3}, "mystery": 7},
    },
    "features": ["hour", "legacy_feature"],
    "split": {"kind": "time", "train_fraction": 0.8, "test_fraction": 0.2},
    "seed": 7,
    "outputs": {"registry_dir": "artifacts/models", "tags": ["a"], "future_key": {"x": 1}},
    "baselines": ["schedule"],
    "top_level_extra": "keep me",
}


def make_options(**kw) -> TrainOptions:
    base = dict(
        available=True,
        targets=[NamedOption(name="eta_seconds"), NamedOption(name="arrival_delay_s")],
        families=[
            FamilyOption(
                name="gbm",
                params=[
                    ParamOption(name="depth", default=3, type_hint="int"),
                    ParamOption(name="lr", default=0.1),
                    ParamOption(name="loss", default="l2"),
                ],
            ),
            FamilyOption(name="linear", params=[ParamOption(name="alpha", default=1.0)]),
        ],
        baselines=[NamedOption(name="schedule"), NamedOption(name="constant_speed")],
        default_baselines=["schedule", "constant_speed"],
        features=[
            NamedOption(name="hour", tags=["time"]),
            NamedOption(name="dow", tags=["time"]),
            NamedOption(name="stop_gap", tags=["spatial"]),
        ],
        registry=REGISTRY,
        can_run=True,
    )
    return TrainOptions(**{**base, **kw})


def summary(name: str, **kw) -> ExperimentSummary:
    base = dict(
        name=name, family="gbm", target="eta_seconds", sources=["mbta"], n_features=2,
        split_kind="time", modified_at=NOW,
    )  # fmt: skip
    return ExperimentSummary(**{**base, **kw})


class TrainClient(FakeClient):
    def __init__(self, me: Me = OPERATOR, options: TrainOptions | None = None) -> None:
        super().__init__(jobs=[])
        self._me = me
        self.options = options or make_options()
        self.store = {"eta-1": copy.deepcopy(EXPERIMENT)}
        self.extra = [summary("broken", valid=False, problem="bad yaml", family=None)]
        self.put_error: Exception | None = None
        self.put_calls: list[tuple[str, dict]] = []
        self.deleted: list[str] = []
        self.created: list[tuple] = []
        self.artifact_exists = False

    async def me(self) -> Me:
        return self._me

    async def train_options(self) -> TrainOptions:
        return self.options

    async def list_experiments(self) -> ExperimentList:
        rows = [summary(n) for n in self.store]
        return ExperimentList(experiments=[*rows, *self.extra])

    async def get_experiment(self, name: str) -> ExperimentDoc:
        return ExperimentDoc(
            name=name, experiment=copy.deepcopy(self.store[name]), yaml="y", modified_at=NOW
        )

    async def put_experiment(self, name: str, experiment: dict) -> ExperimentDoc:
        self.put_calls.append((name, copy.deepcopy(experiment)))
        if self.put_error:
            raise self.put_error
        self.store[name] = copy.deepcopy(experiment)
        return ExperimentDoc(name=name, experiment=experiment, yaml="y", modified_at=NOW)

    async def delete_experiment(self, name: str) -> None:
        self.deleted.append(name)
        del self.store[name]

    async def plan_experiment(self, name: str) -> ExperimentPlan:
        return ExperimentPlan(
            plan={"name": name, "target": "eta_seconds", "split": {"kind": "time", "seed": 7}},
            artifact_id=name, artifact_exists=self.artifact_exists, registry=REGISTRY,
            can_run=self.options.can_run,
            reason=None if self.options.can_run else "MLflow registry",
            datasets=[DatasetCheck(name="d1", found=True, where="catalog"),
                      DatasetCheck(name="d2", found=False)],
        )  # fmt: skip

    async def create_job(self, kind, config=None, label=None):
        self.created.append((str(kind), config, label))
        job = make_job(9, JobState.QUEUED)
        self.jobs.append(job)
        return job


async def open_train(pilot, app):
    await pilot.press("3")
    await pilot.pause(0.3)
    assert isinstance(app.screen, TrainScreen)


async def open_builder(pilot, app):
    await open_train(pilot, app)
    await pilot.press("enter")
    await pilot.pause(0.5)
    assert isinstance(app.screen, BuilderScreen)


def notes(app) -> list[str]:
    return [n.message for n in app._notifications]


async def test_list_renders_valid_and_invalid_rows():
    app = StudioApp(client=TrainClient())
    async with app.run_test() as pilot:
        await open_train(pilot, app)
        table = app.screen.query_one(DataTable)
        assert table.row_count == 2
        first = str(table.get_row_at(0))
        assert "eta-1" in first and "gbm" in first and "mbta" in first and "2026-11-01" in first
        bad = table.get_row_at(1)
        assert "invalid: bad yaml" in str(bad[3]) and bad[3].style == "dim"
        await pilot.press("down", "enter")
        await pilot.pause()
        assert isinstance(app.screen, TrainScreen)
        assert any("bad yaml" in n for n in notes(app))


async def test_open_save_round_trip_keeps_untouched_keys():
    client = TrainClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_builder(pilot, app)
        form = app.screen
        assert form.query_one("#f-name", Input).value == "eta-1"
        assert form.query_one("#f-name", Input).disabled
        assert form.query_one("#f-sources", Input).value == "mbta"
        assert form.query_one("#p-0", Input).value == "4"  # depth from the file, not the default
        assert form.query_one("#f-seed", Input).value == "7"
        form.query_one("#f-seed", Input).value = "8"
        await pilot.press("ctrl+s")
        await pilot.pause(0.3)
        assert "saved eta-1" in str(form.query_one("#status-line", Static).render())
    name, sent = client.put_calls[0]
    expected = copy.deepcopy(EXPERIMENT)
    expected["seed"] = 8
    expected["data"]["routes"] = None  # removed below
    del expected["data"]["routes"]
    expected["model"]["params"]["lr"]  # the range survives
    assert name == "eta-1"
    assert sent["model"]["params"]["lr"] == EXPERIMENT["model"]["params"]["lr"]
    assert sent["model"]["params"]["mystery"] == 7 and sent["model"]["params"]["depth"] == 4
    assert sent["outputs"]["future_key"] == {"x": 1} and sent["top_level_extra"] == "keep me"
    assert "legacy_feature" in sent["features"] and "hour" in sent["features"]
    assert sent["seed"] == 8 and sent["data"]["start_date"] == "2026-09-01"
    assert sent["baselines"] == ["schedule"]
    assert "loss" not in sent["model"]["params"]  # a param the file lacks stays unset


async def test_changing_family_resets_params_and_features_are_selectable():
    client = TrainClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_builder(pilot, app)
        form = app.screen
        form.query_one("#f-family", Select).value = "linear"
        await pilot.pause(0.3)
        alpha = form.query_one("#p-0", Input)
        assert alpha.value == "" and alpha.placeholder == "default 1.0"
        alpha.value = "2.5"
        form.query_one("#feat-1", SelectionList).select("hour")
        await pilot.press("ctrl+s")
        await pilot.pause(0.3)
    sent = client.put_calls[0][1]
    assert sent["model"] == {"family": "linear", "params": {"alpha": 2.5}}
    assert sent["features"][0] == "hour"


async def test_new_experiment_defaults_and_save():
    client = TrainClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_train(pilot, app)
        await pilot.press("n")
        await pilot.pause(0.5)
        form = app.screen
        assert isinstance(form, BuilderScreen)
        assert form.query_one("#f-target", Input).value == "eta_seconds"
        form.query_one("#f-name", Input).value = "fresh"
        form.query_one("#f-sources", Input).value = "mbta, bucr"
        form.query_one("#f-family", Select).value = "gbm"
        await pilot.pause(0.3)
        await pilot.press("ctrl+s")
        await pilot.pause(0.3)
    name, sent = client.put_calls[0]
    assert name == "fresh" and sent["data"]["sources"] == ["mbta", "bucr"]
    assert sent["baselines"] == ["schedule", "constant_speed"]
    assert sent["model"]["params"] == {}  # defaults are placeholders, never written


async def test_local_errors_block_save_and_422_problems_are_shown_by_field():
    client = TrainClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_builder(pilot, app)
        form = app.screen
        form.query_one("#f-seed", Input).value = ""
        form.query_one("#p-0", Input).value = "deep"
        await pilot.press("ctrl+s")
        await pilot.pause(0.2)
        assert not client.put_calls
        assert "must be a int" in str(form.query_one("#ep-0", Static).render())
        form.query_one("#p-0", Input).value = "4"
        client.put_error = ExperimentRejected(
            [
                (("split", "n_folds"), "folds needed"),
                (("features", "1"), "unknown feature"),
                (("data",), "no data selected"),
            ]
        )
        await pilot.press("ctrl+s")
        await pilot.pause(0.3)
        assert "folds needed" in str(form.query_one("#e-n_folds", Static).render())
        assert "unknown feature" in str(form.query_one("#e-features", Static).render())
        assert "no data selected" in str(form.query_one("#builder-problems", Static).render())
        assert "fix the problems" in str(form.query_one("#status-line", Static).render())
        client.put_error = StudioError("boom", 500)
        await pilot.press("ctrl+s")
        await pilot.pause(0.3)
        assert "not saved: boom" in str(form.query_one("#status-line", Static).render())


async def test_delete_needs_the_typed_name():
    client = TrainClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_train(pilot, app)
        await pilot.press("d")
        await pilot.pause()
        assert isinstance(app.screen, DeleteExperimentModal)
        button = app.screen.query_one("#confirm-button", Button)
        assert button.disabled
        app.screen.query_one("#confirm-input", Input).value = "eta"
        await pilot.pause()
        assert button.disabled
        app.screen.query_one("#confirm-input", Input).value = "eta-1"
        await pilot.pause()
        assert not button.disabled
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert client.deleted == ["eta-1"]
        await pilot.press("escape")
        await pilot.pause(0.3)
        assert isinstance(app.screen, TrainScreen)
        assert app.screen.query_one(DataTable).row_count == 1


async def test_plan_view_shows_sections_checks_and_overwrite_note():
    client = TrainClient()
    client.artifact_exists = True
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_train(pilot, app)
        await pilot.press("p")
        await pilot.pause(0.4)
        assert isinstance(app.screen, PlanScreen)
        facts = str(app.screen.query_one("#plan-facts", Static).render())
        assert "eta-1" in facts and "already exists" in facts and "can run  yes" in facts
        body = str(app.screen.query_one("#plan-body", Static).render())
        assert "SPLIT" in body and "kind: time" in body
        checks = str(app.screen.query_one("#plan-checks", Static).render())
        assert "d1: found in catalog" in checks and "d2: not found" in checks


async def test_run_requires_overwrite_then_starts_job_and_opens_detail():
    client = TrainClient(options=make_options(tracking=True))
    client.artifact_exists = True
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_train(pilot, app)
        await pilot.press("t")
        await pilot.pause(0.4)
        assert isinstance(app.screen, RunModal)
        start = app.screen.query_one("#run-start", Button)
        assert start.disabled and "already exists" in str(
            app.screen.query_one("#run-facts", Static).render()
        )
        app.screen.query_one("#run-overwrite", Checkbox).value = True
        app.screen.query_one("#run-track", Checkbox).value = True
        await pilot.pause()
        assert not start.disabled
        start.press()
        await pilot.pause(0.4)
        assert isinstance(app.screen, JobDetailScreen)
    kind, config, _ = client.created[0]
    assert kind == "train.run"
    assert config == {"experiment": "eta-1", "overwrite": True, "track": True}


async def test_run_hides_track_without_tracking_and_is_disabled_when_blocked():
    client = TrainClient()
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_train(pilot, app)
        await pilot.press("t")
        await pilot.pause(0.4)
        assert not app.screen.query_one("#run-track", Checkbox).display
        assert not app.screen.query_one("#run-overwrite", Checkbox).display
        assert not app.screen.query_one("#run-start", Button).disabled
        await pilot.press("escape")
        await pilot.pause()
    blocked = TrainClient(options=make_options(available=False, reason="train is not installed"))
    app = StudioApp(client=blocked)
    async with app.run_test() as pilot:
        await open_train(pilot, app)
        assert "train is not installed" in str(app.screen.query_one("#status-line").render())
        await pilot.press("t")
        await pilot.pause(0.3)
        assert isinstance(app.screen, TrainScreen)
        assert any("train is not installed" in n for n in notes(app))
    assert not blocked.created


async def test_training_runs_list_and_model_card():
    client = TrainClient()
    done = make_job(
        1, JobState.SUCCEEDED,
        result={"artifact_id": "eta-1", "family": "gbm", "metrics": {"test_mae_seconds": 41.25}},
    )  # fmt: skip
    done = done.model_copy(update={"config": {"experiment": "eta-1"}})
    client.jobs = [done, make_job(2, JobState.FAILED, error="boom")]
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await open_train(pilot, app)
        await pilot.press("R")
        await pilot.pause(0.4)
        assert isinstance(app.screen, TrainRunsScreen)
        row = str(app.screen.query_one(DataTable).get_row_at(0))
        assert "eta-1" in row and "41.2" in row and "1m15s" in row
        await pilot.press("down", "m")
        await pilot.pause()
        assert isinstance(app.screen, TrainRunsScreen)  # a failed run has no model
        await pilot.press("up", "m")
        await pilot.pause(0.3)
        assert isinstance(app.screen, ModelCardScreen)
        await pilot.press("escape")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert isinstance(app.screen, JobDetailScreen)


async def test_viewer_gets_read_only_notices():
    client = TrainClient(me=VIEWER)
    app = StudioApp(client=client)
    async with app.run_test() as pilot:
        await pilot.pause(0.2)
        await open_train(pilot, app)
        for key in ("n", "d", "t"):
            await pilot.press(key)
            await pilot.pause(0.2)
            assert isinstance(app.screen, TrainScreen)
        assert sum("Read-only" in n for n in notes(app)) >= 1
        await pilot.press("enter")
        await pilot.pause(0.5)
        assert isinstance(app.screen, BuilderScreen)
        await pilot.press("ctrl+s")
        await pilot.pause(0.2)
    assert not client.put_calls and not client.deleted and not client.created
