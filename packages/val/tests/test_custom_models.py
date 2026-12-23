"""`custom:<name>` predictors: a folder per model, loaded in isolation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from stoptimes.core.gtfs.static import GtfsStaticLoader
from stoptimes.val.engine.assembly import is_known_predictor_id, resolve_predictor_factory
from stoptimes.val.engine.runtime import ReplayFeedSource, run_engine
from stoptimes.val.predictors.custom import (
    CUSTOM_MODELS_ENV,
    custom_fingerprints,
    fingerprint,
    installed_fingerprints,
    list_custom_models,
)
from stoptimes.val.provenance import RunProvenance, build_run_provenance
from stoptimes.val.storage.sqlite import SqliteStorage

from tests.test_engine_replay import _build_snapshots

_MINI_GTFS = Path(__file__).parent / "fixtures" / "mini_gtfs.zip"

PREDICTOR = """
from __future__ import annotations
from dataclasses import dataclass
from helper import VALUE

@dataclass
class Model:
    seen: object = None
    loader: object = None
    def attach_static_loader(self, loader):
        self.loader = loader
    def predict(self, trip, upcoming, latest, trip_updates):
        return [(VALUE, trip_updates, self.loader)]

def build():
    return Model()
"""


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(CUSTOM_MODELS_ENV, str(tmp_path))
    return tmp_path


def add(root: Path, name: str, value: str = "x", source: str = PREDICTOR, card: str = "") -> Path:
    folder = root / name
    folder.mkdir()
    (folder / "predictor.py").write_text(source)
    (folder / "helper.py").write_text(f"VALUE = {value!r}\n")
    if card:
        (folder / "model.yaml").write_text(card)
    return folder


def build(name: str):
    return resolve_predictor_factory(f"custom:{name}")()


def test_predicts_without_the_agency_predictions(models: Path) -> None:
    add(models, "a")
    predictor = build("a")
    predictor.attach_static_loader("schedule")
    assert predictor.predictor_id == "custom:a"
    assert predictor.predict(None, [], None, {"stop": 1}, position_history=[]) == [
        ("x", None, "schedule")
    ]


def test_position_history_reaches_a_model_that_asks_for_it(models: Path) -> None:
    source = """
class Model:
    accepts_position_history = True
    def predict(self, trip, upcoming, latest, trip_updates, position_history=None):
        return position_history
def build():
    return Model()
"""
    add(models, "a", source=source)
    assert build("a").predict(None, [], None, None, position_history=[1, 2]) == [1, 2]


def test_same_named_helper_files_do_not_mix(models: Path) -> None:
    add(models, "a", "from a")
    add(models, "b", "from b")
    first, second = build("a"), build("b")
    assert first.predict(None, [], None, None)[0][0] == "from a"
    assert second.predict(None, [], None, None)[0][0] == "from b"


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ("import not_a_module", "not_a_module"),
        ("raise SystemExit('stop')", "stop"),
        ("x = 1", "build"),
        ("def build():\n    return object()", "predict"),
    ],
)
def test_a_model_that_cannot_load_fails_only_its_own_predictions(
    models: Path, source: str, reason: str
) -> None:
    add(models, "bad", source=source)
    predictor = build("bad")
    predictor.attach_static_loader(SimpleNamespace())
    with pytest.raises(RuntimeError, match=reason):
        predictor.predict(None, [], None, None, position_history=[])


def test_a_failing_schedule_hook_does_not_raise_into_the_run(models: Path) -> None:
    source = """
class Model:
    def attach_static_loader(self, loader):
        raise ValueError("no trips")
    def predict(self, *args):
        return []
def build():
    return Model()
"""
    add(models, "a", source=source)
    predictor = build("a")
    predictor.attach_static_loader(None)
    with pytest.raises(RuntimeError, match="no trips"):
        predictor.predict(None, [], None, None)


@pytest.mark.parametrize("name", ["missing", "../a", "a/b", ".", "..", ".hidden", ""])
def test_unknown_or_unsafe_names_are_rejected(models: Path, name: str) -> None:
    add(models, "a")
    assert not is_known_predictor_id(f"custom:{name}")
    assert is_known_predictor_id("custom:a")


def test_listing_reads_the_description(models: Path) -> None:
    add(
        models,
        "a",
        card="description: Blend\nauthor: Ana\nroutes: [1, 28]\n"
        "training_data: {first_day: 2026-08-14, last_day: 2026-12-21}\n",
    )
    add(models, "b", card="[not: a, mapping")
    (models / "notes").mkdir()  # no predictor.py
    a, b = list_custom_models()
    assert (a.name, a.description, a.author, a.routes) == ("a", "Blend", "Ana", ("1", "28"))
    assert (a.first_day, a.last_day) == ("2026-08-14", "2026-12-21")
    assert b.name == "b" and b.problem


def test_no_folder_means_no_custom_models(models: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CUSTOM_MODELS_ENV, str(models / "nowhere"))
    assert list_custom_models() == []


def test_fingerprint_follows_content_and_ignores_caches(models: Path) -> None:
    folder = add(models, "a")
    before = fingerprint(folder)
    (folder / "__pycache__").mkdir()
    (folder / "__pycache__" / "helper.pyc").write_bytes(b"1")
    assert fingerprint(folder) == before
    (folder / "helper.py").write_text("VALUE = 2\n")
    assert fingerprint(folder) != before


def test_run_provenance_keeps_the_fingerprint(models: Path) -> None:
    folder = add(models, "a")
    prints = custom_fingerprints([build("a"), SimpleNamespace(predictor_id="gtfsrt")])
    assert prints == {"custom:a": fingerprint(folder)}
    assert installed_fingerprints(["gtfsrt", "custom:a", "custom:gone"]) == prints
    prov = build_run_provenance(
        source_name="s", source_config={}, detectors=[], predictor_ids=["custom:a"], seed=None,
        custom_models=prints,
    )
    assert RunProvenance.from_dict(prov.to_dict()).custom_models == prints


async def test_a_run_lets_other_work_in_between_buses(tmp_path: Path) -> None:
    """Slow models must not keep Studio from answering requests for a whole tick."""
    turns = 0

    async def other_work() -> None:
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    class Recorder:
        predictor_id = "recorder"
        seen: list[int] = []

        def predict(self, *_args: object) -> list:
            self.seen.append(turns)
            return []

    task = asyncio.create_task(other_work())
    recorder = Recorder()
    with SqliteStorage(tmp_path / "run.sqlite") as storage:
        await run_engine(
            feed_source=ReplayFeedSource(_build_snapshots()),
            static_loader=GtfsStaticLoader(_MINI_GTFS),
            predictors=[recorder],
            detectors=[],
            storage=storage,
            duration_s=60,
            poll_interval_s=0,
        )
    task.cancel()
    assert len(recorder.seen) > 1
    assert recorder.seen == sorted(set(recorder.seen))
