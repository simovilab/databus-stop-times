"""The `train.run` job kind: builder argv, refusals, collector, capabilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from stoptimes.core.registry import FilesystemRegistry
from stoptimes.studio.app import create_app
from stoptimes.studio.experiments import put_experiment
from stoptimes.studio.jobs.registry import (
    CLI_PREFIX,
    BuildContext,
    JobConfigError,
    default_registry,
)
from stoptimes.studio.jobs.train_run import (
    EXPERIMENT_COPY,
    build_train_run,
    collect_train_run,
)
from stoptimes.studio.schemas import JobKind

from .test_experiments_api import experiment


@pytest.fixture
def exp_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "experiments"
    put_experiment("exp1", experiment(), directory)
    return directory


@pytest.fixture
def ctx(tmp_path: Path, exp_dir: Path) -> BuildContext:
    root = tmp_path / "registry"
    return BuildContext(
        job_dir=tmp_path / "job1",
        experiments_dir=exp_dir,
        registry_factory=lambda: FilesystemRegistry(root),
    )


def test_argv_without_tracking(ctx: BuildContext, exp_dir: Path, tmp_path: Path) -> None:
    built = build_train_run({"experiment": "exp1"}, ctx)
    copy = str(ctx.job_dir / EXPERIMENT_COPY)
    assert built.argv == [
        *CLI_PREFIX, "train", "run", copy,
        "--registry", str(tmp_path / "registry"), "--json", "--track", "",
    ]  # fmt: skip
    assert built.files == {EXPERIMENT_COPY: (exp_dir / "exp1.yaml").read_text()}
    assert built.config == {"experiment": "exp1", "overwrite": False, "track": False}


def test_env_tracking_never_leaks_into_an_untracked_run(
    ctx: BuildContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STOPTIMES_TRACKING", "https://tracking.example.test")
    argv = build_train_run({"experiment": "exp1"}, ctx).argv
    assert argv[argv.index("--track") + 1] == ""


def test_track_and_overwrite(ctx: BuildContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STOPTIMES_TRACKING", "mlflow+https://tracking.example.test")
    built = build_train_run({"experiment": "exp1", "track": True, "overwrite": True}, ctx)
    assert built.argv[built.argv.index("--track") + 1] == "https://tracking.example.test"
    assert built.argv[-1] == "--overwrite"


def test_track_without_a_server_is_refused(ctx: BuildContext) -> None:
    with pytest.raises(JobConfigError, match="no tracking server"):
        build_train_run({"experiment": "exp1", "track": True}, ctx)


def test_mlflow_registry_is_refused(ctx: BuildContext) -> None:
    class Remote:
        uri = "mlflow+https://u:p@ml.example.test"

    bound = BuildContext(
        job_dir=ctx.job_dir,
        experiments_dir=ctx.experiments_dir,
        registry_factory=Remote,  # type: ignore[arg-type,return-value]
    )
    with pytest.raises(JobConfigError, match="training from Studio needs a directory registry"):
        build_train_run({"experiment": "exp1"}, bound)


@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"experiment": "nope"}, "no saved experiment"),
        ({"experiment": "../exp1"}, "string_pattern_mismatch"),
        ({"experiment": "exp1", "path": "/x"}, "extra_forbidden"),
        ({}, "missing"),
    ],
)
def test_rejected_configs(ctx: BuildContext, config: dict[str, Any], match: str) -> None:
    with pytest.raises(JobConfigError) as info:
        build_train_run(config, ctx)
    assert match in str(info.value.detail)
    assert not ctx.job_dir.exists()  # a refused build leaves nothing behind


def _log(tmp_path: Path, text: str) -> Path:
    job = tmp_path / "job"
    job.mkdir()
    (job / "output.log").write_text(text)
    return job


def test_collector_takes_the_last_result_line(tmp_path: Path) -> None:
    result = {"artifact_id": "exp1", "family": "xgboost", "metrics": {"test_mae_seconds": 41.5}}
    job = _log(
        tmp_path, f'warning {{"artifact_id": 1}}\n{json.dumps(result)}\n{{"other": 1}}\ndone\n'
    )
    assert collect_train_run(job) == result


@pytest.mark.parametrize(
    "text", ["", "no json here\n", '{"artifact_id": "x"}\n', '{"artifact_id": "x", "family": 3}\n']
)
def test_collector_without_a_valid_result(tmp_path: Path, text: str) -> None:
    assert collect_train_run(_log(tmp_path, text)) is None
    assert collect_train_run(tmp_path / "missing") is None


def test_collector_allows_null_metrics(tmp_path: Path) -> None:
    line = '{"artifact_id": "a", "family": "f", "metrics": {"test_r2": null}}\n'
    assert collect_train_run(_log(tmp_path, line))["metrics"] == {"test_r2": None}  # type: ignore[index]


def test_default_registry_and_capabilities(make_runner: Any) -> None:
    spec = default_registry()[JobKind.TRAIN_RUN]
    assert spec.available and spec.heavy and spec.collector is collect_train_run
    with TestClient(create_app(runner=make_runner())) as client:
        kinds = {k["kind"]: k for k in client.get("/api/capabilities").json()["jobs"]}
    assert kinds["train.run"]["available"] is True
    assert kinds["val.replay"]["available"] is True


def test_unavailable_without_train(monkeypatch: pytest.MonkeyPatch) -> None:
    from stoptimes.studio.jobs import train_run

    monkeypatch.setattr(train_run, "train_installed", lambda: False)
    spec = default_registry()[JobKind.TRAIN_RUN]
    assert not spec.available and "stoptimes.train" in (spec.reason or "")


def test_runner_writes_the_experiment_copy(
    make_runner: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Submitting through the runner copies the YAML into the job folder (and stays queued-safe)."""
    from stoptimes.studio.config import experiments_dir
    from stoptimes.studio.jobs.registry import JobSpec, with_spec
    from stoptimes.studio.schemas import JobCreate

    monkeypatch.setenv("STOPTIMES_REGISTRY", str(tmp_path / "registry"))
    put_experiment("exp1", experiment(), experiments_dir())
    runner = make_runner()
    runner.registry = with_spec(
        runner.registry, JobSpec(JobKind.TRAIN_RUN, heavy=True, builder=build_train_run)
    )
    rec = runner.submit(JobCreate(kind=JobKind.TRAIN_RUN, config={"experiment": "exp1"}))
    copy = runner.job_dir(rec.id) / EXPERIMENT_COPY
    assert copy.read_text() == (experiments_dir() / "exp1.yaml").read_text()
    assert rec.argv[len(CLI_PREFIX) : len(CLI_PREFIX) + 3] == ["train", "run", str(copy)]
    runner.cancel(rec.id)
    assert sys.executable  # silence unused import on some linters
