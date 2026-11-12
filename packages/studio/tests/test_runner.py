"""The job runner against a fake command: states, errors, results, cancel, queueing."""

from __future__ import annotations

import pytest
from stoptimes.studio.jobs import files
from stoptimes.studio.jobs.runner import JobRunner, JobTerminalError, JobUnavailableError
from stoptimes.studio.schemas import JobCreate, JobKind, JobProgress, JobState

from .conftest import HEAVY_KIND, LIGHT_KIND, wait_for, wait_terminal


def _submit(runner: JobRunner, kind: JobKind = HEAVY_KIND, **config: object):
    return runner.submit(JobCreate(kind=kind, config=dict(config), label="t"))


async def _wait_output(runner: JobRunner, job_id: str) -> None:
    """Wait until the command itself is running (it has printed something)."""
    log_path = runner.job_dir(job_id) / files.LOG_FILENAME
    await wait_for(runner, job_id, lambda _: files.file_size(log_path) > 0)


async def test_happy_path_writes_job_folder_and_succeeds(runner: JobRunner) -> None:
    rec = _submit(runner, lines=3, events=True, result={"artifact": "a1", "mae": 12.5})
    done = await wait_terminal(runner, rec.id)

    assert done.state is JobState.SUCCEEDED
    assert done.exit_code == 0
    assert done.started_at is not None and done.finished_at is not None
    assert done.result == {"artifact": "a1", "mae": 12.5}
    assert done.progress == JobProgress(stage="work", done=3, total=3)
    assert done.error is None
    job_dir = runner.job_dir(rec.id)
    assert (job_dir / files.CONFIG_FILENAME).read_text().startswith("events: true")
    assert (job_dir / files.LOG_FILENAME).read_text() == "line 0\nline 1\nline 2\n"
    job = runner.to_job(done)
    assert job.log_bytes == len("line 0\nline 1\nline 2\n")
    assert job.label == "t"


async def test_result_falls_back_to_last_json_line(runner: JobRunner) -> None:
    rec = _submit(runner, lines=1, last_json={"rows": 7})
    done = await wait_terminal(runner, rec.id)
    assert done.result == {"rows": 7}


async def test_failure_keeps_the_log_tail_as_error(runner: JobRunner) -> None:
    rec = _submit(runner, lines=30, exit=3, stderr="boom: it broke")
    done = await wait_terminal(runner, rec.id)

    assert done.state is JobState.FAILED
    assert done.exit_code == 3
    lines = done.error.splitlines()
    assert len(lines) == 20
    assert lines[-1] == "boom: it broke"
    assert lines[0] == "line 11"


async def test_cancel_running_job_with_sigterm(runner: JobRunner) -> None:
    rec = _submit(runner, lines=200, sleep=0.1)
    await _wait_output(runner, rec.id)
    runner.cancel(rec.id)
    done = await wait_terminal(runner, rec.id)
    assert done.state is JobState.CANCELLED
    assert done.exit_code == -15


async def test_cancel_escalates_to_sigkill(runner: JobRunner) -> None:
    rec = _submit(runner, lines=200, sleep=0.1, ignore_term=True)
    await _wait_output(runner, rec.id)
    runner.cancel(rec.id)
    done = await wait_terminal(runner, rec.id, timeout=10)
    assert done.state is JobState.CANCELLED
    assert done.exit_code is None  # SIGKILL took the supervisor too


async def test_cancel_queued_and_terminal(runner: JobRunner) -> None:
    first = _submit(runner, lines=100, sleep=0.1)
    second = _submit(runner, lines=1)
    assert runner.get(second.id).state is JobState.QUEUED
    assert runner.cancel(second.id).state is JobState.CANCELLED
    with pytest.raises(JobTerminalError):
        runner.cancel(second.id)
    runner.cancel(first.id)
    await wait_terminal(runner, first.id)


async def test_heavy_jobs_queue_behind_the_limit(runner: JobRunner) -> None:
    first = _submit(runner, lines=5, sleep=0.1)
    second = _submit(runner, lines=1)
    light = _submit(runner, kind=LIGHT_KIND, lines=1)
    assert runner.get(first.id).state is JobState.RUNNING
    assert runner.get(second.id).state is JobState.QUEUED
    # Light jobs have their own pool and do not wait for the heavy one.
    light_done = await wait_terminal(runner, light.id)
    assert runner.get(second.id).state is JobState.QUEUED
    first_done = await wait_terminal(runner, first.id)
    second_done = await wait_terminal(runner, second.id)
    assert light_done.state is first_done.state is second_done.state is JobState.SUCCEEDED
    assert second_done.started_at >= first_done.finished_at


async def test_unavailable_kind_is_refused(runner: JobRunner) -> None:
    with pytest.raises(JobUnavailableError, match="not available yet"):
        runner.submit(JobCreate(kind=JobKind.VAL_WALK_FORWARD, config={}))
    assert runner.store.list() == []
