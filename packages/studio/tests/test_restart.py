"""An API restart: live jobs are re-attached, dead ones are `lost`, nothing is retried."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable

from stoptimes.studio.jobs import proc
from stoptimes.studio.jobs.runner import LOST_NEVER_STARTED, LOST_RESTARTED, JobRunner
from stoptimes.studio.jobs.supervise import write_exit_code
from stoptimes.studio.schemas import JobCreate, JobState

from .conftest import HEAVY_KIND, wait_for, wait_terminal


async def test_restart_reattaches_to_a_live_job(make_runner: Callable[..., JobRunner]) -> None:
    first = make_runner()
    await first.start()
    rec = first.submit(JobCreate(kind=HEAVY_KIND, config={"lines": 15, "sleep": 0.1}))
    log_path = first.job_dir(rec.id) / "output.log"
    await wait_for(first, rec.id, lambda _: log_path.stat().st_size > 0)
    await first.stop()  # the "API" goes away; the detached job keeps running

    second = make_runner()
    await second.start()
    try:
        assert second.get(rec.id).state is JobState.RUNNING
        done = await wait_terminal(second, rec.id)
        assert done.state is JobState.SUCCEEDED, done
        assert done.exit_code == 0
        assert "line 14" in (second.job_dir(rec.id) / "output.log").read_text()
    finally:
        await second.stop()


async def test_restart_reattached_job_can_be_cancelled(
    make_runner: Callable[..., JobRunner],
) -> None:
    first = make_runner()
    await first.start()
    rec = first.submit(JobCreate(kind=HEAVY_KIND, config={"lines": 300, "sleep": 0.1}))
    log_path = first.job_dir(rec.id) / "output.log"
    await wait_for(first, rec.id, lambda _: log_path.stat().st_size > 0)
    await first.stop()

    second = make_runner()
    await second.start()
    try:
        second.cancel(rec.id)
        done = await wait_terminal(second, rec.id)
        assert done.state is JobState.CANCELLED
    finally:
        await second.stop()


async def test_restart_marks_dead_and_reused_pids_lost(
    make_runner: Callable[..., JobRunner],
) -> None:
    runner = make_runner()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])  # noqa: S603
    dead.wait()
    gone = _running_record(runner, "gone", pid=dead.pid, proc_start="Mon Jan  1 00:00:00 2024")
    # A live pid that is not the job's process (pid reuse): this test process.
    reused = _running_record(runner, "reused", pid=os.getpid(), proc_start="not the start time")
    queued = runner.store.save(gone.evolve(id="queued", state=JobState.QUEUED, pid=None))
    (runner.job_dir("queued")).mkdir(parents=True)

    runner.reconcile()

    assert runner.get(gone.id).state is JobState.LOST
    assert runner.get(gone.id).error == LOST_RESTARTED
    assert runner.get(reused.id).state is JobState.LOST
    assert runner.get(queued.id).state is JobState.LOST
    assert runner.get(queued.id).error == LOST_NEVER_STARTED
    assert proc.pid_alive(os.getpid())  # the reused pid was left alone


async def test_restart_finishes_a_job_that_ended_while_down(
    make_runner: Callable[..., JobRunner],
) -> None:
    runner = make_runner()
    rec = _running_record(runner, "ended", pid=999_999, proc_start=None)
    write_exit_code(runner.job_dir(rec.id), 0)
    runner.reconcile()
    assert runner.get(rec.id).state is JobState.SUCCEEDED


def _running_record(runner: JobRunner, job_id: str, *, pid: int, proc_start: str | None):
    from datetime import UTC, datetime

    from stoptimes.studio.jobs.store import JobRecord

    runner.job_dir(job_id).mkdir(parents=True)
    (runner.job_dir(job_id) / "output.log").write_text("")
    return runner.store.save(
        JobRecord(
            id=job_id,
            kind=HEAVY_KIND,
            state=JobState.RUNNING,
            config={},
            argv=["x"],
            created_at=datetime.now(UTC),
            started_at=datetime.now(UTC),
            pid=pid,
            proc_start=proc_start,
        )
    )
