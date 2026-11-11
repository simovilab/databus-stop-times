"""A fake Studio client built from the schemas contract."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from stoptimes.studio.schemas import (
    TERMINAL_STATES,
    Job,
    JobList,
    JobState,
    LogMessage,
    Me,
    StateMessage,
)

T0 = datetime(2026, 11, 11, 9, 0, tzinfo=UTC)


def make_job(i: int, state: JobState, **kw) -> Job:
    return Job(
        id=f"job{i:05d}",
        kind="train.run",
        state=state,
        label=f"label-{i}",
        config={},
        argv=["stoptimes"],
        created_at=T0,
        started_at=T0,
        finished_at=T0 + timedelta(seconds=75) if state in TERMINAL_STATES else None,
        started_by="alice",
        **kw,
    )


class FakeClient:
    api_url = "http://fake"

    def __init__(self, jobs: list[Job] | None = None, *, down: bool = False) -> None:
        self.jobs = (
            jobs
            if jobs is not None
            else [
                make_job(1, JobState.RUNNING),
                make_job(2, JobState.FAILED, error="boom"),
            ]
        )
        self.down = down
        self.cancelled: list[str] = []
        self.states_requested: list[JobState | None] = []

    async def list_jobs(self, kind=None, state=None, limit=50) -> JobList:
        if self.down:
            raise httpx.ConnectError("down")
        self.states_requested.append(state)
        return JobList(jobs=[j for j in self.jobs if state is None or j.state == state])

    async def get_job(self, job_id: str) -> Job:
        return next(j for j in self.jobs if j.id == job_id)

    async def cancel_job(self, job_id: str) -> Job:
        self.cancelled.append(job_id)
        job = await self.get_job(job_id)
        return job.model_copy(update={"state": JobState.CANCELLED})

    async def stream_job(self, job_id: str, offset: int = 0) -> AsyncIterator:
        yield LogMessage(offset=0, text="epoch 1 done\nepoch 2 ")
        yield LogMessage(offset=20, text="done\n")
        job = await self.get_job(job_id)
        if job.state in TERMINAL_STATES:
            yield StateMessage(job=job)

    async def me(self) -> Me:
        return Me(name="alice", role="operator", auth="local")

    async def aclose(self) -> None:
        pass


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()
