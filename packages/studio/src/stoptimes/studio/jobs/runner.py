"""The job runner: queue, start, watch, cancel and re-attach CLI subprocesses.

docs/UI_DESIGN.md §3.3. Every method runs on the API's event loop thread
(`tick` is called from the loop task and after each submit/cancel), so the
runner needs no locking of its own; the store serialises its connection.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import subprocess
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stoptimes.core.catalog.models import DatasetEntry
from stoptimes.studio.jobs import files, proc
from stoptimes.studio.jobs.registry import BuildContext, JobConfigError, JobSpec, Registry
from stoptimes.studio.jobs.store import JobRecord, JobStore
from stoptimes.studio.jobs.supervise import EXIT_CODE_FILENAME
from stoptimes.studio.schemas import TERMINAL_STATES, Job, JobCreate, JobKind, JobState

log = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL = 0.25
DEFAULT_KILL_GRACE = 10.0
LOST_RESTARTED = "lost: the API restarted and the process is gone"
LOST_NEVER_STARTED = "lost: the API restarted before the job started"


class JobNotFoundError(KeyError):
    pass


class JobUnavailableError(ValueError):
    """The kind has no builder yet."""


class JobTerminalError(ValueError):
    """The job has already finished."""


def _now() -> datetime:
    return datetime.now(UTC)


def _read_exit_code(job_dir: Path) -> int | None:
    path = job_dir / EXIT_CODE_FILENAME
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except FileNotFoundError:
        return None
    except ValueError:
        log.warning("unreadable exit code in %s", path)
        return None


class JobRunner:
    def __init__(
        self,
        store: JobStore,
        jobs_dir: Path,
        registry: Registry,
        *,
        max_heavy: int = 1,
        max_light: int = 2,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        kill_grace: float = DEFAULT_KILL_GRACE,
        dataset_lookup: Callable[[str], DatasetEntry | None] | None = None,
    ) -> None:
        self.store = store
        self.jobs_dir = jobs_dir
        self.registry = registry
        self.max_heavy = max_heavy
        self.max_light = max_light
        self.poll_interval = poll_interval
        self.kill_grace = kill_grace
        self._dataset_lookup = dataset_lookup
        self._children: dict[str, subprocess.Popen[bytes]] = {}
        self._kill_at: dict[str, float] = {}
        self._task: asyncio.Task[None] | None = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        self.reconcile()
        self.tick()
        self._task = asyncio.create_task(self._loop(), name="studio-job-runner")

    async def stop(self) -> None:
        """Stop watching. Running jobs are detached and keep running."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - keep the runner alive; the error is logged
                log.exception("job runner tick failed")
            await asyncio.sleep(self.poll_interval)

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def reconcile(self) -> None:
        """After a restart: re-attach live jobs, finish those that ended, lose the rest."""
        active = self.store.list(states=(JobState.QUEUED, JobState.RUNNING), newest_first=False)
        for rec in active:
            if rec.state is JobState.QUEUED:
                self._finish(rec, JobState.LOST, error=LOST_NEVER_STARTED)
            elif rec.pid is not None and proc.is_same_process(rec.pid, rec.proc_start):
                log.info("re-attached to job %s (pid %s)", rec.id, rec.pid)
                if rec.cancel_requested:
                    self._kill_at[rec.id] = time.monotonic() + self.kill_grace
            elif _read_exit_code(self.job_dir(rec.id)) is not None:
                self._finalize(rec, _read_exit_code(self.job_dir(rec.id)))
            else:
                self._finish(rec, JobState.LOST, error=LOST_RESTARTED)

    # ── requests ──────────────────────────────────────────────────────────────

    def spec(self, kind: JobKind) -> JobSpec | None:
        return self.registry.get(kind)

    def submit(self, request: JobCreate, started_by: str = "local") -> JobRecord:
        spec = self.spec(request.kind)
        if spec is None or spec.builder is None:
            reason = spec.reason if spec is not None else "unknown job kind"
            raise JobUnavailableError(f"job kind {request.kind.value!r} is {reason}")
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.job_dir(job_id)
        ctx = (
            BuildContext(job_dir=job_dir)
            if self._dataset_lookup is None
            else BuildContext(job_dir=job_dir, dataset_lookup=self._dataset_lookup)
        )
        built = spec.builder(request.config, ctx)  # raises JobConfigError
        job_dir.mkdir(parents=True, exist_ok=False)
        files.write_config(job_dir, built.config)
        for filename, content in built.files.items():
            (job_dir / filename).write_text(content, encoding="utf-8")
        (job_dir / files.LOG_FILENAME).touch()
        rec = self.store.save(
            JobRecord(
                id=job_id,
                kind=request.kind,
                state=JobState.QUEUED,
                label=request.label,
                config=built.config,
                argv=built.argv,
                created_at=_now(),
                started_by=started_by,
            )
        )
        self.tick()
        return self.store.get(job_id) or rec

    def cancel(self, job_id: str) -> JobRecord:
        rec = self.get(job_id)
        if rec.state in TERMINAL_STATES:
            raise JobTerminalError(f"job {job_id} is already {rec.state.value}")
        if rec.state is JobState.QUEUED:
            return self._finish(rec, JobState.CANCELLED)
        rec = self.store.save(rec.evolve(cancel_requested=True))
        if rec.pid is not None and proc.signal_group(rec.pid, signal.SIGTERM):
            self._kill_at[rec.id] = time.monotonic() + self.kill_grace
        self.tick()
        return self.get(job_id)

    def get(self, job_id: str) -> JobRecord:
        rec = self.store.get(job_id)
        if rec is None:
            raise JobNotFoundError(job_id)
        return rec

    def to_job(self, rec: JobRecord) -> Job:
        return Job(
            id=rec.id,
            kind=rec.kind,
            state=rec.state,
            label=rec.label,
            config=rec.config,
            argv=rec.argv,
            created_at=rec.created_at,
            started_at=rec.started_at,
            finished_at=rec.finished_at,
            exit_code=rec.exit_code,
            started_by=rec.started_by,
            progress=rec.progress,
            result=rec.result,
            error=rec.error,
            log_bytes=files.file_size(self.job_dir(rec.id) / files.LOG_FILENAME),
        )

    # ── the loop body ─────────────────────────────────────────────────────────

    def tick(self) -> None:
        for rec in self.store.list(states=(JobState.RUNNING,), newest_first=False):
            self._watch(rec)
        self._start_queued()

    def _watch(self, rec: JobRecord) -> None:
        job_dir = self.job_dir(rec.id)
        child = self._children.get(rec.id)
        returned = child.poll() if child is not None else None
        exit_code = _read_exit_code(job_dir)
        if exit_code is not None or returned is not None:
            self._finalize(rec, exit_code)
            return
        if child is None and (rec.pid is None or not proc.pid_alive(rec.pid)):
            self._finalize(rec, None)
            return
        deadline = self._kill_at.get(rec.id)
        if deadline is not None and time.monotonic() >= deadline and rec.pid is not None:
            log.info("job %s ignored SIGTERM; sending SIGKILL", rec.id)
            proc.signal_group(rec.pid, signal.SIGKILL)
            self._kill_at.pop(rec.id, None)
        progress = files.read_progress(job_dir / files.EVENTS_FILENAME)
        if progress is not None and progress != rec.progress:
            self.store.save(rec.evolve(progress=progress))

    def _start_queued(self) -> None:
        running = self.store.list(states=(JobState.RUNNING,))
        heavy = sum(1 for r in running if self._is_heavy(r.kind))
        light = len(running) - heavy
        for rec in self.store.list(states=(JobState.QUEUED,), newest_first=False):
            if self._is_heavy(rec.kind):
                if heavy >= self.max_heavy:
                    continue
                heavy += 1
            else:
                if light >= self.max_light:
                    continue
                light += 1
            self._launch(rec)

    def _is_heavy(self, kind: JobKind) -> bool:
        spec = self.spec(kind)
        return spec.heavy if spec is not None else True

    def _launch(self, rec: JobRecord) -> None:
        job_dir = self.job_dir(rec.id)
        try:
            child = proc.spawn(
                rec.argv,
                job_dir=job_dir,
                log_path=job_dir / files.LOG_FILENAME,
                events_path=job_dir / files.EVENTS_FILENAME,
            )
        except OSError as exc:
            log.error("job %s could not start: %s", rec.id, exc)
            self._finish(rec, JobState.FAILED, error=f"could not start: {exc}")
            return
        self._children[rec.id] = child
        self.store.save(
            rec.evolve(
                state=JobState.RUNNING,
                started_at=_now(),
                pid=child.pid,
                proc_start=proc.process_start_time(child.pid),
            )
        )
        log.info("started job %s (%s) as pid %s", rec.id, rec.kind.value, child.pid)

    def _finalize(self, rec: JobRecord, exit_code: int | None) -> JobRecord:
        """The process has ended; record how."""
        child = self._children.pop(rec.id, None)
        if child is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=1)  # the supervisor exits right after writing exit_code
        self._kill_at.pop(rec.id, None)
        job_dir = self.job_dir(rec.id)
        if rec.cancel_requested:
            state, error = JobState.CANCELLED, None
        elif exit_code == 0:
            state, error = JobState.SUCCEEDED, None
        else:
            tail = "\n".join(files.tail_lines(job_dir / files.LOG_FILENAME))
            prefix = "" if exit_code is not None else "the process ended without an exit code\n"
            state, error = JobState.FAILED, (prefix + tail) or None
        progress = files.read_progress(job_dir / files.EVENTS_FILENAME) or rec.progress
        return self._finish(
            rec,
            state,
            error=error,
            exit_code=exit_code,
            result=self._collect_result(rec, job_dir),
            progress=progress,
        )

    def _collect_result(self, rec: JobRecord, job_dir: Path) -> dict[str, Any] | None:
        """The kind's collector result if it has one, else `result.json` / last JSON log line."""
        spec = self.registry.get(rec.kind)
        if spec is not None and spec.collector is not None:
            try:
                collected = spec.collector(job_dir)
            except Exception:
                log.exception("result collector for job %s failed", rec.id)
                collected = None
            if collected is not None:
                return collected
        return files.read_result(job_dir)

    def _finish(self, rec: JobRecord, state: JobState, **changes: object) -> JobRecord:
        log.info("job %s → %s", rec.id, state.value)
        return self.store.save(rec.evolve(state=state, finished_at=_now(), **changes))


__all__ = [
    "JobConfigError",
    "JobNotFoundError",
    "JobRunner",
    "JobTerminalError",
    "JobUnavailableError",
]
