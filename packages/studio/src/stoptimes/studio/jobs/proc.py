"""Starting, identifying and signalling detached job processes (POSIX only).

A job runs under `stoptimes.studio.jobs.supervise`, started in its own session
so it outlives an API restart and so a cancel can signal the whole process
group. A pid alone is not an identity (pids are reused), so the process start
time reported by `ps` is stored next to it and compared on re-attach.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

log = logging.getLogger(__name__)

EVENTS_ENV = "STOPTIMES_JOB_EVENTS"
# Where a command may leave `result.json` (it no longer runs inside the job folder).
JOB_DIR_ENV = "STOPTIMES_JOB_DIR"


def spawn(
    argv: Sequence[str], *, job_dir: Path, log_path: Path, events_path: Path
) -> subprocess.Popen[bytes]:
    """Start `argv` under the supervisor, detached, output appended to `log_path`."""
    env: Mapping[str, str] = {
        **os.environ,
        EVENTS_ENV: str(events_path),
        JOB_DIR_ENV: str(job_dir),
        "PYTHONUNBUFFERED": "1",
    }
    command = [sys.executable, "-m", "stoptimes.studio.jobs.supervise", str(job_dir), "--", *argv]
    with open(log_path, "ab") as out:
        return subprocess.Popen(  # noqa: S603 - argv is built by the server, never by a client
            command,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            # Run where the API runs (the project directory), not in the job folder:
            # the CLI's relative defaults (./examples/agencies, ./artifacts) must
            # resolve exactly as they do for someone typing the command by hand.
            cwd=os.getcwd(),
            env=dict(env),
            start_new_session=True,
            close_fds=True,
            # The supervisor starts with SIGTERM ignored, so a cancel that lands while
            # it is still starting up cannot kill it before it can record an exit code.
            preexec_fn=_ignore_sigterm,  # noqa: PLW1509 - only touches a signal disposition
        )


def _ignore_sigterm() -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def process_start_time(pid: int) -> str | None:
    """The start time `ps` reports for `pid`, or `None` if there is no such process."""
    return _ps_field(pid, "lstart")


def _ps_field(pid: int, field: str) -> str | None:
    try:
        out = subprocess.run(  # noqa: S603
            ["ps", "-o", f"{field}=", "-p", str(pid)],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("could not read %s of pid %s: %s", field, pid, exc)
        return None
    return out.stdout.strip() or None


def pid_alive(pid: int) -> bool:
    """`pid` exists and is not a zombie (an exited child nobody has reaped yet)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    state = _ps_field(pid, "stat")
    return state is not None and not state.startswith("Z")


def is_same_process(pid: int, start_time: str | None) -> bool:
    """`pid` is alive and is the process that was started at `start_time`."""
    if start_time is None or not pid_alive(pid):
        return False
    return process_start_time(pid) == start_time


def signal_group(pid: int, sig: signal.Signals) -> bool:
    """Send `sig` to the job's process group (the job is its session leader).

    Returns False when the group no longer exists. macOS answers EPERM for a
    group whose only member is a zombie, which also means nothing is left to stop.
    """
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        return False
    except PermissionError as exc:
        log.warning("could not signal process group %s: %s", pid, exc)
        return False
    return True
