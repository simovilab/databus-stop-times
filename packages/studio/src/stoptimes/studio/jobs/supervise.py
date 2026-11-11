"""Run one job command and record its exit code: `python -m … <job_dir> -- argv…`.

The API cannot `wait()` for a job it re-attached to after a restart (the job
is no longer its child), so this small parent writes `exit_code` into the job
folder when the command ends. It ignores SIGTERM itself: a cancel signals the
whole process group, the command gets the SIGTERM, and this process stays to
record how it ended. SIGKILL ends both, and leaves no `exit_code` file.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

EXIT_CODE_FILENAME = "exit_code"
USAGE_EXIT = 2


def write_exit_code(job_dir: Path, code: int) -> None:
    tmp = job_dir / f".{EXIT_CODE_FILENAME}.tmp"
    tmp.write_text(f"{code}\n", encoding="utf-8")
    os.replace(tmp, job_dir / EXIT_CODE_FILENAME)


def main(args: list[str]) -> int:
    if len(args) < 3 or args[1] != "--":
        print("usage: supervise <job_dir> -- <argv...>", file=sys.stderr)
        return USAGE_EXIT
    job_dir = Path(args[0])
    argv = args[2:]
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # usually already ignored by the spawner
    try:
        # Restore default SIGTERM handling in the child (ignored dispositions are inherited).
        child = subprocess.Popen(  # noqa: S603 - argv was built by the studio server
            argv,
            preexec_fn=lambda: signal.signal(signal.SIGTERM, signal.SIG_DFL),  # noqa: PLW1509
        )
    except OSError as exc:
        print(f"studio: could not start {argv[0]!r}: {exc}", file=sys.stderr, flush=True)
        write_exit_code(job_dir, 127)
        return 127
    code = child.wait()
    write_exit_code(job_dir, code)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
