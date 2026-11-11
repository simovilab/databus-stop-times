"""Promote and rollback as `stoptimes models …` subprocesses (docs/UI_DESIGN.md §2 rule 1).

Running the real CLI makes the result match the CLI by construction. The argv is built
here from validated fields only (no shell); `CLI_PREFIX` is the job runner's own prefix.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stoptimes.studio.jobs.registry import CLI_PREFIX

CLI_TIMEOUT_S = 120.0
MAX_MESSAGE_CHARS = 2000
ERROR_MARK = "✗ "
WARNING_MARK = "! "


class CliError(RuntimeError):
    """The CLI failed; `status_code` is the HTTP status the API answers with."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class CliOutcome:
    stdout: str
    stderr: str

    def json(self) -> dict[str, Any]:
        """The `--json` object: the last non-empty stdout line."""
        lines = [line for line in self.stdout.splitlines() if line.strip()]
        try:
            value = json.loads(lines[-1]) if lines else None
        except json.JSONDecodeError:
            value = None
        if not isinstance(value, dict):
            raise CliError(502, "the CLI did not print the expected JSON result")
        return value

    def warning(self) -> str | None:
        """The CLI's yellow `! …` lines, without the mark, or None."""
        lines = [
            line.strip()[len(WARNING_MARK) :]
            for line in self.stderr.splitlines()
            if line.strip().startswith(WARNING_MARK)
        ]
        return "\n".join(lines) or None


def promote_argv(
    artifact_id: str, pin: str, source: str, registry: Path, sources: Path
) -> list[str]:
    return [
        *CLI_PREFIX,
        "models",
        "promote",
        artifact_id,
        "--as",
        pin,
        "--source",
        source,
        "--registry",
        str(registry),
        "--sources-dir",
        str(sources),
        "--json",
    ]


def rollback_argv(pin: str, source: str, registry: Path, sources: Path) -> list[str]:
    return [
        *CLI_PREFIX,
        "models",
        "rollback",
        "--as",
        pin,
        "--source",
        source,
        "--registry",
        str(registry),
        "--sources-dir",
        str(sources),
        "--json",
    ]


def error_message(stderr: str) -> str:
    """The CLI's `✗ …` line without the mark, else its whole stderr (truncated)."""
    for line in reversed(stderr.splitlines()):
        if line.strip().startswith(ERROR_MARK):
            return line.strip()[len(ERROR_MARK) :]
    text = stderr.strip() or "the CLI failed without a message"
    return text[-MAX_MESSAGE_CHARS:]


def _status_for(message: str) -> int:
    return 404 if "not found" in message else 409


async def run_cli(argv: list[str], timeout: float = CLI_TIMEOUT_S) -> CliOutcome:
    """Run `argv` from the API's working directory; raise `CliError` on failure or timeout."""
    env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb"}
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        stdin=asyncio.subprocess.DEVNULL,
        cwd=os.getcwd(),
        env=env,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise CliError(504, f"the CLI did not finish within {timeout:.0f} s") from None
    outcome = CliOutcome(out.decode(errors="replace"), err.decode(errors="replace"))
    if proc.returncode != 0:
        message = error_message(outcome.stderr)
        raise CliError(_status_for(message), message)
    return outcome
