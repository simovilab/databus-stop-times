"""The files in a job folder: `output.log`, `events.jsonl`, `result.json`, `config.yaml`."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from stoptimes.studio.schemas import JobProgress

log = logging.getLogger(__name__)

CONFIG_FILENAME = "config.yaml"
LOG_FILENAME = "output.log"
EVENTS_FILENAME = "events.jsonl"
RESULT_FILENAME = "result.json"

ERROR_TAIL_LINES = 20
_TAIL_BYTES = 64 * 1024
MAX_UTF8_CONTINUATION = 3


def write_config(job_dir: Path, config: dict[str, Any]) -> None:
    (job_dir / CONFIG_FILENAME).write_text(
        yaml.safe_dump(config, sort_keys=True, allow_unicode=True), encoding="utf-8"
    )


def file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _complete_utf8(data: bytes) -> bytes:
    """Drop a multi-byte character cut off at the end of `data` (it is re-read next time)."""
    for back in range(1, min(MAX_UTF8_CONTINUATION, len(data)) + 1):
        byte = data[-back]
        if byte & 0b1100_0000 == 0b1000_0000:  # continuation byte: keep looking back
            continue
        if byte & 0b1000_0000 == 0:  # ASCII: nothing cut off
            return data
        needed = 2 if byte >> 5 == 0b110 else 3 if byte >> 4 == 0b1110 else 4
        return data if back >= needed else data[:-back]
    return data


def read_log(path: Path, offset: int, limit: int) -> tuple[str, int]:
    """Up to `limit` bytes of the log from byte `offset`: `(text, next_offset)`.

    Never splits a UTF-8 character; `next_offset` is where the next read starts.
    """
    if offset < 0 or limit < 1:
        raise ValueError("offset must be >= 0 and limit >= 1")
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            data = fh.read(limit)
    except FileNotFoundError:
        return "", offset
    if len(data) == limit:
        data = _complete_utf8(data)
    return data.decode("utf-8", errors="replace"), offset + len(data)


def _tail_bytes(path: Path, size: int = _TAIL_BYTES) -> bytes:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            end = fh.tell()
            fh.seek(max(0, end - size))
            return fh.read()
    except FileNotFoundError:
        return b""


def tail_lines(path: Path, count: int = ERROR_TAIL_LINES) -> list[str]:
    text = _tail_bytes(path).decode("utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-count:]


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def read_result(job_dir: Path) -> dict[str, Any] | None:
    """`result.json` if the command wrote one, else the last log line if it is a JSON object."""
    result_path = job_dir / RESULT_FILENAME
    if result_path.exists():
        value = _json_object(result_path.read_text(encoding="utf-8", errors="replace"))
        if value is None:
            log.warning("%s is not a JSON object; ignored", result_path)
        return value
    lines = tail_lines(job_dir / LOG_FILENAME, 1)
    return _json_object(lines[-1]) if lines else None


def read_progress(events_path: Path) -> JobProgress | None:
    """The last well-formed progress event in `events.jsonl`, if any."""
    for line in reversed(_tail_bytes(events_path, 8 * 1024).decode(errors="replace").splitlines()):
        value = _json_object(line.strip())
        if value is None:
            continue
        try:
            return JobProgress.model_validate(value)
        except ValidationError:
            continue
    return None
