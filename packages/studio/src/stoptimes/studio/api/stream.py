"""`WS /api/jobs/{id}/stream?offset=<bytes>`: replay the log from `offset`, then follow.

Messages are `LogMessage`, `StateMessage`, `ProgressMessage` and `CurveMessage` (schemas.py).
A `CurveMessage` always replays the training curve from its first point, whatever `offset` is.
A `StateMessage` is sent first (unless the job has already finished) and on
every state change; once the job is
terminal and the whole log has been sent, a final `StateMessage` goes out and
the socket closes.
"""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect, status
from stoptimes.studio.api.deps import get_ws_runner
from stoptimes.studio.jobs import curve as curves
from stoptimes.studio.jobs import files
from stoptimes.studio.jobs.runner import JobNotFoundError, JobRunner
from stoptimes.studio.schemas import (
    TERMINAL_STATES,
    JobProgress,
    JobState,
    LogMessage,
    ProgressMessage,
    StateMessage,
)

router = APIRouter(tags=["jobs"])

CHUNK_BYTES = 64 * 1024
FOLLOW_INTERVAL = 0.2


async def _send_log(ws: WebSocket, runner: JobRunner, job_id: str, offset: int) -> int:
    """Send everything from `offset` to the current end of the log; return the new offset."""
    path = runner.job_dir(job_id) / files.LOG_FILENAME
    while True:
        text, next_offset = files.read_log(path, offset, CHUNK_BYTES)
        if next_offset == offset:
            return offset
        await ws.send_text(LogMessage(offset=offset, text=text).model_dump_json())
        offset = next_offset


@router.websocket("/api/jobs/{job_id}/stream")
async def stream_job(
    websocket: WebSocket,
    job_id: str,
    runner: Annotated[JobRunner, Depends(get_ws_runner)],
    offset: Annotated[int, Query(ge=0)] = 0,
) -> None:
    try:
        rec = runner.get(job_id)
    except JobNotFoundError:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="no such job")
        return
    await websocket.accept()
    try:
        if rec.state not in TERMINAL_STATES:  # a finished job gets one, final, state message
            await websocket.send_text(StateMessage(job=runner.to_job(rec)).model_dump_json())
        last_state: JobState = rec.state
        last_progress: JobProgress | None = rec.progress
        events_path = runner.job_dir(job_id) / files.EVENTS_FILENAME
        curve_offset = 0
        while True:
            rec = runner.get(job_id)
            offset = await _send_log(websocket, runner, job_id, offset)
            curve_msg, curve_offset = curves.read_new(events_path, curve_offset)
            if curve_msg is not None:
                await websocket.send_text(curve_msg.model_dump_json())
            if rec.progress is not None and rec.progress != last_progress:
                last_progress = rec.progress
                await websocket.send_text(ProgressMessage(progress=rec.progress).model_dump_json())
            if rec.state in TERMINAL_STATES:
                # The process has ended, so the log is complete: flush it, then close.
                offset = await _send_log(websocket, runner, job_id, offset)
                curve_msg, curve_offset = curves.read_new(events_path, curve_offset)
                if curve_msg is not None:
                    await websocket.send_text(curve_msg.model_dump_json())
                await websocket.send_text(StateMessage(job=runner.to_job(rec)).model_dump_json())
                await websocket.close()
                return
            if rec.state != last_state:
                last_state = rec.state
                await websocket.send_text(StateMessage(job=runner.to_job(rec)).model_dump_json())
            await asyncio.sleep(FOLLOW_INTERVAL)
    except WebSocketDisconnect:
        return
