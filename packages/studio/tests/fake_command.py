"""A stand-in for a CLI command, used by the studio tests instead of real replays.

    python fake_command.py <json options>

Options: lines (int), sleep (float, seconds between lines), exit (int),
result (dict -> result.json in $STOPTIMES_JOB_DIR), last_json (dict printed last),
events (bool -> progress lines to $STOPTIMES_JOB_EVENTS), ignore_term (bool),
stderr (str printed to stderr).
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path


def main() -> int:
    opts = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    if opts.get("ignore_term"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    events = os.environ.get("STOPTIMES_JOB_EVENTS")
    total = int(opts.get("lines", 3))
    for i in range(total):
        print(f"line {i}", flush=True)
        if opts.get("events") and events:
            with open(events, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"stage": "work", "done": i + 1, "total": total}) + "\n")
        time.sleep(float(opts.get("sleep", 0)))
    if opts.get("stderr"):
        print(opts["stderr"], file=sys.stderr, flush=True)
    if "result" in opts:
        result_path = Path(os.environ["STOPTIMES_JOB_DIR"]) / "result.json"
        result_path.write_text(json.dumps(opts["result"]), encoding="utf-8")
    if "last_json" in opts:
        print(json.dumps(opts["last_json"]), flush=True)
    return int(opts.get("exit", 0))


if __name__ == "__main__":
    sys.exit(main())
