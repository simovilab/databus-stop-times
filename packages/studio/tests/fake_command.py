"""A stand-in for a CLI command, used by the studio tests instead of real replays.

    python fake_command.py <json options>

Options: lines (int), sleep (float, seconds between lines), exit (int),
result (dict -> result.json in $STOPTIMES_JOB_DIR), last_json (dict printed last),
events (bool -> progress lines to $STOPTIMES_JOB_EVENTS),
curve (int -> that many training-curve events, one point each, then a final one),
ignore_term (bool),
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
    for r in range(1, int(opts.get("curve", 0)) + 1):
        curve = {
            "metric": "mae",
            "unit": "seconds",
            "n_estimators": 20,
            "points": [[r, 10.0 / r, 12.0 / r]],
        }
        if r == int(opts["curve"]):
            curve.update(final=True, best_round=max(1, r - 1), stopped_early=True, n_rounds=r)
        with open(events, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"stage": "fit", "done": r, "total": 20, "curve": curve}) + "\n")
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
