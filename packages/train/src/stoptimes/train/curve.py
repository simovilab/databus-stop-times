"""The training curve: loss per boosting round, streamed to Studio and kept with the artifact.

`CurveRecorder` is an XGBoost callback.  After every round it keeps the train (and, when there
is one, validation) MAE.  While a Studio job runs (`STOPTIMES_JOB_EVENTS` set) it appends
throttled progress events; whatever the environment, `finish` returns the whole curve, which the
trainer writes next to the model as ``training_curve.json``.

Event line (one JSON object per line in the job's events file)::

    {"stage": "fit", "done": 120, "total": 3000,
     "curve": {"metric": "mae", "unit": "seconds", "n_estimators": 3000,
               "points": [[119, 301.2, 322.8], [120, 300.9, 322.7]]}}

``points`` holds only the rounds since the previous event: ``[round, train, val]`` with rounds
counted from 1 and ``val`` null when no validation days were held out.  The last event also
carries ``"final": true``, ``"best_round"``, ``"stopped_early"`` and ``"n_rounds"``.

Plain CLI runs print nothing extra: without the environment variable `emit` does nothing.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from stoptimes.core.jobevents import emit
from xgboost.callback import TrainingCallback

__all__ = ["CURVE_FILENAME", "CurveRecorder", "read_curve", "write_curve"]

CURVE_FILENAME = "training_curve.json"
CURVE_VERSION = 1
METRIC = "mae"
UNIT = "seconds"
EMIT_INTERVAL_S = 0.5
_DECIMALS = 4
MAX_POINTS_PER_EVENT = 100


def _value(x: float) -> float | None:
    return None if x != x else round(float(x), _DECIMALS)  # NaN -> null


class CurveRecorder(TrainingCallback):
    """Collect the per-round `mae` of the train set and (when present) the validation set."""

    def __init__(
        self,
        n_estimators: int,
        *,
        has_val: bool,
        objective: str = "reg:absoluteerror",
        interval_s: float = EMIT_INTERVAL_S,
        sink: Callable[..., None] = emit,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        self.n_estimators = int(n_estimators)
        self.has_val = has_val
        self.objective = objective
        self._interval = interval_s
        self._sink = sink
        self._clock = clock
        self._train: list[float | None] = []
        self._val: list[float | None] = []
        self._sent = 0
        self._last_emit: float | None = None

    def after_iteration(self, model: Any, epoch: int, evals_log: dict) -> bool:
        names = list(evals_log)
        if not names:
            return False
        train = evals_log[names[0]][METRIC][-1]
        self._train.append(_value(train))
        if self.has_val and len(names) > 1:
            self._val.append(_value(evals_log[names[-1]][METRIC][-1]))
        else:
            self._val.append(None)
        now = self._clock()
        if self._last_emit is None or now - self._last_emit >= self._interval:
            self._flush(now)
        return False

    def _points(self, start: int, stop: int) -> list[list[float | int | None]]:
        return [[i + 1, self._train[i], self._val[i]] for i in range(start, stop)]

    def _header(self) -> dict[str, Any]:
        return {"metric": METRIC, "unit": UNIT, "n_estimators": self.n_estimators}

    def _flush(self, now: float, extra: dict[str, Any] | None = None) -> None:
        n = len(self._train)
        while True:  # chunks keep one line well under the 8 KiB tail Studio reads for progress
            stop = min(n, self._sent + MAX_POINTS_PER_EVENT)
            last = stop == n
            curve = {**self._header(), "points": self._points(self._sent, stop)}
            if last and extra:
                curve.update(extra)
            self._sink("fit", stop, self.n_estimators, curve=curve)
            self._sent = stop
            if last:
                break
        self._last_emit = now

    def finish(self, best_iteration: int | None, *, early_stopping: bool) -> dict[str, Any]:
        """Send the closing event and return the curve for `training_curve.json`.

        *best_iteration* is XGBoost's 0-based best round (None without a validation set)."""
        n = len(self._train)
        best_round = None if best_iteration is None or not self.has_val else int(best_iteration) + 1
        stopped = bool(early_stopping and self.has_val and 0 < n < self.n_estimators)
        final = {"final": True, "best_round": best_round, "stopped_early": stopped, "n_rounds": n}
        self._flush(self._clock(), final)
        return {
            "version": CURVE_VERSION,
            **self._header(),
            "objective": self.objective,
            "rounds": list(range(1, n + 1)),
            "train": list(self._train),
            "val": list(self._val) if self.has_val else None,
            "best_round": best_round,
            "best_iteration": None if best_round is None else best_round - 1,
            "stopped_early": stopped,
            "n_rounds": n,
        }


def write_curve(directory: Path, curve: dict[str, Any]) -> None:
    (Path(directory) / CURVE_FILENAME).write_text(
        json.dumps(curve, separators=(",", ":")), encoding="utf-8"
    )


def read_curve(directory: Path) -> dict[str, Any] | None:
    """The persisted curve in an artifact directory, or None (absent or unreadable)."""
    try:
        value = json.loads((Path(directory) / CURVE_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None
