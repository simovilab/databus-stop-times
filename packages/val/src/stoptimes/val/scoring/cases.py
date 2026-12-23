"""Prediction cases: which rows of a run were predictions of the same moment.

A *case* is one engine tick's prediction for one ``(trip_key, stop_id)``. Stored results carry
no tick number, and ``made_at_epoch`` cannot stand in for one: each predictor reads its own
clock (the vehicle ping, the TripUpdates header, a shared live clock), tens of seconds apart.

So ticks are recovered from order. The engine writes, tick by tick, one row per predictor in a
fixed predictor order, so within a ``(trip_key, stop_id)`` a new tick starts when the next row's
predictor does not come later in that order than the previous one.

**Input order matters**: pass results in the order the engine wrote them (what
``SqliteStorage.load_results`` and the parquet export return). Rows of different stops may be
interleaved, but rows of one stop must not be re-ordered.

Limit: if one tick's last predictor comes before the next tick's first one in that order (the
others skipped both), the two ticks read as one.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import permutations

from stoptimes.core.domain.models import ValidationResult


def _by_stop(results: Sequence[ValidationResult]) -> list[list[int]]:
    """Row indices per ``(trip_key, stop_id)``, both in order of appearance."""
    groups: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(results):
        groups.setdefault((r.trip_key, r.stop_id), []).append(i)
    return list(groups.values())


def _emission_rank(sequences: Sequence[Sequence[str]]) -> dict[str, int]:
    """Position of each predictor in the engine's per-tick order, inferred by majority.

    Each stop votes twice, with the order of first and of last appearances: a predictor
    that skipped the first tick is still in place on the last one, and vice versa.
    """
    before: Counter[tuple[str, str]] = Counter()
    seen: dict[str, None] = {}
    for seq in sequences:
        seen.update(dict.fromkeys(seq))
        first = list(dict.fromkeys(seq))
        last = list(dict.fromkeys(reversed(seq)))[::-1]
        for order in (first, last):
            before.update((a, b) for i, a in enumerate(order) for b in order[i + 1 :])
    wins = Counter(a for a, b in permutations(seen, 2) if before[a, b] > before[b, a])
    ordered = sorted(seen, key=lambda p: -wins[p])  # stable: ties keep appearance order
    return {p: i for i, p in enumerate(ordered)}


def assign_cases(results: Sequence[ValidationResult]) -> list[int]:
    """A case number for every result, aligned with *results* (see the module docstring)."""
    groups = _by_stop(results)
    rank = _emission_rank([[results[i].predictor_id for i in g] for g in groups])
    cases = [0] * len(results)
    case = -1
    for group in groups:
        previous: int | None = None
        for i in group:
            current = rank[results[i].predictor_id]
            if previous is None or current <= previous:
                case += 1
            cases[i], previous = case, current
    return cases
