"""Forward-only progress for ground-truth detection.

Predictors keep seeing the global projection of every ping. Arrivals must not: that
projection can jump (a bus leaving the garage snaps onto a mid-route stop), which records
stops out of order. Here each vehicle gets a *track* matched with core's
:class:`ForwardMatcher`, and detectors see only a track that is believable:

- it starts near the beginning of the shape, or has since moved forward along it;
- pings it rejects (behind it) feed a challenger track, which takes over once it has
  proved itself, so a bad start cannot block the rest of the trip.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from stoptimes.core.domain.models import VehicleState
from stoptimes.core.features.trip_state import ForwardMatcher
from stoptimes.core.spatial.polyline import PolylinePoint

START_M = 300.0  # a track starting this close to the shape's start is believed at once
MOVED_M = 50.0  # otherwise it has to advance this far first
TAKEOVER_PINGS = 3  # pings a challenger needs to replace a believed track


@dataclass
class _Segment:
    states: list[VehicleState] = field(default_factory=list)
    lost: bool = True  # the previous ping did not match: unbounded forward window

    def extend(self, matcher: ForwardMatcher, state: VehicleState) -> bool:
        """Append *state* if it lies ahead of the segment; say whether it did."""
        last = self.states[-1] if self.states else None
        progress = matcher.match(
            None if last is None else last.progress_m,
            state.lat,
            state.lon,
            dt_s=0.0 if last is None else state.epoch - last.epoch,
            lost=self.lost,
        )
        self.lost = progress is None
        if progress is None:
            return False
        self.states.append(state.model_copy(update={"progress_m": progress}))
        return True

    @property
    def moved_m(self) -> float:
        return self.states[-1].progress_m - self.states[0].progress_m if self.states else 0.0

    @property
    def starts_near_origin(self) -> bool:
        return bool(self.states) and self.states[0].progress_m <= START_M

    @property
    def believed(self) -> bool:
        return self.starts_near_origin or self.moved_m >= MOVED_M


class ForwardTrack:
    """One vehicle's forward-only history on one trip, updated ping by ping."""

    def __init__(self, polyline: list[PolylinePoint]) -> None:
        self._matcher = ForwardMatcher(polyline)
        self._main = _Segment()
        self._challenger = _Segment()
        self._last_epoch = float("-inf")

    def update(self, history: list[VehicleState]) -> bool:
        """Take in the pings newer than the last call's.

        Returns True when the believed track was replaced, so what it recorded no longer
        constrains the order of later arrivals.
        """
        start = len(history)
        while start and history[start - 1].epoch > self._last_epoch:
            start -= 1
        replaced = False
        for state in history[start:]:
            if state.epoch > self._last_epoch:  # drops repeats of one ping
                self._last_epoch = state.epoch
                replaced = self._add(state) or replaced
        return replaced

    def states(self) -> list[VehicleState]:
        """What detectors may see: nothing until the track is believable."""
        return list(self._main.states) if self._main.believed else []

    def _add(self, state: VehicleState) -> bool:
        if self._main.extend(self._matcher, state):
            self._challenger = _Segment()
            return False
        if not self._challenger.extend(self._matcher, state):
            restarted = _Segment()
            if not restarted.extend(self._matcher, state):
                return False  # off route: says nothing about where on the route it is
            self._challenger = restarted
        return self._take_over()

    def _take_over(self) -> bool:
        challenger, was_believed = self._challenger, self._main.believed
        proven = len(challenger.states) >= TAKEOVER_PINGS and challenger.moved_m >= MOVED_M
        # A track that never advanced (a parked or passing bus) yields to a start at once.
        never_advanced = self._main.moved_m < MOVED_M
        if not (proven or (never_advanced and challenger.starts_near_origin)):
            return False
        self._main, self._challenger = challenger, _Segment()
        return was_believed


class ArrivalOrderGuard:
    """Refuses an arrival that contradicts the stop order of those already recorded."""

    def __init__(self) -> None:
        self._recorded: dict[str, list[tuple[int, float, object]]] = {}

    def accept(self, trip_key: str, track: object, *, stop_sequence: int, epoch: float) -> bool:
        recorded = self._recorded.setdefault(trip_key, [])
        if any((stop_sequence - seq) * (epoch - at) < 0 for seq, at, _ in recorded):
            return False
        recorded.append((stop_sequence, epoch, track))
        return True

    def release(self, track: object) -> None:
        """Stop constraining with what an abandoned *track* recorded."""
        for trip_key, recorded in self._recorded.items():
            self._recorded[trip_key] = [r for r in recorded if r[2] != track]
