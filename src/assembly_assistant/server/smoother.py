"""Stable label for the window (features 06, 07): majority of the last calls, finished actions.

The shown label changes only when `majority` or more of the last `calls` voting results agree.
Without a majority the label stays. `none` shows as PAUSE. An action answer below
`min_confidence` does not vote (feature 07); a `none` answer always votes. A shown action that
ends gives a Segment for the history and the report.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field

PAUSE = "pause"
ACTIONS = ("pick_up", "place", "push", "rotate")


@dataclass
class Display:
    action: str  # one of ACTIONS, or PAUSE
    object: str | None = None
    confidence: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Segment:
    action: str
    object: str
    confidence: float  # mean of the shown confidence values during the segment
    start: float  # time.time() when the action was first shown
    end: float  # time.time() when it was no longer shown
    deciding_call_id: int  # the call whose answer made the label appear
    majority_call_ids: list[int] = field(default_factory=list)  # voting calls with this label
    calls_to_decision: int = 0  # calls since motion on / last label change, deciding call too
    time_to_decision_s: float = 0.0  # from motion on / last label change to the label shown
    frames_to_decision: int = 0  # camera frames received in that time

    @property
    def duration_s(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        return {**asdict(self), "duration_s": round(self.duration_s, 2)}


class LabelSmoother:
    def __init__(self, calls: int, majority: int, min_confidence: float) -> None:
        self.majority = majority
        self.min_confidence = min_confidence
        self._recent: deque[tuple[str, str, float, int]] = deque(maxlen=calls)
        self.display = Display(PAUSE)
        self._open: Segment | None = None  # the action shown now (end not known yet)
        self._open_objects: list[str] = []
        self._open_confidences: list[float] = []
        # Since motion on or the last label change: calls, time and newest frame id
        self._calls_since = 0
        self._since_time = 0.0
        self._since_frame = 0

    @property
    def open_segment(self) -> Segment | None:
        """The action shown now (its end is set when it closes), or None."""
        return self._open

    def votes(self, action: str, confidence: float | None) -> bool:
        if action == "none":
            return True
        if action not in ACTIONS:
            return False  # error, unknown
        if self.min_confidence <= 0:
            return True
        return confidence is not None and confidence >= self.min_confidence

    def add(
        self,
        action: str,
        obj: str,
        confidence: float | None,
        now: float,
        call_id: int,
        frame_id: int,
    ) -> tuple[bool, Segment | None]:
        """Add one call result. Returns (voted, the finished action if the shown one ended).

        frame_id: the newest camera frame received now (for frames_to_decision).
        """
        self._calls_since += 1
        if not self.votes(action, confidence):
            return False, None
        self._recent.append((action, obj, confidence or 0.0, call_id))
        counts = Counter(result[0] for result in self._recent)
        label, count = counts.most_common(1)[0]
        if count < self.majority:
            return True, None  # no majority: the label stays

        if label == "none":
            if self.display.action != PAUSE:
                self._mark_change(now, frame_id)
            self.display = Display(PAUSE)
            return True, self._close(now)

        agreeing = [result for result in self._recent if result[0] == label]
        obj = Counter(result[1] for result in agreeing).most_common(1)[0][0]
        conf = round(sum(result[2] for result in agreeing) / len(agreeing), 3)
        self.display = Display(label, obj, conf)

        segment = None
        if self._open is None or self._open.action != label:
            segment = self._close(now)
            self._open = Segment(
                action=label,
                object=obj,
                confidence=conf,
                start=now,
                end=now,
                deciding_call_id=call_id,
                majority_call_ids=[result[3] for result in agreeing],
                calls_to_decision=self._calls_since,
                time_to_decision_s=round(now - self._since_time, 3),
                frames_to_decision=max(frame_id - self._since_frame, 0),
            )
            self._open_objects, self._open_confidences = [], []
            self._mark_change(now, frame_id)
        self._open_objects.append(obj)
        self._open_confidences.append(conf)
        return True, segment

    def reset(self, now: float, frame_id: int) -> Segment | None:
        """Motion started or stopped: forget the last calls, show PAUSE, close the shown action."""
        self._recent.clear()
        self.display = Display(PAUSE)
        self._mark_change(now, frame_id)
        return self._close(now)

    def _mark_change(self, now: float, frame_id: int) -> None:
        self._calls_since = 0
        self._since_time = now
        self._since_frame = frame_id

    def _close(self, now: float) -> Segment | None:
        if self._open is None:
            return None
        segment = self._open
        segment.end = now
        segment.object = Counter(self._open_objects).most_common(1)[0][0]
        conf = sum(self._open_confidences) / len(self._open_confidences)
        segment.confidence = round(conf, 3)
        self._open = None
        return segment
