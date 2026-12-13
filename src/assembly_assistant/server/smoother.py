"""Stable label for the window (feature 06): majority of the last calls, and finished actions.

The shown label changes only when `majority` or more of the last `calls` results agree.
Without a majority the label stays. `none` shows as PAUSE. A shown action that ends gives a
Segment for the history.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass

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

    @property
    def duration_s(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        return {**asdict(self), "duration_s": round(self.duration_s, 2)}


class LabelSmoother:
    def __init__(self, calls: int, majority: int) -> None:
        self.majority = majority
        self._recent: deque[tuple[str, str, float]] = deque(maxlen=calls)
        self.display = Display(PAUSE)
        # The action that is shown now, with the objects and confidences seen while it is shown
        self._open_action: str | None = None
        self._open_start = 0.0
        self._open_objects: list[str] = []
        self._open_confidences: list[float] = []

    def add(self, action: str, obj: str, confidence: float | None, now: float) -> Segment | None:
        """Add one call result. Returns the finished action, if the shown action ended.

        Results that are not a label (error, unknown) are ignored.
        """
        if action not in ACTIONS and action != "none":
            return None
        self._recent.append((action, obj, confidence if confidence is not None else 0.0))
        counts = Counter(result[0] for result in self._recent)
        label, count = counts.most_common(1)[0]
        if count < self.majority:
            return None  # no majority: the label stays

        if label == "none":
            self.display = Display(PAUSE)
            return self._close(now)

        agreeing = [result for result in self._recent if result[0] == label]
        obj = Counter(result[1] for result in agreeing).most_common(1)[0][0]
        conf = round(sum(result[2] for result in agreeing) / len(agreeing), 3)
        self.display = Display(label, obj, conf)

        segment = None
        if self._open_action is not None and self._open_action != label:
            segment = self._close(now)
        if self._open_action is None:
            self._open_action, self._open_start = label, now
            self._open_objects, self._open_confidences = [], []
        self._open_objects.append(obj)
        self._open_confidences.append(conf)
        return segment

    def reset(self, now: float) -> Segment | None:
        """Motion stopped: forget the last calls, show PAUSE, close the shown action."""
        self._recent.clear()
        self.display = Display(PAUSE)
        return self._close(now)

    def _close(self, now: float) -> Segment | None:
        if self._open_action is None:
            return None
        obj = Counter(self._open_objects).most_common(1)[0][0]
        conf = sum(self._open_confidences) / len(self._open_confidences)
        segment = Segment(self._open_action, obj, round(conf, 3), self._open_start, now)
        self._open_action = None
        return segment
