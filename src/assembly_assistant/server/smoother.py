"""Stable label for the window (features 06, 07, 09) from the last calls, finished actions.

Rule "mean" (feature 09): the mean probability of each label over the last `calls` results; the
best label is shown if its mean reaches `mean_threshold`. Uncertain answers count with their
probability instead of being thrown away.
Rule "majority" (features 06-08): `majority` or more of the last `calls` voting results agree; an
action answer below `min_confidence` does not vote, a `none` answer always votes.
If no label is reached, the label stays. `none` shows as PAUSE. A pause in the motion that is
shorter than `keep_ms` keeps the votes. A shown action that ends gives a Segment for the history
and the report.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from typing import NamedTuple

PAUSE = "pause"
ACTIONS = ("pick_up", "place", "push", "rotate")
RULES = ("mean", "majority")


@dataclass
class Display:
    action: str  # one of ACTIONS, or PAUSE
    object: str | None = None
    confidence: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class Vote(NamedTuple):
    action: str
    object: str
    confidence: float
    call_id: int
    probs: dict[str, float]  # probability of each label


@dataclass
class Segment:
    action: str
    object: str
    confidence: float  # mean of the shown confidence values during the segment
    start: float  # time.time() when the action was first shown
    end: float  # time.time() when it was no longer shown
    deciding_call_id: int  # the call whose answer made the label appear
    majority_call_ids: list[int] = field(default_factory=list)  # the calls that decided
    calls_to_decision: int = 0  # calls since motion on / last label change, deciding call too
    time_to_decision_s: float = 0.0  # from motion on / last label change to the label shown
    frames_to_decision: int = 0  # camera frames received in that time

    @property
    def duration_s(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        return {**asdict(self), "duration_s": round(self.duration_s, 2)}


class LabelSmoother:
    def __init__(
        self,
        calls: int,
        majority: int,
        min_confidence: float,
        rule: str = "majority",
        mean_threshold: float = 0.5,
        mean_min_calls: int = 2,
        keep_ms: float = 0.0,
    ) -> None:
        if rule not in RULES:
            raise ValueError(f"unknown decision rule {rule!r}, use one of {RULES}")
        self.rule = rule
        self.majority = majority
        self.min_confidence = min_confidence
        self.mean_threshold = mean_threshold
        self.mean_min_calls = mean_min_calls
        self.keep_ms = keep_ms
        self.epoch = 0  # +1 each time the votes are cleared: a call from before is stale
        self._recent: deque[Vote] = deque(maxlen=calls)
        self._paused_at: float | None = 0.0  # time of the last motion stop; None = motion on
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

    def votes(self, action: str, confidence: float | None, probs: dict | None) -> bool:
        if action != "none" and action not in ACTIONS:
            return False  # error, unknown
        if self.rule == "mean":
            return bool(probs)
        if action == "none" or self.min_confidence <= 0:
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
        probs: dict[str, float] | None = None,
    ) -> tuple[bool, Segment | None]:
        """Add one call result. Returns (voted, the finished action if the shown one ended).

        frame_id: the newest camera frame received now (for frames_to_decision).
        probs: probability of each label (needed by the rule "mean").
        A call that ends in a pause votes, but the window stays at PAUSE until motion starts.
        """
        self._calls_since += 1
        if not self.votes(action, confidence, probs):
            return False, None
        self._recent.append(Vote(action, obj, confidence or 0.0, call_id, probs or {}))
        if self._paused_at is not None:
            return True, None
        decision = self._decide()
        if decision is None:
            return True, None  # nothing reached: the label stays
        label, conf, deciders = decision

        if label == "none":
            if self.display.action != PAUSE:
                self._mark_change(now, frame_id)
            self.display = Display(PAUSE)
            return True, self._close(now)

        # The object comes from the deciding calls that gave this label themselves, if any
        agreeing = [vote for vote in deciders if vote.action == label] or deciders
        obj = Counter(vote.object for vote in agreeing).most_common(1)[0][0]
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
                majority_call_ids=[vote.call_id for vote in deciders],
                calls_to_decision=self._calls_since,
                time_to_decision_s=round(now - self._since_time, 3),
                frames_to_decision=max(frame_id - self._since_frame, 0),
            )
            self._open_objects, self._open_confidences = [], []
            self._mark_change(now, frame_id)
        self._open_objects.append(obj)
        self._open_confidences.append(conf)
        return True, segment

    def _decide(self) -> tuple[str, float, list[Vote]] | None:
        """(label, confidence, the calls that decided), or None if no label is reached."""
        if self.rule == "mean":
            if len(self._recent) < self.mean_min_calls:
                return None
            means = {
                label: sum(vote.probs.get(label, 0.0) for vote in self._recent) / len(self._recent)
                for label in (*ACTIONS, "none")
            }
            label = max(means, key=means.get)
            if means[label] < self.mean_threshold:
                return None
            return label, round(means[label], 3), list(self._recent)

        label, count = Counter(vote.action for vote in self._recent).most_common(1)[0]
        if count < self.majority:
            return None
        agreeing = [vote for vote in self._recent if vote.action == label]
        conf = round(sum(vote.confidence for vote in agreeing) / len(agreeing), 3)
        return label, conf, agreeing

    def motion_started(self, now: float, frame_id: int) -> None:
        """Show labels again. The votes from before a pause of keep_ms or more are cleared."""
        if self._paused_at is not None and (now - self._paused_at) * 1000 >= self.keep_ms:
            self._clear()
        self._paused_at = None
        self._mark_change(now, frame_id)

    def motion_stopped(self, now: float, frame_id: int) -> Segment | None:
        """Show PAUSE and close the shown action. The votes stay until motion_started()."""
        self._paused_at = now
        self.display = Display(PAUSE)
        self._mark_change(now, frame_id)
        return self._close(now)

    def reset(self, now: float, frame_id: int) -> Segment | None:
        """Zoom change or disconnect: like motion_stopped(), and the votes are cleared now."""
        self._clear()
        return self.motion_stopped(now, frame_id)

    def _clear(self) -> None:
        self._recent.clear()
        self.epoch += 1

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
