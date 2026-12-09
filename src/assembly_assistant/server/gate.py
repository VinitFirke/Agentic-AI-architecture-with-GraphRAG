"""Motion gate: decides when the VLM runs. Only NumPy, no MediaPipe."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from assembly_assistant.station.hands.types import Hand

# Wrist and the 5 fingertips (MediaPipe numbering)
MOTION_POINTS = (0, 4, 8, 12, 16, 20)


@dataclass
class FrameRecord:
    """One frame on the server: the JPEG from the laptop and the hands in it."""

    frame_id: int
    ts_ms: float  # camera time stamp
    jpeg: bytes
    hands: list[Hand]
    arrived: float  # time.perf_counter() when the frame arrived on the server
    speed: float = field(default=0.0)  # hand speed in this frame (image sizes per second)


class MotionGate:
    """Opens when a hand moves, closes when the hands are still or gone."""

    def __init__(
        self,
        open_speed: float,
        open_frames: int,
        close_speed: float,
        close_frames: int,
        pre_roll_ms: float,
        buffer_ms: float,
    ) -> None:
        self._open_speed = open_speed
        self._open_frames = open_frames
        self._close_speed = close_speed
        self._close_frames = close_frames
        self._pre_roll_ms = pre_roll_ms
        self._buffer_ms = buffer_ms

        self._buffer: deque[FrameRecord] = deque()
        self._fast = 0
        self._still = 0
        self.is_open = False
        self.before: FrameRecord | None = None  # "before" frame of the current motion

    @property
    def latest(self) -> FrameRecord | None:
        return self._buffer[-1] if self._buffer else None

    def update(self, frame: FrameRecord) -> str | None:
        """Add one frame. Returns "opened", "closed" or None."""
        previous = self.latest
        frame.speed = hand_speed(previous, frame) if previous else 0.0
        self._buffer.append(frame)
        while self._buffer and frame.ts_ms - self._buffer[0].ts_ms > self._buffer_ms:
            self._buffer.popleft()

        moving = bool(frame.hands) and frame.speed >= self._open_speed
        self._fast = self._fast + 1 if moving else 0
        still = not frame.hands or frame.speed < self._close_speed
        self._still = self._still + 1 if still else 0

        if not self.is_open and self._fast >= self._open_frames:
            self.is_open = True
            self._still = 0
            self.before = self.frame_before(frame.ts_ms)
            return "opened"
        if self.is_open and self._still >= self._close_frames:
            self.is_open = False
            self._fast = 0
            return "closed"
        return None

    def frame_before(self, ts_ms: float) -> FrameRecord:
        """The newest buffered frame at least `pre_roll_ms` older than `ts_ms` (else the oldest)."""
        target = ts_ms - self._pre_roll_ms
        for frame in reversed(self._buffer):
            if frame.ts_ms <= target:
                return frame
        return self._buffer[0]


def hand_speed(previous: FrameRecord, current: FrameRecord) -> float:
    """Fastest hand: mean speed of wrist + fingertips, matched by the Left/Right label."""
    dt_s = (current.ts_ms - previous.ts_ms) / 1000.0
    if dt_s <= 0:
        return 0.0
    old = {hand.label: hand for hand in previous.hands}
    speeds = []
    for hand in current.hands:
        before = old.get(hand.label)
        if before is None:
            continue
        a = np.asarray([before.points[i] for i in MOTION_POINTS])
        b = np.asarray([hand.points[i] for i in MOTION_POINTS])
        speeds.append(float(np.linalg.norm(b - a, axis=1).mean()) / dt_s)
    return max(speeds, default=0.0)
