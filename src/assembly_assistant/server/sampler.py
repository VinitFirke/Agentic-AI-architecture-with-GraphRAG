"""Uniform, fixed-fps sampling of the newest window (feature 06)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple


class Frame(NamedTuple):
    frame_id: int
    ts_ms: float  # camera time stamp
    jpeg: bytes  # JPEG from the laptop (640x480)


def frame_count(fps: float, window_s: float) -> int:
    """fps x window, rounded to an even number of 2 or more (Qwen temporal patch = 2)."""
    count = max(round(fps * window_s), 2)
    return count + count % 2


def sample_uniform(window: Sequence[Frame], fps: float, window_s: float) -> list[Frame]:
    """frame_count(fps, window_s) frames at the times t_now - k / fps, oldest first.

    t_now is the time of the newest frame. For each target time the nearest frame in `window`
    (oldest first) is taken, with no frame used two times. Returns fewer frames only if the
    window is shorter than window_s or has too few frames; then the count is cut to an even
    number.
    """
    if not window:
        return []
    count = frame_count(fps, window_s)
    t_now = window[-1].ts_ms
    step_ms = 1000.0 / fps
    picked: list[Frame] = []
    index = len(window) - 1  # search backwards; targets come newest first
    oldest_ts = window[0].ts_ms
    for k in range(count):
        target = t_now - k * step_ms
        if index < 0 or target < oldest_ts - step_ms / 2:
            break  # the window is shorter than window_s
        # Move back while the frame before is nearer to the target.
        while index > 0 and abs(window[index - 1].ts_ms - target) <= abs(
            window[index].ts_ms - target
        ):
            index -= 1
        picked.append(window[index])
        index -= 1  # no frame used two times
    picked.reverse()
    if len(picked) % 2:
        picked = picked[1:]  # drop the oldest
    return picked
