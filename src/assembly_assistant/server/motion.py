"""Pixel motion check (feature 06): is something moving in the camera image? No MediaPipe.

Each frame becomes a small, blurred gray image (the caller decodes the JPEG as gray, at a
quarter of its size: cv2.IMREAD_REDUCED_GRAYSCALE_4). A frame is "moving" when enough pixels
changed compared with the frame before. Motion switches on after on_frames moving frames in a
row and off after off_ms with no moving frame.
"""

from __future__ import annotations

import cv2
import numpy as np


class MotionDetector:
    def __init__(
        self,
        width: int,
        height: int,
        blur: int,
        pixel_diff: int,
        area: float,
        on_frames: int,
        off_ms: float,
    ) -> None:
        self.size = (width, height)
        self.blur = blur
        self.pixel_diff = pixel_diff
        self.area = area
        self.on_frames = on_frames
        self.off_ms = off_ms
        self.active = False
        self.changed = 0.0  # part of the pixels that changed in the last frame (0..1)
        self._previous: np.ndarray | None = None
        self._moving_run = 0
        self._last_moving_ms: float | None = None

    def reset(self) -> None:
        """Forget the last frame (zoom change): the next frame is compared with nothing."""
        self.active = False
        self.changed = 0.0
        self._previous = None
        self._moving_run = 0
        self._last_moving_ms = None

    def _prepare(self, gray: np.ndarray) -> np.ndarray:
        if (gray.shape[1], gray.shape[0]) != self.size:
            gray = cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(gray, (self.blur, self.blur), 0)

    def update(self, gray: np.ndarray, ts_ms: float) -> bool | None:
        """Feed one gray frame. Returns True (motion on), False (off) or None (no change)."""
        gray = self._prepare(gray)
        previous, self._previous = self._previous, gray
        if previous is None:
            return None
        diff = cv2.absdiff(gray, previous)
        self.changed = float(np.count_nonzero(diff > self.pixel_diff)) / diff.size
        moving = self.changed >= self.area

        if moving:
            self._moving_run += 1
            self._last_moving_ms = ts_ms
        else:
            self._moving_run = 0

        if not self.active and self._moving_run >= self.on_frames:
            self.active = True
            return True
        if (
            self.active
            and self._last_moving_ms is not None
            and ts_ms - self._last_moving_ms >= self.off_ms
        ):
            self.active = False
            return False
        return None
