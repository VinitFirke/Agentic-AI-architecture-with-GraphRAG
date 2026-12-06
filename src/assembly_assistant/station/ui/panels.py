"""Text panels on the window: FPS counter."""

import time

import numpy as np

from assembly_assistant.station.ui.overlays import draw_text


class FpsCounter:
    """Frames per second of the main loop, smoothed so the number does not jump."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self._smoothing = smoothing
        self._last: float | None = None
        self._fps = 0.0

    def tick(self) -> float:
        """Call once per shown frame. Returns the current FPS value."""
        now = time.perf_counter()
        if self._last is not None:
            elapsed = now - self._last
            if elapsed > 0:
                current = 1.0 / elapsed
                if self._fps == 0.0:
                    self._fps = current
                else:
                    self._fps = self._smoothing * self._fps + (1 - self._smoothing) * current
        self._last = now
        return self._fps


def draw_fps(image: np.ndarray, fps: float, color: tuple[int, int, int]) -> None:
    draw_text(image, f"FPS: {fps:4.1f}", (10, 30), color)
