"""Text panels on the window: FPS counter, action label, status lines, history."""

import time

import cv2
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


def draw_lines(image: np.ndarray, lines: list[str], color: tuple[int, int, int]) -> None:
    """Text lines in the bottom left corner, the last line at the bottom."""
    height = image.shape[0]
    for row, line in enumerate(reversed(lines)):
        draw_text(image, line, (10, height - 12 - row * 26), color, scale=0.6)


def draw_action_label(
    image: np.ndarray, label: str, color: tuple[int, int, int], scale: float = 1.3, y: int = 45
) -> None:
    """The recognized action, large, at the top center (baseline at y)."""
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, 3
    (text_width, _), _ = cv2.getTextSize(label, font, scale, thickness)
    x = max((image.shape[1] - text_width) // 2, 0)
    draw_text(image, label, (x, y), color, scale=scale)


def draw_history(
    image: np.ndarray,
    lines: list[tuple[str, tuple[int, int, int]]],
    scale: float = 0.45,
    top: int = 110,
) -> None:
    """Small text lines in the top right corner, the first line at the top (baseline at top)."""
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, 2
    width = image.shape[1]
    for row, (line, color) in enumerate(lines):
        (text_width, text_height), _ = cv2.getTextSize(line, font, scale, thickness)
        x = max(width - text_width - 10, 0)
        draw_text(image, line, (x, top + row * (text_height + 10)), color, scale=scale)
