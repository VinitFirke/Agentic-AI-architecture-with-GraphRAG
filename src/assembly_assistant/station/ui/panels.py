"""Text panels on the window: FPS counter, action label, status lines, history, GPU bars."""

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


def draw_bar(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    fraction: float | None,
    text: str,
    color: tuple[int, int, int],
    height: int = 14,
) -> None:
    """A filled bar (fraction 0..1, None = empty and gray) with a small text line above it."""
    draw_text(image, text, (x, y - 5), (255, 255, 255), scale=0.42)
    cv2.rectangle(image, (x, y), (x + width, y + height), (40, 40, 40), -1)
    if fraction is not None:
        filled = round(width * min(max(fraction, 0.0), 1.0))
        cv2.rectangle(image, (x, y), (x + filled, y + height), color, -1)
    cv2.rectangle(image, (x, y), (x + width, y + height), (230, 230, 230), 1)


def draw_gpu_panel(
    image: np.ndarray, gpu: dict | None, width: int, stale: bool, x: int = 10, top: int = 110
) -> None:
    """Left side, below the FPS: GPU name and utilization, then 2 bars: memory of our
    processes / GPU total, and the vLLM KV-cache use."""
    if gpu is None or stale:
        draw_text(image, "GPU: no data", (x, top), (150, 150, 150), scale=0.45)
        return
    name = (gpu.get("gpu_name") or "GPU").replace("NVIDIA ", "")
    util = gpu.get("util_pct")
    util_text = "-" if util is None else f"{util}%"
    draw_text(
        image,
        f"GPU {gpu.get('gpu_index')} {name} | util {util_text}",
        (x, top),
        (255, 255, 255),
        scale=0.42,
    )
    total, ours = gpu.get("mem_total_mb"), gpu.get("ours_mb")
    mem_fraction = ours / total if total and ours is not None else None
    mem_text = (
        f"our memory {ours / 1024:.1f} / {total / 1024:.0f} GB"
        if mem_fraction is not None
        else "our memory -"
    )
    draw_bar(image, x, top + 26, width, mem_fraction, mem_text, (0, 200, 0))
    kv = gpu.get("kv_cache_pct")
    kv_text = "vLLM KV cache -" if kv is None else f"vLLM KV cache {kv:.1f}%"
    draw_bar(image, x, top + 62, width, None if kv is None else kv / 100, kv_text, (0, 200, 255))
