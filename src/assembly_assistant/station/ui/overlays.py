"""Drawings on the live image. No MediaPipe import here."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:  # type hint only: keeps MediaPipe out of the UI code at runtime
    from assembly_assistant.station.hands.landmarker import Hand

# The 21 bones of the MediaPipe hand model (point index pairs).
# 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 little finger.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),  # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),  # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),  # ring finger
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # little finger and palm
)  # fmt: skip


def draw_hands(
    image: np.ndarray,
    hands: list[Hand],
    point_color: tuple[int, int, int],
    line_color: tuple[int, int, int],
    label_color: tuple[int, int, int],
) -> None:
    """Draw the skeleton and the Left/Right label of each hand onto `image` (in place)."""
    height, width = image.shape[:2]
    for hand in hands:
        pixels = [(int(x * width), int(y * height)) for x, y in hand.points]

        for start, end in HAND_CONNECTIONS:
            cv2.line(image, pixels[start], pixels[end], line_color, 2, cv2.LINE_AA)
        for point in pixels:
            cv2.circle(image, point, 4, point_color, -1, cv2.LINE_AA)

        wrist_x, wrist_y = pixels[0]
        label_pos = (max(wrist_x - 30, 0), min(wrist_y + 30, height - 5))
        draw_text(image, hand.label, label_pos, label_color)


def draw_text(
    image: np.ndarray,
    text: str,
    position: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.8,
) -> None:
    """Text with a black outline, readable on any background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, text, position, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, position, font, scale, color, 2, cv2.LINE_AA)


def draw_boxes(
    image: np.ndarray,
    boxes: list[dict],
    colors: dict[str, tuple[int, int, int]],
) -> None:
    """Detector boxes {"label", "confidence", "box": [x1, y1, x2, y2]} onto `image` (in place).
    The box coordinates are pixels of the frame that was sent (same size as `image`)."""
    for item in boxes:
        color = colors.get(item["label"], (255, 255, 255))
        x1, y1, x2, y2 = item["box"]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        text = f"{item['label'].replace('_', ' ')} {item['confidence']:.0%}"
        draw_text(image, text, (x1 + 2, max(y1 - 6, 14)), color, scale=0.45)
