"""Plain hand data types. No MediaPipe import, so the remote client can use them."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Hand:
    label: str  # "Left" or "Right"
    score: float  # handedness confidence, 0 to 1
    points: list[tuple[float, float]]  # 21 (x, y), each 0 to 1 relative to the image size
