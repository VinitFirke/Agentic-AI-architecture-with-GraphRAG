"""Hand tracking with the MediaPipe Tasks Hand Landmarker.

This is the only module that imports MediaPipe (architecture section 11.1).
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

_SWAP = {"Left": "Right", "Right": "Left"}


@dataclass(frozen=True)
class Hand:
    label: str  # "Left" or "Right"
    score: float  # handedness confidence, 0 to 1
    points: list[tuple[float, float]]  # 21 (x, y), each 0 to 1 relative to the image size


class HandTracker:
    """Finds up to `num_hands` hands in each frame (VIDEO running mode)."""

    def __init__(
        self,
        model_path: Path,
        num_hands: int,
        min_detection_confidence: float,
        min_presence_confidence: float,
        min_tracking_confidence: float,
        flip_handedness: bool,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Hand model file not found: {model_path}")
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._flip = flip_handedness

    def detect(self, bgr_image: np.ndarray, timestamp_ms: int) -> list[Hand]:
        """Return the hands in one frame. `timestamp_ms` must rise from frame to frame."""
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        hands = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness, strict=True):
            category = handedness[0]
            label = category.category_name
            if self._flip:
                label = _SWAP.get(label, label)
            points = [(lm.x, lm.y) for lm in landmarks]
            hands.append(Hand(label=label, score=category.score, points=points))
        return hands

    def close(self) -> None:
        self._landmarker.close()
