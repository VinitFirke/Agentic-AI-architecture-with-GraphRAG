"""Digital zoom (feature 09): the part of the camera image that is shown and sent.

The D435 has no optical zoom. The camera runs at a higher resolution than the sent image, so
the first zoom steps add real detail.
"""

from __future__ import annotations

import cv2
import numpy as np


class Zoom:
    def __init__(self, width: int, height: int, step: float, max_level: float) -> None:
        """width, height: size of the output image. Level 1 = the largest crop of its shape."""
        self.width = width
        self.height = height
        self.step = step
        self.max_level = max_level
        self.level = 1.0
        self.center = (0.5, 0.5)  # in the camera image, 0..1
        self._crop = (0, 0, width, height)  # x, y, width, height in camera pixels
        self._size = (width, height)  # of the last camera image

    def state(self) -> tuple[float, float, float]:
        """Goes with every frame: the server sees a zoom change by it."""
        return round(self.level, 3), round(self.center[0], 4), round(self.center[1], 4)

    def zoom_in(self) -> None:
        self.level = min(self.level * self.step, self.max_level)

    def zoom_out(self) -> None:
        self.level = max(self.level / self.step, 1.0)

    def center_on(self, x: int, y: int) -> None:
        """x, y: a point of the output image (mouse click)."""
        left, top, crop_w, crop_h = self._crop
        self.center = (
            (left + x / self.width * crop_w) / self._size[0],
            (top + y / self.height * crop_h) / self._size[1],
        )

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Crop and scale to width x height. Moves the center so the crop stays in the image."""
        full_h, full_w = image.shape[:2]
        scale = min(full_w / self.width, full_h / self.height) / self.level
        crop_w, crop_h = round(self.width * scale), round(self.height * scale)
        left = min(max(round(self.center[0] * full_w - crop_w / 2), 0), full_w - crop_w)
        top = min(max(round(self.center[1] * full_h - crop_h / 2), 0), full_h - crop_h)
        self._crop, self._size = (left, top, crop_w, crop_h), (full_w, full_h)
        self.center = ((left + crop_w / 2) / full_w, (top + crop_h / 2) / full_h)
        crop = image[top : top + crop_h, left : left + crop_w]
        shrink = crop_w > self.width
        return cv2.resize(
            crop,
            (self.width, self.height),
            interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR,
        )
