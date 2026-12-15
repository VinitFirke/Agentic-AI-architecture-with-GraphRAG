"""Hand and object detector (features 08, 09): YOLOE, open-vocabulary YOLO from Ultralytics.

The only module that imports Ultralytics (inside ObjectDetector, so the helpers work without
it). Runs on the sampled frames of a call, as one batch. The boxes are drawn on the frames
that the VLM gets, and the object of the action is the object that a hand touches most.
Feature 09: hands have their own, lower threshold, and boxes of two prompts on the same object
(e.g. "blue toy block" and "blue toy cube") are reduced to the best one.
"""

from __future__ import annotations

import contextlib
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

HAND = "hand"


@dataclass(frozen=True)
class Detection:
    label: str  # "hand" or an object label of the VLM schema (cube, cylinder, ...)
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels of the frame

    def as_dict(self) -> dict:
        return {**asdict(self), "box": list(self.box), "confidence": round(self.confidence, 3)}


class ObjectDetector:
    def __init__(
        self,
        model_path: Path,
        hand_prompt: str,
        object_prompts: dict[str, str],
        conf: float,
        hand_conf: float,
        max_hands: int,
        same_iou: float,
        imgsz: int,
        device: str,
    ) -> None:
        """object_prompts: text prompt -> object label, e.g. {"yellow peg": "cylinder"}; more
        than one prompt can have the same label."""
        from ultralytics import YOLOE  # heavy import (torch): only where the detector runs

        self.model_name = model_path.name
        self._model = YOLOE(str(model_path))
        prompts = [hand_prompt, *object_prompts]
        # The text encoder (mobileclip2_b.ts) is looked up in, and downloaded to, the current
        # folder: use the model folder. Called once at start, before any other thread.
        with contextlib.chdir(model_path.parent):
            text_pe = self._model.get_text_pe(prompts)
        self._model.set_classes(prompts, text_pe)
        self._labels = [HAND, *object_prompts.values()]  # class index -> label
        self._conf = conf
        self._hand_conf = hand_conf
        self._max_hands = max_hands
        self._same_iou = same_iou
        self._imgsz = imgsz
        self._device = device

    def detect(self, images: list[np.ndarray]) -> tuple[list[list[Detection]], float]:
        """BGR images -> detections per image, and the time of the batch in ms."""
        start = time.perf_counter()
        results = self._model.predict(
            images,
            conf=min(self._conf, self._hand_conf),
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
        )
        detections = []
        for result in results:
            boxes = result.boxes
            items = []
            for xyxy, conf, cls in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True
            ):
                x1, y1, x2, y2 = (round(v) for v in xyxy)
                items.append(Detection(self._labels[int(cls)], float(conf), (x1, y1, x2, y2)))
            detections.append(self._select(items))
        return detections, (time.perf_counter() - start) * 1000

    def _select(self, items: list[Detection]) -> list[Detection]:
        """Threshold per class, the best max_hands hands, one box per object."""
        items = sorted(items, key=lambda det: det.confidence, reverse=True)
        hands, objects = [], []
        for det in items:
            kept = hands if det.label == HAND else objects
            if det.confidence < (self._hand_conf if det.label == HAND else self._conf):
                continue
            if any(iou(det.box, other.box) > self._same_iou for other in kept):
                continue  # the same thing again, with a lower confidence
            kept.append(det)
        return hands[: self._max_hands] + objects

    def warm_up(self) -> float:
        """One batch on a gray frame (loads the CUDA kernels). Returns the time in ms."""
        blank = np.full((480, 640, 3), 128, np.uint8)
        return self.detect([blank])[1]


def decode(jpeg: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return image if image is not None else np.full((480, 640, 3), 64, np.uint8)


def draw_detections(
    image: np.ndarray,
    detections: list[Detection],
    colors: dict[str, tuple[int, int, int]],
    thickness: int,
) -> np.ndarray:
    """A copy of `image` with a box and a short label for each detection."""
    out = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        color = colors.get(det.label, (255, 255, 255))
        x1, y1, x2, y2 = det.box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        text = det.label.replace("_", " ")
        (width, height), _ = cv2.getTextSize(text, font, 0.45, 1)
        top = max(y1 - height - 6, 0)
        cv2.rectangle(out, (x1, top), (x1 + width + 6, top + height + 6), color, -1)
        cv2.putText(out, text, (x1 + 3, top + height + 2), font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def encode(image: np.ndarray, quality: int = 90) -> bytes:
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def touched_object(per_frame: list[list[Detection]], margin: int) -> str:
    """The object of the action: in each frame, the object box with the largest overlap with
    a hand box (grown by `margin` px). The object = the label that wins in most frames; a tie
    goes to the label that won last. "unknown" if no hand touches an object in any frame.
    """
    winners = []
    for detections in reversed(per_frame):  # newest first: Counter keeps first-seen on ties
        hands = [grow(d.box, margin) for d in detections if d.label == HAND]
        best, best_area = None, 0
        for det in detections:
            if det.label == HAND:
                continue
            area = max((overlap(det.box, hand) for hand in hands), default=0)
            if area > best_area:
                best, best_area = det.label, area
        if best is not None:
            winners.append(best)
    if not winners:
        return "unknown"
    return Counter(winners).most_common(1)[0][0]


def grow(box: tuple[int, int, int, int], margin: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return x1 - margin, y1 - margin, x2 + margin, y2 + margin


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    """Area of the intersection of two boxes, in pixels."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(width, 0) * max(height, 0)


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over union of two boxes."""
    shared = overlap(a, b)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / union if union > 0 else 0.0
