"""Demonstrations (feature 09): example videos of the actions, recorded with the laptop keys.

The VLM gets some of them in the prompt, with their label, before the live video. Nothing is
trained. One recording = one folder data/demos/<label>/<time>/ with the plain frames (no boxes)
and clip.json. To remove a bad recording, delete its folder.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from assembly_assistant.server.sampler import Frame, sample_uniform
from assembly_assistant.server.vlm import ACTION_LABELS, Demo

CLIP_FILE = "clip.json"


@dataclass
class Clip:
    label: str
    folder: Path
    frames: list[Frame]  # every camera frame of the recording, oldest first

    @property
    def name(self) -> str:
        return f"{self.label}/{self.folder.name}"

    @property
    def duration_s(self) -> float:
        return duration_s(self.frames)


class DemoRecorder:
    """Collects the frames between two presses of a label key."""

    def __init__(self) -> None:
        self.label: str | None = None  # None = not recording
        self.frames: list[Frame] = []

    def start(self, label: str) -> None:
        self.label, self.frames = label, []

    def add(self, frame: Frame) -> None:
        self.frames.append(frame)

    def stop(self) -> tuple[str, list[Frame]]:
        label, frames = self.label or "", self.frames
        self.label, self.frames = None, []
        return label, frames


class DemoStore:
    def __init__(self, root: Path, per_label: dict[str, int]) -> None:
        """per_label: how many demonstrations of each label go into the prompt."""
        self.root = root
        self.per_label = per_label
        # Prompt-ready demonstrations: (folders, fps, window, boxes) -> demos
        self._cache: dict[tuple, list[Demo]] = {}

    def folders(self, label: str) -> list[Path]:
        """The recordings of a label, oldest first."""
        return sorted(path.parent for path in (self.root / label).glob(f"*/{CLIP_FILE}"))

    def counts(self) -> dict[str, int]:
        return {label: len(self.folders(label)) for label in ACTION_LABELS}

    def save(self, label: str, frames: list[Frame], zoom: tuple[float, ...]) -> Path:
        """Write the recording. clip.json comes last: a folder without it is not used."""
        folder = self.root / label / datetime.now().strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        for number, frame in enumerate(frames, start=1):
            (folder / f"f{number:04d}.jpg").write_bytes(frame.jpeg)
        info = {
            "label": label,
            "duration_s": round(duration_s(frames), 2),
            "zoom": list(zoom),
            "frame_ids": [frame.frame_id for frame in frames],
            "ts_ms": [frame.ts_ms for frame in frames],
        }
        (folder / CLIP_FILE).write_text(json.dumps(info) + "\n", encoding="utf-8")
        return folder

    def pick(self) -> list[Path]:
        """The recordings for the prompt: per_label of each label, spread evenly over its
        recordings, so different objects and places are in (they are recorded one after the
        other)."""
        return [
            folder
            for label, wanted in self.per_label.items()
            for folder in spread(self.folders(label), wanted)
        ]

    def prompt_demos(
        self,
        fps: float,
        window_s: float,
        draw: Callable[[list[Frame]], list[Frame]] | None = None,
    ) -> tuple[list[Demo], list[str]]:
        """Demonstrations for a call with this sampling, and their names for the log.

        draw: draws the detector boxes on the frames (the live video has boxes too).
        """
        folders = self.pick()
        key = (tuple(folders), fps, window_s, draw is not None)
        if key not in self._cache:
            demos = []
            for folder in folders:
                clip = load_clip(folder)
                frames = middle_window(clip.frames, fps, window_s)
                if draw is not None:
                    frames = draw(frames)
                demos.append(Demo(clip.label, [frame.jpeg for frame in frames]))
            self._cache = {k: v for k, v in self._cache.items() if k[0] == key[0]}
            self._cache[key] = demos
        return self._cache[key], [f"{folder.parent.name}/{folder.name}" for folder in folders]


def load_clip(folder: Path) -> Clip:
    info = json.loads((folder / CLIP_FILE).read_text(encoding="utf-8"))
    frames = [
        Frame(frame_id, ts_ms, (folder / f"f{number:04d}.jpg").read_bytes())
        for number, (frame_id, ts_ms) in enumerate(
            zip(info["frame_ids"], info["ts_ms"], strict=True), start=1
        )
    ]
    return Clip(info["label"], folder, frames)


def duration_s(frames: list[Frame]) -> float:
    return (frames[-1].ts_ms - frames[0].ts_ms) / 1000 if frames else 0.0


def middle_window(frames: list[Frame], fps: float, window_s: float) -> list[Frame]:
    """The middle window_s of a recording, sampled like the live video. The start and the end
    show the hand that comes from and goes back to the keyboard."""
    middle = (frames[0].ts_ms + frames[-1].ts_ms) / 2
    end = middle + window_s * 1000 / 2
    return sample_uniform([frame for frame in frames if frame.ts_ms <= end], fps, window_s)


def spread(items: list[Path], wanted: int) -> list[Path]:
    """`wanted` items, evenly spread from the first to the last."""
    if wanted >= len(items):
        return items
    if wanted <= 1:
        return [items[len(items) // 2]] if wanted == 1 else []
    step = (len(items) - 1) / (wanted - 1)
    return [items[round(index * step)] for index in range(wanted)]
