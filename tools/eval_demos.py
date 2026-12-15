"""Offline test on the recorded clips (feature 09, step 2): what helps, and which threshold?

The clips that go into the prompt as demonstrations are never test clips. All other clips in
data/demos/ are played like a live video (one VLM call every --step seconds) with every
combination of: demonstrations, rotate text (old / new), boxes drawn for the VLM (off / on).
The decision rules are computed from the same answers. The label of the recording key is the
ground truth.

Run on kiserver in myenv, with vLLM running (scripts/serve_vllm.sh):
    python tools/eval_demos.py
    python tools/eval_demos.py --demo-set rotate=3 --demo-set rotate=2,pick_up=1,place=1
Result: logs/eval_demos_<time>/report.md and calls.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path

from assembly_assistant.demos.store import Clip, DemoStore, load_clip, middle_window
from assembly_assistant.perception.detector import decode, draw_detections, encode
from assembly_assistant.server import config
from assembly_assistant.server.prompts import PROMPT, PROMPT_BOXES, PROMPT_V1, PROMPT_V2_BOXES
from assembly_assistant.server.sampler import Frame, sample_uniform
from assembly_assistant.server.smoother import LabelSmoother
from assembly_assistant.server.video_action_app import make_detector
from assembly_assistant.server.vlm import ACTION_LABELS, VideoVLM, VlmCall

THRESHOLDS = (0.4, 0.5, 0.6, 0.7)
PROMPTS = {"old": (PROMPT_V1, PROMPT_V2_BOXES), "new": (PROMPT, PROMPT_BOXES)}


def parse_demo_set(text: str) -> dict[str, int]:
    """'rotate=2,place=1' -> {"rotate": 2, "place": 1}"""
    result = {}
    for part in text.split(","):
        label, _, count = part.partition("=")
        if label not in ACTION_LABELS or not count.isdigit():
            raise argparse.ArgumentTypeError(f"{part!r}: use label=count, labels {ACTION_LABELS}")
        result[label] = int(count)
    return result


def set_name(per_label: dict[str, int]) -> str:
    return ", ".join(f"{count} x {label}" for label, count in per_label.items()) or "none"


def windows(clip: Clip, fps: int, window_s: int, step_s: float) -> list[list[Frame]]:
    """The inputs of the live calls during the clip; the last one is the middle window.

    Live, the buffer already has video from before the action. Here the first frame stands in
    for it, so the calls can start at the start of the clip, also in a short clip.
    """
    first, last = clip.frames[0], clip.frames[-1].ts_ms
    step_ms = 1000 / 30
    still = [
        first._replace(frame_id=0, ts_ms=first.ts_ms - k * step_ms)
        for k in range(window_s * 30 + 1, 0, -1)
    ]
    frames = [*still, *clip.frames]
    result = []
    end = first.ts_ms + step_s * 1000
    while end <= last:
        seen = [frame for frame in frames if frame.ts_ms <= end]
        result.append(sample_uniform(seen, fps, window_s))
        end += step_s * 1000
    return [*result, middle_window(clip.frames, fps, window_s)]


def shown_label(calls: list[VlmCall], step_s: float, rule: str, threshold: float) -> str:
    """The label that the live window would show longest during the clip; none = never any."""
    smoother = LabelSmoother(
        calls=config.SMOOTH_CALLS,
        majority=config.SMOOTH_MAJORITY,
        min_confidence=config.MIN_ACTION_CONFIDENCE,
        rule=rule,
        mean_threshold=threshold,
        mean_min_calls=config.MEAN_MIN_CALLS,
    )
    smoother.motion_started(0.0, 0)
    segments = []
    for number, call in enumerate(calls, start=1):
        _, segment = smoother.add(
            call.action, call.object, call.confidence, number * step_s, number, 0, call.label_probs
        )
        segments.append(segment)
    segments.append(smoother.reset((len(calls) + 1) * step_s, 0))
    shown: Counter[str] = Counter()
    for segment in segments:
        if segment is not None:
            shown[segment.action] += segment.duration_s
    return shown.most_common(1)[0][0] if shown else "none"


def accuracy(pairs: list[tuple[str, str]]) -> str:
    right = sum(truth == answer for truth, answer in pairs)
    return f"{right} / {len(pairs)} ({right / len(pairs):.0%})" if pairs else "–"


def rotate_scores(pairs: list[tuple[str, str]]) -> str:
    """Found = rotate clips shown as rotate; false = other clips shown as rotate."""
    found = sum(answer == "rotate" for truth, answer in pairs if truth == "rotate")
    total = sum(truth == "rotate" for truth, _ in pairs)
    false = sum(answer == "rotate" for truth, answer in pairs if truth != "rotate")
    return f"{found} / {total}, {false} false"


def confusion(pairs: list[tuple[str, str]]) -> list[str]:
    answers = [*ACTION_LABELS, *sorted({a for _, a in pairs} - set(ACTION_LABELS))]
    lines = ["| recorded \\ answer | " + " | ".join(answers) + " |"]
    lines.append("| --- |" + " --- |" * len(answers))
    for truth in ACTION_LABELS:
        row = [sum(pair == (truth, answer) for pair in pairs) for answer in answers]
        cells = [f"**{n}**" if a == truth else str(n) for a, n in zip(answers, row, strict=True)]
        lines.append(f"| {truth} | " + " | ".join(cells) + " |")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos-dir", type=Path, default=config.DEMOS_DIR)
    parser.add_argument("--base-url", default=config.VLLM_BASE_URL)
    parser.add_argument("--fps", type=int, default=config.SAMPLE_FPS)
    parser.add_argument("--window", type=int, default=config.WINDOW_S)
    parser.add_argument("--step", type=float, default=0.5, help="seconds between two calls")
    parser.add_argument("--workers", type=int, default=4, help="VLM calls at the same time")
    parser.add_argument(
        "--demo-set",
        type=parse_demo_set,
        action="append",
        help="e.g. rotate=2,place=1; repeat for more sets (default: DEMOS_PER_LABEL)",
    )
    args = parser.parse_args()

    demo_sets = args.demo_set or [config.DEMOS_PER_LABEL]
    stores = {"none": DemoStore(args.demos_dir, {})}
    stores |= {set_name(per_label): DemoStore(args.demos_dir, per_label) for per_label in demo_sets}
    in_prompt = {folder for store in stores.values() for folder in store.pick()}
    folders = [f for label in ACTION_LABELS for f in stores["none"].folders(label)]
    clips = [load_clip(folder) for folder in folders if folder not in in_prompt]
    if not in_prompt or not clips:
        print(
            f"Not enough clips in {args.demos_dir}: {len(in_prompt)} for the prompt, "
            f"{len(clips)} for the test. Record more with the laptop keys 1-5.",
            file=sys.stderr,
        )
        return 1
    detector = make_detector()
    if detector is None:
        return 1

    def draw(frames: list[Frame]) -> tuple[list[Frame], bool]:
        images = [decode(frame.jpeg) for frame in frames]
        found, _ = detector.detect(images)
        boxed = [
            frame._replace(
                jpeg=encode(draw_detections(image, dets, config.BOX_COLORS, config.BOX_THICKNESS))
            )
            for frame, image, dets in zip(frames, images, found, strict=True)
        ]
        return boxed, any(found)

    inputs = [windows(clip, args.fps, args.window, args.step) for clip in clips]
    boxed_inputs = [[draw(frames) for frames in clip_windows] for clip_windows in inputs]
    vlms = {
        name: VideoVLM(
            model=config.VLM_MODEL,
            base_url=args.base_url,
            temperature=config.VLM_TEMPERATURE,
            timeout_s=config.VLM_TIMEOUT_S,
            max_tokens=config.VLM_MAX_TOKENS,
            top_logprobs=config.VLM_TOP_LOGPROBS,
            prompt=plain,
            prompt_boxes=boxes,
        )
        for name, (plain, boxes) in PROMPTS.items()
    }

    folder = config.LOG_DIR / f"eval_demos_{datetime.now():%Y%m%d-%H%M%S}"
    folder.mkdir(parents=True)
    conditions = list(product(stores, PROMPTS, (False, True)))
    results: dict[tuple, list[list[VlmCall]]] = {}
    with (
        ThreadPoolExecutor(args.workers) as pool,
        (folder / "calls.jsonl").open("w", encoding="utf-8") as log,
    ):
        for number, (demo_name, prompt_name, boxes_on) in enumerate(conditions, start=1):
            print(
                f"{number}/{len(conditions)}: demonstrations {demo_name}, rotate text "
                f"{prompt_name}, boxes for the VLM {'on' if boxes_on else 'off'}"
            )
            store, vlm = stores[demo_name], vlms[prompt_name]
            plain_demos, _ = store.prompt_demos(args.fps, args.window)
            boxed_demos, _ = store.prompt_demos(args.fps, args.window, lambda f: draw(f)[0])

            def ask(
                job: tuple[int, int],
                boxes_on: bool = boxes_on,
                vlm: VideoVLM = vlm,
                plain_demos: list = plain_demos,
                boxed_demos: list = boxed_demos,
            ) -> VlmCall:
                frames, boxes = inputs[job[0]][job[1]], False
                if boxes_on and boxed_inputs[job[0]][job[1]][1]:  # no box found: plain prompt
                    frames, boxes = boxed_inputs[job[0]][job[1]]
                demos = boxed_demos if boxes else plain_demos
                return vlm.classify_clip([f.jpeg for f in frames], args.fps, boxes, demos)

            jobs = [(c, w) for c in range(len(clips)) for w in range(len(inputs[c]))]
            answers = dict(zip(jobs, pool.map(ask, jobs), strict=True))
            results[(demo_name, prompt_name, boxes_on)] = [
                [answers[(c, w)] for w in range(len(inputs[c]))] for c in range(len(clips))
            ]
            for (c, w), call in answers.items():
                line = {
                    "demos": demo_name,
                    "rotate_text": prompt_name,
                    "boxes_for_vlm": boxes_on,
                    "clip": clips[c].name,
                    "truth": clips[c].label,
                    "window": "middle" if w == len(inputs[c]) - 1 else w,
                    **call.as_dict(),
                }
                log.write(json.dumps(line) + "\n")

    path = folder / "report.md"
    path.write_text(report(args, clips, stores, conditions, results), encoding="utf-8")
    errors = sum(
        call.action == "error" for clip in results.values() for calls in clip for call in calls
    )
    if errors:
        print(f"WARNING: {errors} calls failed, see {folder / 'calls.jsonl'}", file=sys.stderr)
    print(f"Report written: {path}")
    return 0


def report(
    args: argparse.Namespace,
    clips: list[Clip],
    stores: dict[str, DemoStore],
    conditions: list[tuple],
    results: dict[tuple, list[list[VlmCall]]],
) -> str:
    counts = Counter(clip.label for clip in clips)
    names = [f"{f.parent.name}/{f.name}" for store in stores.values() for f in store.pick()]
    out = [
        f"# Offline test on recorded clips · {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"- **Test clips**: {len(clips)} ("
        + ", ".join(f"{label} {counts[label]}" for label in ACTION_LABELS)
        + ")",
        f"- **In the prompt, not in the test**: {', '.join(sorted(set(names)))}",
        f"- **Input**: {args.fps} fps x {args.window} s, one call every {args.step} s of the clip",
        "- **Ground truth**: the key pressed for the recording",
        "- **Middle call** = one call on the middle of the clip. **Shown** = the label that the "
        "window would show longest during the clip (decision rule over all calls).",
        "- **Rotate** = rotate clips shown as rotate, and other clips shown as rotate (false).",
        "- The thresholds are compared on the same clips, so the best one looks a little better "
        "than it will be live. With few clips, differences of 1 or 2 clips mean nothing.",
        "",
        "## Comparison",
        "",
        "| Demonstrations | Rotate text | Boxes drawn | Middle call right | Shown right, majority "
        f"{config.MIN_ACTION_CONFIDENCE:.0%} | "
        + " | ".join(f"Shown right, mean {t:.0%}" for t in THRESHOLDS)
        + f" | Rotate, mean {config.MEAN_THRESHOLD:.0%} | Median latency |",
        "| --- |" + " --- |" * (6 + len(THRESHOLDS)),
    ]
    details = []
    for condition in conditions:
        demo_name, prompt_name, boxes_on = condition
        calls = results[condition]

        def shown(rule: str, threshold: float, calls: list = calls) -> list[tuple[str, str]]:
            return [
                (clip.label, shown_label(clip_calls[:-1], args.step, rule, threshold))
                for clip, clip_calls in zip(clips, calls, strict=True)
            ]

        middle = [(clip.label, c[-1].action) for clip, c in zip(clips, calls, strict=True)]
        live = shown("mean", config.MEAN_THRESHOLD)
        latency = statistics.median(call.latency_ms for c in calls for call in c)
        title = f"{demo_name} | {prompt_name} | {'on' if boxes_on else 'off'}"
        out.append(
            f"| {title} | {accuracy(middle)} | {accuracy(shown('majority', 0))} | "
            + " | ".join(accuracy(shown("mean", t)) for t in THRESHOLDS)
            + f" | {rotate_scores(live)} | {latency:.0f} ms |"
        )
        details += ["", f"### {title.replace(' | ', ' · ')}", "", *confusion(live)]
    out += ["", f"Latency: with {args.workers} calls at the same time, so not the live latency."]
    out += ["", f"## Confusion matrices (shown label, mean {config.MEAN_THRESHOLD:.0%})"]
    out += ["", "Titles: demonstrations · rotate text · boxes drawn for the VLM.", *details, ""]
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())
