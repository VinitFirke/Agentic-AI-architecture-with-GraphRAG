"""Evaluation report (features 07-09): sampled actions, their frames, confidence, frame
ablation (one frame pair dropped at a time) and the VLM call latency p50 / p99 of each action.

Built on kiserver when the laptop disconnects: logs/eval_<time>/report.md + one grid image per
sample. Written for a team meeting: procedure first, then the numbers, then the samples.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from assembly_assistant.server import config
from assembly_assistant.server.sampler import Frame
from assembly_assistant.server.smoother import ACTIONS, Segment
from assembly_assistant.server.vlm import ACTION_LABELS, Demo, VideoVLM

RED = (40, 40, 230)  # BGR
CAPTION_HEIGHT = 46


@dataclass
class Sample:
    segment: Segment
    frames: list[Frame]  # the frames of the deciding call, oldest first
    fps: int
    window_s: int
    deciding: dict  # VlmCall.as_dict() of the deciding call, plus call_id
    majority: list[dict]  # the calls that decided: call_id, action, confidence, voted
    detector: bool = False  # feature 08: YOLOE was on
    boxes: bool = False  # the frames have detector boxes, boxes prompt (BOXES_FOR_VLM)
    demos: list[Demo] = field(default_factory=list)  # feature 09: demonstrations in the prompt


def build_report(
    folder: Path,
    samples: dict[str, list[Sample]],
    counts: dict[str, int],
    segments: list[Segment],
    calls: list[dict],
    info: dict,
    vlm: VideoVLM | None,
    progress: Callable[[str], None] = print,
) -> Path:
    """Run the frame ablation (if vlm is given), draw the grids, write report.md."""
    folder.mkdir(parents=True, exist_ok=True)
    ordered = [
        sample
        for label in ACTIONS
        for sample in sorted(samples.get(label, []), key=lambda s: s.segment.start)
    ]
    results = []
    for number, sample in enumerate(ordered, start=1):
        ablation = None
        if vlm is not None and config.ABLATION_ENABLED:
            progress(f"Report: frame ablation, sample {number}/{len(ordered)}")
            ablation = ablate(vlm, sample)
        image = f"s{number:02d}_{sample.segment.action}_grid.jpg"
        grid_image(sample, ablation, folder / image)
        results.append((number, sample, ablation, image))
    path = folder / "report.md"
    path.write_text(markdown(results, counts, segments, calls, info), encoding="utf-8")
    return path


# --- Frame ablation ---------------------------------------------------------------------------


def ablate(vlm: VideoVLM, sample: Sample) -> dict:
    """Drop one frame pair at a time and ask again with the same fps and the same prompt.

    Qwen merges 2 frames into one time step, so a pair is the smallest unit. The clip without
    the pair is 2 frames shorter, and the frames after the gap move earlier in time. Each answer
    gives the probability of the sample's label. The drop is measured against a re-run of the
    full clip under the same conditions (baseline).
    """
    label = sample.segment.action
    jpegs = [frame.jpeg for frame in sample.frames]
    baseline = vlm.classify_clip(jpegs, sample.fps, sample.boxes, sample.demos)
    base = label_prob(baseline.as_dict(), label)
    pairs = []
    for pair in range(len(jpegs) // 2):
        kept = jpegs[: 2 * pair] + jpegs[2 * pair + 2 :]
        call = vlm.classify_clip(kept, sample.fps, sample.boxes, sample.demos)
        prob = label_prob(call.as_dict(), label)
        drop = None if prob is None or base is None else round(base - prob, 4)
        frames = (2 * pair + 1, 2 * pair + 2)
        pairs.append({"frames": frames, "prob": prob, "drop": drop, "answer": call.action})
    ranked = sorted(
        (p for p in pairs if p["drop"] is not None and p["drop"] > 0),
        key=lambda p: p["drop"],
        reverse=True,
    )
    marked = [p["frames"] for p in ranked[: config.ABLATION_MARK_TOP]]
    return {
        "baseline": base,
        "baseline_answer": baseline.action,
        "pairs": pairs,
        "marked": marked,
        "errors": sum(p["prob"] is None for p in pairs) + (base is None),
    }


def label_prob(call: dict, label: str) -> float | None:
    """Probability of `label` in one answer; None if the call failed."""
    if call["action"] == "error" or call.get("label_probs") is None:
        return None
    return call["label_probs"].get(label, 0.0)


# --- Grid image -------------------------------------------------------------------------------


def grid_image(sample: Sample, ablation: dict | None, path: Path) -> None:
    """All frames of the deciding call, oldest top left. Caption: number, time, pair drop."""
    columns = config.REPORT_COLUMNS
    width = config.REPORT_TILE_WIDTH
    newest_ts = sample.frames[-1].ts_ms
    tiles = []
    for index, frame in enumerate(sample.frames):
        image = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            image = np.full((480, 640, 3), 64, np.uint8)
        height = round(width * image.shape[0] / image.shape[1])
        tile = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        number = index + 1
        pair = (number + 1) // 2
        pair_frames = (2 * pair - 1, 2 * pair)
        marked = ablation is not None and pair_frames in ablation["marked"]
        if marked:
            cv2.rectangle(tile, (0, 0), (width - 1, height - 1), RED, 6)
        caption = np.full((CAPTION_HEIGHT, width, 3), 255, np.uint8)
        offset_s = (frame.ts_ms - newest_ts) / 1000
        line1 = f"#{number}  {offset_s:+.2f} s  (frame {frame.frame_id})"
        cv2.putText(caption, line1, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        if ablation is not None:
            drop = ablation["pairs"][pair - 1]["drop"]
            line2 = f"pair {pair}: drop {pct_points(drop)}"
            color = RED if marked else (80, 80, 80)
            cv2.putText(caption, line2, (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        tiles.append(np.vstack([tile, caption]))
    tile_h, tile_w = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / columns)
    gap = 6
    canvas = np.full(
        (rows * tile_h + (rows + 1) * gap, columns * tile_w + (columns + 1) * gap, 3), 220, np.uint8
    )
    for index, tile in enumerate(tiles):
        row, col = divmod(index, columns)
        y = gap + row * (tile_h + gap)
        x = gap + col * (tile_w + gap)
        canvas[y : y + tile_h, x : x + tile_w] = tile
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])


# --- Markdown ---------------------------------------------------------------------------------


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


def pct_points(value: float | None) -> str:
    """A confidence drop in percentage points; negative = the confidence went up."""
    return "–" if value is None else f"{value * 100:.0f} pts"


def plural(count: int, word: str) -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


def label_text(action: str) -> str:
    return action.replace("_", " ").upper()


def clock(stamp: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(stamp))


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100): the smallest value with at least q % of the
    values at or below it. With few values, p99 is the largest value."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(math.ceil(q / 100 * len(ordered)), 1)
    return ordered[rank - 1]


def seconds(ms: float | None) -> str:
    return "–" if ms is None else f"{ms / 1000:.2f} s"


def millis(ms: float | None) -> str:
    return "–" if ms is None else f"{ms:.0f} ms"


def action_calls(segment: Segment, calls: list[dict]) -> list[dict]:
    """The live calls of an action: answered from the decision start (motion on or the last
    label change) to the end of the action."""
    since = segment.start - segment.time_to_decision_s
    return [
        c
        for c in calls
        if not c["stale"] and c.get("t") is not None and since <= c["t"] <= segment.end
    ]


def markdown(
    results: list[tuple[int, Sample, dict | None, str]],
    counts: dict[str, int],
    segments: list[Segment],
    calls: list[dict],
    info: dict,
) -> str:
    mean_rule = config.DECISION_RULE == "mean"
    threshold = config.MEAN_THRESHOLD if mean_rule else config.MIN_ACTION_CONFIDENCE
    started, ended = info["started"], info["ended"]
    sampling = sorted({(c["sample_fps"], c["window_s"]) for c in calls})
    sampling_text = ", ".join(f"{fps} fps × {w} s" for fps, w in sampling) or "no calls"
    shown_total = sum(counts.values())
    out: list[str] = []
    add = out.append

    day = time.strftime("%Y-%m-%d %H:%M", time.localtime(started))
    add(f"# Action recognition evaluation · {day}")
    add("")
    add(
        f"> Baseline **{info['model']}** (off the shelf, no fine-tuning) on a live D435 session. "
        f"**{plural(len(results), 'action')}** sampled at random from the "
        f"**{plural(shown_total, 'action')}** shown on the screen. Each sample shows the "
        "frames the model saw, its confidence and which frames the decision depended on."
    )
    add("")
    add("## 1. Run facts")
    add("")
    add("| Item | Value |")
    add("| --- | --- |")
    add(f"| Session | {clock(started)} → {clock(ended)} ({(ended - started) / 60:.1f} min) |")
    add(f"| Model | {info['model']} (vLLM {info.get('vllm_version')}) |")
    add(
        f"| Prompt | {info['prompt_version']} (plain frames), "
        f"{info.get('prompt_version_boxes', '–')} (frames with boxes) |"
    )
    with_detector = sum(1 for c in calls if c.get("detector"))
    add(
        f"| Detector | {info.get('detector_model', '–')} (YOLOE): on for {with_detector} of "
        f"{len(calls)} calls, something found in {sum(1 for c in calls if c.get('found'))}. "
        "The object comes from the detector; the boxes are "
        f"{'' if config.BOXES_FOR_VLM else 'not '}drawn on the frames of the VLM |"
    )
    with_demos = sum(1 for c in calls if c.get("demos"))
    add(
        f"| Demonstrations | recorded example videos in the prompt for {with_demos} of "
        f"{len(calls)} calls (no fine-tuning) |"
    )
    add(f"| Code | git {info['git']} |")
    add(f"| VLM input | {sampling_text} (frames per call = fps × window) |")
    if mean_rule:
        rule_text = (
            f"mean probability of each label over the last {config.SMOOTH_CALLS} calls (at least "
            f"{config.MEAN_MIN_CALLS}); the best label is shown from {pct(threshold)}"
        )
    else:
        rule_text = (
            f"majority of the last {config.SMOOTH_CALLS} voting calls; action answers below "
            f"{pct(threshold)} do not vote; `none` always votes"
        )
    add(f"| Label rule | {rule_text} |")
    add(
        f"| Sampling | stratified reservoir sampling, {config.SAMPLES_PER_LABEL} per label, "
        f"seed `{info['seed']}` |"
    )
    ablation_text = (
        f"on: one frame pair dropped at a time, top {config.ABLATION_MARK_TOP} pairs marked"
        if config.ABLATION_ENABLED
        else "off"
    )
    add(f"| Frame ablation | {ablation_text} |")
    add(f"| Log | `{info['log']}` (this session: from `connect` to `disconnect`) |")
    add("")

    add("## 2. How to read this report")
    add("")
    add(
        "- **Action** = a label that was shown on the screen from its start to its end "
        "(for example PUSH for 1.6 s). Only shown actions can be sampled; PAUSE is not an action."
    )
    add(
        "- **Sample** = an action chosen at random (section 5). The screen showed "
        "`SAMPLED for report` when it was chosen."
    )
    add(
        "- **Grid image** = the frames of the **deciding call**: the call whose answer made the "
        "label appear on the screen. Oldest frame top left, newest (= *now*) bottom right; the "
        "time is relative to the newest frame. The frames are exactly as the model saw "
        "them (with detector boxes only if `BOXES_FOR_VLM` was on)."
    )
    add(
        "- **Confidence** = the model's probability of the label (first token of the label, "
        "after the JSON rule, so only the 5 labels compete)."
    )
    add(
        "- **Red frames** = the frame pairs whose removal lowered the confidence most "
        "(frame ablation, section 3). The decision depended on these frames."
    )
    add(
        "- **To judge a sample**: look at the grid. If the hands do not do the shown action "
        "(for example they only hover), the sample is a **false positive**."
    )
    add(
        "- **Latency p50 / p99** of a sample = over the VLM calls of that action, from the "
        "decision start (motion on or the last label change) to its end. With few calls, p99 is "
        "the slowest call."
    )
    add("")

    add("## 3. Procedure")
    add("")
    add("```mermaid")
    add("flowchart LR")
    add('    CAM["D435<br/>30 fps"] --> MOT["Motion check<br/>(pixel difference)"]')
    add('    MOT -->|"motion on"| DET["YOLOE: object name<br/>(detector on)"]')
    add('    DET --> VLM["VLM call<br/>fps × window frames<br/>as one video"]')
    add('    DEM["Recorded<br/>demonstrations"] --> VLM')
    if mean_rule:
        add(f'    VLM --> MEAN["Mean label probabilities<br/>of {config.SMOOTH_CALLS} calls"]')
        add(f'    MEAN --> TH{{"best label<br/>≥ {pct(threshold)}?"}}')
        add('    TH -->|"no"| STAY["Label stays"]')
        add('    TH -->|"yes"| ACT["Action shown<br/>on screen"]')
    else:
        add(f'    VLM --> TH{{"action answer<br/>≥ {pct(threshold)}?"}}')
        add('    TH -->|"no: ignored"| LOG["JSONL log"]')
        add(f'    TH -->|"yes, or none"| MAJ["Majority of {config.SMOOTH_CALLS}"]')
        add('    MAJ --> ACT["Action shown<br/>on screen"]')
    add(f'    ACT --> RES["Stratified reservoir<br/>{config.SAMPLES_PER_LABEL} per label"]')
    add('    RES --> ABL["Frame ablation<br/>one pair dropped per call"]')
    add('    ABL --> REP["This report"]')
    add("```")
    add("")
    add(
        "**Frame ablation.** The model gets all frames as one video and gives one confidence for "
        "the whole video, not per frame. To see which frames mattered, the clip of each sample is "
        "sent again: once complete (baseline, same conditions), then once per frame pair with "
        "that pair **dropped** (Qwen merges 2 frames into one time step, so a pair is the "
        "smallest unit). The **drop** = baseline confidence − confidence without the pair. A "
        "large drop means the decision depended on these frames. Note: without a pair the clip "
        "is 2 frames shorter at the same fps, so the frames after the gap move earlier in time; "
        "a small negative drop is noise."
    )
    add("")

    add("## 4. Results at a glance")
    add("")
    add("### Actions shown per label")
    add("")
    add(
        "| Label | Actions shown (N) | Sampled (n) | Chance per action (n / N) | Mean confidence "
        "| Mean duration | Mean time to decision |"
    )
    add("| --- | --- | --- | --- | --- | --- | --- |")
    sampled_per_label = {}
    for _, sample, _, _ in results:
        sampled_per_label[sample.segment.action] = (
            sampled_per_label.get(sample.segment.action, 0) + 1
        )
    for label in ACTIONS:
        group = [s for s in segments if s.action == label]
        n_shown = counts.get(label, 0)
        n_sampled = sampled_per_label.get(label, 0)
        chance = f"{n_sampled / n_shown:.0%}" if n_shown else "–"
        conf = mean([s.confidence for s in group])
        duration = mean([s.duration_s for s in group])
        decision = mean([s.time_to_decision_s for s in group])
        add(
            f"| {label_text(label)} | {n_shown} | {n_sampled} | {chance} | {pct(conf)} | "
            f"{'–' if duration is None else f'{duration:.1f} s'} | "
            f"{'–' if decision is None else f'{decision:.1f} s'} |"
        )
    add("")
    add("### VLM answers (every call)")
    add("")
    ignored_text = "Ignored" if mean_rule else f"Ignored (below {pct(threshold)})"
    add(f"| Answer | Calls | Voted | {ignored_text} | Mean confidence |")
    add("| --- | --- | --- | --- | --- |")
    live = [c for c in calls if not c["stale"]]
    for answer in [*ACTION_LABELS, "unknown", "error"]:
        group = [c for c in live if c["action"] == answer]
        if not group and answer in ("unknown", "error"):
            continue
        voted = sum(c["voted"] for c in group)
        ignored = len(group) - voted if answer in ACTIONS else 0
        conf = mean([c["confidence"] for c in group if c["confidence"] is not None])
        add(f"| {answer} | {len(group)} | {voted} | {ignored} | {pct(conf)} |")
    if calls:
        add("")
        add(
            f"{len(calls)} calls in total ({len(calls) - len(live)} were not used: a long "
            "pause or a zoom change came before their answer)."
        )
        add("")
        add("### Latency (every call)")
        add("")
        add("| Calls | n | VLM call p50 | VLM call p99 | YOLOE batch p50 | YOLOE batch p99 |")
        add("| --- | --- | --- | --- | --- | --- |")
        groups = [
            ("all", calls),
            ("detector on", [c for c in calls if c.get("detector")]),
            ("detector off", [c for c in calls if not c.get("detector")]),
        ]
        for name, group in groups:
            if not group:
                continue
            vlm_ms = [c["latency_ms"] for c in group]
            det_ms = [c["detect_ms"] for c in group if c.get("detect_ms") is not None]
            add(
                f"| {name} | {len(group)} | {seconds(percentile(vlm_ms, 50))} | "
                f"{seconds(percentile(vlm_ms, 99))} | {millis(percentile(det_ms, 50))} | "
                f"{millis(percentile(det_ms, 99))} |"
            )
    add("")

    add("## 5. Sampling method")
    add("")
    add(
        "**Stratified reservoir sampling.** The actions are split into strata by the **shown "
        "label**, because the question is: *of the shown PUSH, how many are really a push?* "
        "(false positives, i.e. precision per label). In each stratum, reservoir sampling "
        "(Vitter 1985, Algorithm R) keeps a simple random sample of fixed size while the session "
        "runs: the first "
        f"{plural(config.SAMPLES_PER_LABEL, 'action')} of a label are kept; the n-th action "
        "replaces a "
        f"random kept one with probability {config.SAMPLES_PER_LABEL} / n. At the end, every "
        "action of a label had the same chance n / N to be in the sample, long or short. "
        f"Seed `{info['seed']}` (set `SAMPLE_SEED` in `server/config.py` to redraw the same "
        "sample from the same actions)."
    )
    add("")

    add("## 6. Samples")
    add("")
    if not results:
        add("No action was shown in this session, so there is nothing to sample.")
        add("")
    current_label = None
    for number, sample, ablation, image in results:
        seg = sample.segment
        if seg.action != current_label:
            current_label = seg.action
            n_label = sampled_per_label.get(current_label, 0)
            add(f"### {label_text(current_label)} ({n_label} of {counts.get(current_label, 0)})")
            add("")
        add(
            f"#### Sample {number} · {label_text(seg.action)} · {seg.object} · "
            f"{pct(sample.deciding.get('confidence'))}"
        )
        add("")
        own = action_calls(seg, calls)
        own_ms = [c["latency_ms"] for c in own]
        add(
            "| Started | Shown for | Frames per call | Detector | Calls to decision "
            "| Time to decision | VLM call latency p50 / p99 |"
        )
        add("| --- | --- | --- | --- | --- | --- | --- |")
        add(
            f"| {clock(seg.start)} | {seg.duration_s:.1f} s | {len(sample.frames)} "
            f"({sample.fps} fps × {sample.window_s} s) | {'on' if sample.detector else 'off'} | "
            f"{seg.calls_to_decision} | "
            f"{seg.time_to_decision_s:.1f} s ({seg.frames_to_decision} camera frames) | "
            f"{seconds(percentile(own_ms, 50))} / {seconds(percentile(own_ms, 99))} "
            f"({plural(len(own_ms), 'call')}) |"
        )
        add("")
        add(f"![Sample {number}: frames of the deciding call]({image})")
        add("")
        probs = sample.deciding.get("label_probs") or {}
        if probs:
            ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
            text = " · ".join(f"{label} {pct(p)}" for label, p in ranked)
            add(f"Label probabilities of the deciding call #{sample.deciding['call_id']}: {text}")
            add("")
        add("| Calls that decided | Label | Confidence | Voted |")
        add("| --- | --- | --- | --- |")
        for call in sample.majority:
            tag = " (deciding)" if call["call_id"] == sample.deciding["call_id"] else ""
            voted = "yes" if call["voted"] else "no"
            add(
                f"| #{call['call_id']}{tag} | {call['action']} | {pct(call['confidence'])} "
                f"| {voted} |"
            )
        add("")
        if ablation is not None:
            add(
                f"Frame ablation: baseline (full clip, asked again) = "
                f"{pct(ablation['baseline'])} {seg.action} (answer: {ablation['baseline_answer']})."
            )
            add("")
            header = " | ".join(f"{a}–{b}" for a, b in (p["frames"] for p in ablation["pairs"]))
            add(f"| Frames dropped | {header} |")
            add("| --- |" + " --- |" * len(ablation["pairs"]))
            marked = set(ablation["marked"])

            def bold(text: str, pair: dict, marked: set = marked) -> str:
                return f"**{text}**" if pair["frames"] in marked else text

            probs_row = " | ".join(bold(pct(p["prob"]), p) for p in ablation["pairs"])
            drops_row = " | ".join(bold(pct_points(p["drop"]), p) for p in ablation["pairs"])
            answers_row = " | ".join(p["answer"] for p in ablation["pairs"])
            add(f"| {seg.action} confidence | {probs_row} |")
            add(f"| drop | {drops_row} |")
            add(f"| answer | {answers_row} |")
            add("")
            if ablation["marked"]:
                names = " and ".join(f"{a}–{b}" for a, b in ablation["marked"])
                add(f"**Frames that mattered most: {names}** (red border in the grid).")
            else:
                add("**No frame pair lowered the confidence**: no single pair decided.")
            if ablation["errors"]:
                add(f"({ablation['errors']} ablation calls failed.)")
            add("")

    add("## Appendix: settings of this run")
    add("")
    add("| Setting | Value |")
    add("| --- | --- |")
    for name, value in info["config"].items():
        add(f"| `{name}` | `{value}` |")
    add("")
    return "\n".join(out)
