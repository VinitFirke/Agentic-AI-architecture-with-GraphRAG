"""Video action server (features 06-09): Qwen3.5-9B on vLLM sees the newest seconds as one video.

Feature 07: finished actions are sampled (stratified reservoir); when the laptop disconnects,
an evaluation report with frames and frame ablation is written to logs/eval_<time>/.
Feature 08: YOLOE finds hands and objects in the sampled frames first (laptop key d: on/off);
the object comes from the detector and the laptop shows the boxes. With BOXES_FOR_VLM the boxes
are also drawn on the frames of the VLM, which then names only the action. A GPU message
(memory, KV cache, utilization) goes to the laptop every second.
Feature 09: the laptop keys 1-5 record labelled demonstrations (data/demos/); some of them go
into the prompt before the live video (key e: on/off). A zoom change on the laptop clears the
frames and the votes.

Run with:  python -m assembly_assistant.server.video_action_app
First start vLLM (scripts/serve_vllm.sh) in its own terminal.
The laptop connects with  python -m assembly_assistant.station.video_client  through the tunnel.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from assembly_assistant.demos.store import DemoRecorder, DemoStore, duration_s
from assembly_assistant.evaluation.report import Sample, build_report
from assembly_assistant.evaluation.reservoir import Offer, StratifiedReservoir
from assembly_assistant.perception.detector import (
    Detection,
    ObjectDetector,
    decode,
    draw_detections,
    encode,
    touched_object,
)
from assembly_assistant.perception.gpu_monitor import GpuMonitor
from assembly_assistant.server import config
from assembly_assistant.server.latency_log import LatencyLog
from assembly_assistant.server.motion import MotionDetector
from assembly_assistant.server.sampler import Frame, frame_count, sample_uniform
from assembly_assistant.server.smoother import LabelSmoother, Segment
from assembly_assistant.server.vlm import ACTION_LABELS, Demo, VideoVLM, VlmCall
from assembly_assistant.wire import unpack_frame

LOG_PREFIX = "video_actions"


@dataclass
class Sampling:
    """fps and window of the VLM input, detector and demonstrations on/off. Keys f, w, d, e on
    the laptop; kept on reconnect."""

    sample_fps: int
    window_s: int
    detector: bool
    demos: bool


@dataclass
class CallInput:
    """What the VLM gets in one call, and what the detector found."""

    frames: list[Frame]  # with boxes drawn if `boxes`
    boxes: bool  # needs BOXES_FOR_VLM and a box in at least one frame; else the plain prompt
    demos: list[Demo]
    demo_names: list[str]
    detections: list[list[Detection]] | None  # per frame; None = detector off
    detect_ms: float | None  # YOLOE batch
    detector_ms: float | None  # decode + YOLOE, and draw + encode if BOXES_FOR_VLM


@dataclass
class RecentCall:
    """A call that can still become the deciding call or a majority call of an action."""

    call_id: int
    given: CallInput
    fps: int
    window_s: int
    call: VlmCall
    voted: bool


class Session:
    """One connected laptop: two tasks (receive frames + motion check, VLM worker)."""

    def __init__(
        self,
        ws: ServerConnection,
        vlm: VideoVLM,
        detector: ObjectDetector,
        gpu: GpuMonitor,
        log: LatencyLog,
        sampling: Sampling,
        demos: DemoStore,
        run_info: dict,
    ) -> None:
        self.ws = ws
        self.vlm = vlm
        self.detector = detector
        self.gpu = gpu
        self.log = log
        self.sampling = sampling
        self.demos = demos
        self.recorder = DemoRecorder()
        self.zoom: tuple[float, ...] | None = None  # of the last frame
        self.run_info = run_info  # model, versions, git: for the report
        self.motion = MotionDetector(
            width=config.MOTION_WIDTH,
            height=config.MOTION_HEIGHT,
            blur=config.MOTION_BLUR,
            pixel_diff=config.MOTION_PIXEL_DIFF,
            area=config.MOTION_AREA,
            on_frames=config.MOTION_ON_FRAMES,
            off_ms=config.MOTION_OFF_MS,
        )
        self.smoother = LabelSmoother(
            calls=config.SMOOTH_CALLS,
            majority=config.SMOOTH_MAJORITY,
            min_confidence=config.MIN_ACTION_CONFIDENCE,
            rule=config.DECISION_RULE,
            mean_threshold=config.MEAN_THRESHOLD,
            mean_min_calls=config.MEAN_MIN_CALLS,
            keep_ms=config.VOTES_KEEP_MS,
        )
        # Feature 07: sampling for the report
        self.reservoir: StratifiedReservoir[Sample] = StratifiedReservoir(
            config.SAMPLES_PER_LABEL, config.SAMPLE_SEED
        )
        # The last SMOOTH_CALLS voting calls: the deciding call and the majority are among them
        self.recent_calls: deque[RecentCall] = deque(maxlen=config.SMOOTH_CALLS)
        self.open_sample: Sample | None = None  # frames and calls of the action shown now
        self.call_rows: list[dict] = []  # one row per call, for the report summary
        self.segments: list[Segment] = []
        self.started = time.time()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.report_dir = config.LOG_DIR / f"eval_{stamp}"
        self.last_frame_id = 0
        self.buffer: deque[Frame] = deque()
        self.motion_on = asyncio.Event()
        self.new_frame = asyncio.Event()
        self.send_lock = asyncio.Lock()
        self.last_called_id = -1  # newest frame_id of the last call
        self.last_ts_ms = -1.0
        self.frames_in = 0
        self.bad_frames = 0

    async def run(self) -> None:
        await self.send_state()
        await self.send_display(None)
        tasks = [
            asyncio.create_task(self.receive()),
            asyncio.create_task(self.vlm_worker()),
            asyncio.create_task(self.gpu_worker()),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(exc, ConnectionClosed):
                    raise exc
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.finish_segment(self.smoother.reset(time.time(), self.last_frame_id))
            self.start_report()

    async def send(self, message: dict) -> None:
        async with self.send_lock:
            await self.ws.send(json.dumps(message))

    async def send_state(self) -> None:
        await self.send(
            {
                "type": "state",
                "sample_fps": self.sampling.sample_fps,
                "window_s": self.sampling.window_s,
                "detector": self.sampling.detector,
                "detector_model": self.detector.model_name,
                "model": self.vlm.model,
                "report_dir": project_path(self.report_dir),
                "demos": self.sampling.demos,
                "demos_used": len(self.demos.pick()),
                "demo_counts": self.demos.counts(),
            }
        )

    async def send_display(self, segment: Segment | None) -> None:
        display = self.smoother.display
        await self.send(
            {
                "type": "display",
                **display.as_dict(),
                "motion": self.motion.active,
                "segment": segment.as_dict() if segment is not None else None,
            }
        )

    async def receive(self) -> None:
        async for message in self.ws:
            if isinstance(message, str):
                await self.handle_text(message)
                continue
            frame_id, ts_ms, zoom, jpeg = unpack_frame(message)
            if ts_ms <= self.last_ts_ms:
                continue
            if zoom != self.zoom:
                await self.on_zoom(zoom, frame_id)
            self.last_ts_ms = ts_ms
            self.last_frame_id = frame_id
            self.frames_in += 1
            frame = Frame(frame_id, ts_ms, jpeg)
            self.buffer.append(frame)
            if self.recorder.label is not None:
                self.recorder.add(frame)
                if duration_s(self.recorder.frames) >= config.DEMO_MAX_S:
                    await self.stop_recording()
            while self.buffer and self.buffer[0].ts_ms < ts_ms - config.BUFFER_MS:
                self.buffer.popleft()
            self.new_frame.set()

            # 640x480 JPEG -> 160x120 gray in one step (about 1 ms)
            gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            if gray is None:
                self.bad_frames += 1
                continue
            change = self.motion.update(gray, ts_ms)
            if change is True:
                await self.on_motion_start(frame_id)
            elif change is False:
                await self.on_motion_stop(frame_id)

    async def on_zoom(self, zoom: tuple[float, ...], frame_id: int) -> None:
        """Feature 09: the picture jumps, so old frames and votes must not mix with new ones."""
        first, self.zoom = self.zoom is None, zoom
        if first:
            return
        self.log.write("zoom", frame_id=frame_id, zoom=zoom)
        self.buffer.clear()
        self.motion.reset()
        self.motion_on.clear()
        segment = self.smoother.reset(time.time(), frame_id)
        offer = self.finish_segment(segment)
        if self.recorder.label is not None:
            label, frames = self.recorder.stop()
            await self.send_demo("discarded", label, duration_s(frames), "the zoom changed")
        await self.send_display(segment)
        await self.send_sample(segment, offer)

    async def on_motion_start(self, frame_id: int) -> None:
        self.log.write("motion_on", frame_id=frame_id, changed=round(self.motion.changed, 4))
        self.motion_on.set()
        # Starts "time to decision"; nothing is shown at motion on, so nothing ends here.
        self.smoother.motion_started(time.time(), frame_id)
        await self.send_display(None)

    async def on_motion_stop(self, frame_id: int) -> None:
        self.motion_on.clear()
        self.log.write("motion_off", frame_id=frame_id)
        segment = self.smoother.motion_stopped(time.time(), frame_id)
        offer = self.finish_segment(segment)
        await self.send_display(segment)
        await self.send_sample(segment, offer)

    async def send_demo(self, event: str, label: str, seconds: float, reason: str = "") -> None:
        self.log.write(
            "demo", event=event, label=label, duration_s=round(seconds, 2), reason=reason
        )
        print(f"Demonstration {label}: {event} ({seconds:.1f} s) {reason}".rstrip())
        await self.send(
            {
                "type": "demo",
                "event": event,
                "label": label,
                "duration_s": round(seconds, 2),
                "reason": reason,
            }
        )

    async def toggle_recording(self, label: str) -> None:
        """Keys 1-5: the first press starts, the next press (of any of them) stops."""
        if self.recorder.label is not None:
            await self.stop_recording()
        elif label in ACTION_LABELS:
            self.recorder.start(label)
            await self.send_demo("recording", label, 0.0)

    async def stop_recording(self) -> None:
        label, frames = self.recorder.stop()
        seconds = duration_s(frames)
        if seconds < config.DEMO_MIN_S:
            await self.send_demo(
                "discarded", label, seconds, f"shorter than {config.DEMO_MIN_S:.0f} s"
            )
            return
        try:
            await asyncio.to_thread(self.demos.save, label, frames, self.zoom or ())
        except OSError as err:
            await self.send_demo("discarded", label, seconds, f"cannot write: {err}")
            return
        await self.send_demo("saved", label, seconds)
        await self.send_state()  # new number of recordings

    async def handle_text(self, message: str) -> None:
        """{"type": "set", "sample_fps": 8}, or "window_s", "detector", "demos";
        {"type": "demo", "label": "rotate"}: start / stop a recording."""
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            return
        if data.get("type") == "demo":
            await self.toggle_recording(str(data.get("label")))
            return
        if data.get("type") != "set":
            return
        if data.get("sample_fps") in config.FPS_CHOICES:
            self.sampling.sample_fps = data["sample_fps"]
        elif data.get("window_s") in config.WINDOW_CHOICES:
            self.sampling.window_s = data["window_s"]
        elif isinstance(data.get("detector"), bool):
            self.sampling.detector = data["detector"]
        elif isinstance(data.get("demos"), bool):
            self.sampling.demos = data["demos"]
        else:
            return
        self.log.write(
            "set",
            sample_fps=self.sampling.sample_fps,
            window_s=self.sampling.window_s,
            detector=self.sampling.detector,
            demos=self.sampling.demos,
        )
        print(
            f"Sampling: {self.sampling.sample_fps} fps x {self.sampling.window_s} s, "
            f"detector {'on' if self.sampling.detector else 'off'}, "
            f"demonstrations {'on' if self.sampling.demos else 'off'}"
        )
        await self.send_state()

    async def vlm_worker(self) -> None:
        """While motion is on: calls back-to-back, each with the newest window."""
        while True:
            await self.motion_on.wait()
            await self.new_frame.wait()
            self.new_frame.clear()
            if not self.motion_on.is_set() or not self.buffer:
                continue
            if self.buffer[-1].frame_id == self.last_called_id:
                continue  # no new frame since the last call
            fps, window_s = self.sampling.sample_fps, self.sampling.window_s
            frames = sample_uniform(self.buffer, fps, window_s)
            if len(frames) < frame_count(fps, window_s):
                continue  # less than window_s of video since the connect
            self.last_called_id = frames[-1].frame_id
            await self.run_call(frames, fps, window_s)

    async def gpu_worker(self) -> None:
        """GPU panel on the laptop: one "gpu" message every GPU_STATS_S."""
        while True:
            stats = await asyncio.to_thread(self.gpu.read)
            await self.send({"type": "gpu", **stats})
            await asyncio.sleep(config.GPU_STATS_S)

    def detect_and_draw(
        self, frames: list[Frame]
    ) -> tuple[list[Frame], list[list[Detection]], float, float]:
        """YOLOE on some frames. With BOXES_FOR_VLM the boxes are drawn on the frames.

        Returns (frames for the VLM, detections per frame, YOLOE batch ms, whole step ms).
        """
        start = time.perf_counter()
        images = [decode(frame.jpeg) for frame in frames]
        detections, detect_ms = self.detector.detect(images)
        if not config.BOXES_FOR_VLM:
            return frames, detections, detect_ms, (time.perf_counter() - start) * 1000
        boxed = [
            Frame(
                frame.frame_id,
                frame.ts_ms,
                encode(draw_detections(image, dets, config.BOX_COLORS, config.BOX_THICKNESS)),
            )
            for frame, image, dets in zip(frames, images, detections, strict=True)
        ]
        return boxed, detections, detect_ms, (time.perf_counter() - start) * 1000

    def prepare_call(
        self, frames: list[Frame], fps: int, window_s: int, detector_on: bool, demos_on: bool
    ) -> CallInput:
        """Detector, and the frames and demonstrations as the VLM gets them."""
        detections, detect_ms, detector_ms, boxes = None, None, None, False
        if detector_on:
            boxed, detections, detect_ms, detector_ms = self.detect_and_draw(frames)
            boxes = config.BOXES_FOR_VLM and any(detections)
            if boxes:  # else the plain prompt: it does not speak of boxes
                frames = boxed
        demos: list[Demo] = []
        names: list[str] = []
        if demos_on:
            draw = (lambda items: self.detect_and_draw(items)[0]) if boxes else None
            try:
                demos, names = self.demos.prompt_demos(fps, window_s, draw)
            except (OSError, ValueError, KeyError) as err:  # e.g. a frame file was deleted
                print(f"Demonstrations not used: {type(err).__name__}: {err}", file=sys.stderr)
        return CallInput(frames, boxes, demos, names, detections, detect_ms, detector_ms)

    async def run_call(self, frames: list[Frame], fps: int, window_s: int) -> None:
        epoch, zoom = self.smoother.epoch, self.zoom
        call_id = self.log.calls + 1
        detector_on = self.sampling.detector
        given = await asyncio.to_thread(
            self.prepare_call, frames, fps, window_s, detector_on, self.sampling.demos
        )
        frames, detections, detect_ms = given.frames, given.detections, given.detect_ms
        call = await asyncio.to_thread(
            self.vlm.classify_clip,
            [frame.jpeg for frame in frames],
            fps,
            given.boxes,
            given.demos,
        )
        object_source = "vlm"
        if detections is not None and call.action != "error":
            touched = touched_object(detections, config.DETECTOR_TOUCH_MARGIN)
            if touched != "unknown" or given.boxes:  # the boxes prompt does not ask the object
                call.object, object_source = touched, "detector"
        # The votes were cleared (long pause, zoom) after the call started: it does not count.
        stale = epoch != self.smoother.epoch
        voted, segment, offer = False, None, None
        if not stale:
            voted, segment = self.smoother.add(
                call.action,
                call.object,
                call.confidence,
                time.time(),
                call_id=call_id,
                frame_id=self.last_frame_id,
                probs=call.label_probs,
            )
            if voted:  # same calls as the smoother's last SMOOTH_CALLS votes
                self.recent_calls.append(RecentCall(call_id, given, fps, window_s, call, voted))
            offer = self.finish_segment(segment)  # the action that ended, before a new one opens
            opened = self.smoother.open_segment
            if opened is not None and opened.deciding_call_id == call_id:
                self.open_sample = self.make_sample(opened)
        self.call_rows.append(
            {
                "call_id": call_id,
                "action": call.action,
                "confidence": call.confidence,
                "voted": voted,
                "stale": stale,
                "latency_ms": call.latency_ms,
                "sample_fps": fps,
                "window_s": window_s,
                "t": time.time(),  # answer time: for the latency of each sampled action
                "detector": detector_on,
                "found": any(detections or []),
                "demos": len(given.demos),
                "detect_ms": detect_ms,
            }
        )

        display = self.smoother.display
        self.log.write(
            "call",
            call_id=call_id,
            sample_fps=fps,
            window_s=window_s,
            num_frames=len(frames),
            frame_ids=[frame.frame_id for frame in frames],
            span_ms=round(frames[-1].ts_ms - frames[0].ts_ms, 1),
            stale=stale,
            voted=voted,
            shown=display.action,
            detector=detector_on,
            detect_ms=round(detect_ms, 2) if detect_ms is not None else None,
            detector_step_ms=(
                round(given.detector_ms, 2) if given.detector_ms is not None else None
            ),
            boxes=given.boxes,  # False: plain prompt
            object_source=object_source,
            demos=given.demo_names,
            detections=(
                [[det.as_dict() for det in dets] for dets in detections]
                if detections is not None
                else None
            ),
            **call.as_dict(),
        )
        if call.action == "error":
            print(f"VLM error: {call.error}", file=sys.stderr)

        await self.send(
            {
                "type": "call",
                "call_id": call_id,
                "action": call.action,
                "object": call.object,
                "confidence": call.confidence,
                "latency_ms": round(call.latency_ms, 1),
                "num_frames": len(frames),
                "voted": voted,
                "detector": detector_on,
                "detect_ms": round(detect_ms, 1) if detect_ms is not None else None,
                "demos": len(given.demos),
                # for the laptop window (frame size = client size); not after a zoom change
                "boxes": newest_boxes(detections) if zoom == self.zoom else None,
            }
        )
        if not stale:
            await self.send_display(segment)
            await self.send_sample(segment, offer)

    def make_sample(self, segment: Segment) -> Sample:
        """Frames of the deciding call and the majority calls of the action that just opened."""
        by_id = {recent.call_id: recent for recent in self.recent_calls}
        deciding = by_id[segment.deciding_call_id]
        majority = [
            {
                "call_id": call_id,
                "action": by_id[call_id].call.action,
                "confidence": by_id[call_id].call.confidence,
                "voted": by_id[call_id].voted,
            }
            for call_id in sorted(segment.majority_call_ids)
            if call_id in by_id
        ]
        return Sample(
            segment=segment,
            frames=deciding.given.frames,
            fps=deciding.fps,
            window_s=deciding.window_s,
            detector=deciding.given.detections is not None,
            boxes=deciding.given.boxes,
            demos=deciding.given.demos,
            deciding={"call_id": deciding.call_id, **deciding.call.as_dict()},
            majority=majority,
        )

    def finish_segment(self, segment: Segment | None) -> Offer[Sample] | None:
        """Log a finished action and offer it to the reservoir of its label."""
        if segment is None:
            return None
        self.segments.append(segment)
        self.log_segment(segment)
        sample, self.open_sample = self.open_sample, None
        if sample is None or sample.segment is not segment:
            return None  # cannot happen: every action opens with a sample
        offer = self.reservoir.offer(segment.action, sample)
        if offer.kept:
            replaced = offer.replaced.segment.start if offer.replaced else None
            self.log.write(
                "sampled",
                action=segment.action,
                start=segment.start,
                slot=offer.slot,
                replaced_start=replaced,
            )
        return offer

    async def send_sample(self, segment: Segment | None, offer: Offer[Sample] | None) -> None:
        if segment is None or offer is None or not offer.kept:
            return
        await self.send(
            {
                "type": "sample",
                "action": segment.action,
                "start": segment.start,
                "slot": offer.slot,
                "replaced_start": offer.replaced.segment.start if offer.replaced else None,
            }
        )

    def start_report(self) -> None:
        """Build the report in a thread: the frame ablation takes some seconds per sample."""
        info = {
            **self.run_info,
            "started": self.started,
            "ended": time.time(),
            "seed": self.reservoir.seed,
            "log": project_path(self.log.path),
            "config": config_values(),
        }
        samples, counts = self.reservoir.samples(), self.reservoir.counts()
        segments, calls = list(self.segments), list(self.call_rows)
        self.log.write(
            "report",
            path=str(self.report_dir / "report.md"),
            samples=sum(len(items) for items in samples.values()),
        )
        print(f"Building the report in {self.report_dir} ...")

        def work() -> None:
            try:
                path = build_report(
                    self.report_dir, samples, counts, segments, calls, info, self.vlm
                )
                print(f"Report written: {path}")
            except Exception as err:  # never crash the server for the report
                print(f"Report failed: {type(err).__name__}: {err}", file=sys.stderr)

        threading.Thread(target=work, name="report").start()

    def log_segment(self, segment: Segment) -> None:
        self.log.write("segment", **segment.as_dict())
        print(
            f"{time.strftime('%H:%M:%S', time.localtime(segment.start))} {segment.action} "
            f"{segment.object} {segment.confidence:.0%} {segment.duration_s:.1f} s"
        )


def newest_boxes(detections: list[list[Detection]] | None) -> list[dict] | None:
    """The boxes of the newest frame that has any."""
    for items in reversed(detections or []):
        if items:
            return [det.as_dict() for det in items]
    return None


def project_path(path: Path) -> str:
    """Path relative to the repository root, if it is inside it."""
    try:
        return str(path.relative_to(config.PROJECT_ROOT))
    except ValueError:
        return str(path)


def git_version() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=config.PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def config_values() -> dict:
    return {name: value for name, value in vars(config).items() if name.isupper()}


def make_vlm() -> VideoVLM:
    return VideoVLM(
        model=config.VLM_MODEL,
        base_url=config.VLLM_BASE_URL,
        temperature=config.VLM_TEMPERATURE,
        timeout_s=config.VLM_TIMEOUT_S,
        max_tokens=config.VLM_MAX_TOKENS,
        top_logprobs=config.VLM_TOP_LOGPROBS,
    )


def make_detector() -> ObjectDetector | None:
    """Load YOLOE once (feature 08). None, with a message, if it cannot be loaded."""
    try:
        return ObjectDetector(
            model_path=config.YOLOE_MODEL,
            hand_prompt=config.DETECTOR_HAND,
            object_prompts=config.DETECTOR_OBJECTS,
            conf=config.DETECTOR_CONF,
            hand_conf=config.DETECTOR_HAND_CONF,
            max_hands=config.DETECTOR_MAX_HANDS,
            same_iou=config.DETECTOR_SAME_IOU,
            imgsz=config.DETECTOR_IMGSZ,
            device=config.DETECTOR_DEVICE,
        )
    except Exception as err:  # ultralytics missing, no weights, no CUDA
        print(f"Cannot load the detector {config.YOLOE_MODEL}: {err}", file=sys.stderr)
        print(
            'Check: pip install -e ".[server]" in myenv (ultralytics, torch with CUDA) and the '
            "YOLOE weights in models/yoloe/ (see README).",
            file=sys.stderr,
        )
        return None


def warm_up(vlm: VideoVLM, detector: ObjectDetector, log: LatencyLog) -> bool:
    """YOLOE on a gray frame, then one VLM call with 2 gray frames per prompt (plain, boxes):
    checks vLLM and the video input before the laptop connects."""
    detect_ms = detector.warm_up()
    log.write("warmup_detector", model=detector.model_name, detect_ms=round(detect_ms, 2))
    print(f"Detector warm-up ({detector.model_name}): {detect_ms:.0f} ms")
    blank = np.full((480, 640, 3), 128, np.uint8)
    jpeg = cv2.imencode(".jpg", blank)[1].tobytes()
    for boxes in (False, True):
        call = vlm.classify_clip([jpeg, jpeg], config.SAMPLE_FPS, boxes)
        log.write("warmup", boxes=boxes, **call.as_dict())
        if call.action == "error":
            print(f"VLM warm-up failed: {call.error}", file=sys.stderr)
            print(
                f"Check: vLLM runs at {config.VLLM_BASE_URL} (scripts/serve_vllm.sh) and serves "
                f"{config.VLM_MODEL}.",
                file=sys.stderr,
            )
            return False
        prompt = "boxes" if boxes else "plain"
        print(
            f"VLM warm-up ({prompt}): {call.latency_ms:.0f} ms, {call.prompt_tokens} prompt tokens"
        )
    return True


def demos_possible(vlm: VideoVLM, log: LatencyLog) -> bool:
    """Feature 09: does vLLM take the demonstrations and the live video in one request?"""
    blank = np.full((480, 640, 3), 128, np.uint8)
    jpeg = cv2.imencode(".jpg", blank)[1].tobytes()
    wanted = sum(config.DEMOS_PER_LABEL.values())
    demos = [Demo("none", [jpeg, jpeg])] * wanted
    call = vlm.classify_clip([jpeg, jpeg], config.SAMPLE_FPS, demos=demos)
    log.write("warmup", boxes=False, demos=wanted, **call.as_dict())
    if call.action != "error":
        return True
    print(
        f"Demonstrations are OFF, vLLM refused {wanted + 1} videos: {call.error}", file=sys.stderr
    )
    print("Restart vLLM with scripts/serve_vllm.sh (VLLM_MAX_VIDEOS).", file=sys.stderr)
    return False


async def serve_forever(
    vlm: VideoVLM,
    detector: ObjectDetector,
    gpu: GpuMonitor,
    log: LatencyLog,
    demos: DemoStore,
    demos_on: bool,
    run_info: dict,
) -> None:
    sampling = Sampling(config.SAMPLE_FPS, config.WINDOW_S, config.DETECTOR_ENABLED, demos_on)
    busy = False

    async def handler(ws: ServerConnection) -> None:
        nonlocal busy
        if busy:
            await ws.close(1013, "another laptop is connected")
            return
        busy = True
        session = Session(ws, vlm, detector, gpu, log, sampling, demos, run_info)
        print(f"Laptop connected: {ws.remote_address}")
        log.write("connect", remote=str(ws.remote_address))
        try:
            await session.run()
        finally:
            busy = False
            log.write("disconnect", frames_in=session.frames_in, bad_frames=session.bad_frames)
            print(f"Laptop disconnected ({session.frames_in} frames).")

    async with serve(
        handler,
        config.WS_HOST,
        config.WS_PORT,
        max_size=config.WS_MAX_MESSAGE_BYTES,
        compression=None,
    ) as server:
        print(
            f"Waiting for the laptop on ws://{config.WS_HOST}:{config.WS_PORT} "
            f"(open the SSH tunnel on the laptop). Ctrl+C to stop."
        )
        await server.serve_forever()


def main() -> None:
    vlm = make_vlm()
    detector = make_detector()
    if detector is None:
        sys.exit(1)
    gpu = GpuMonitor(config.GPU_INDEX, config.VLLM_METRICS_URL)
    if gpu.init_error:
        print(f"GPU panel without NVML numbers: {gpu.init_error}", file=sys.stderr)
    log = LatencyLog(config.LOG_DIR, prefix=LOG_PREFIX)
    print(f"Log file: {log.path}")
    run_info = {
        **vlm.describe(),
        "detector_model": detector.model_name,
        "gpu_name": gpu.name,
        "git": git_version(),
    }
    log.write("run_start", **run_info, config=config_values())
    try:
        if not warm_up(vlm, detector, log):
            sys.exit(1)
        demos = DemoStore(config.DEMOS_DIR, config.DEMOS_PER_LABEL)
        demos_on = config.DEMOS_ENABLED and demos_possible(vlm, log)
        counts = ", ".join(f"{label} {count}" for label, count in demos.counts().items())
        print(f"Recorded demonstrations: {counts}; {len(demos.pick())} go into the prompt")
        asyncio.run(serve_forever(vlm, detector, gpu, log, demos, demos_on, run_info))
    except KeyboardInterrupt:
        pass
    finally:
        gpu.close()
        log.close()
        print(f"Stopped. {log.calls} VLM calls in {log.path}")


if __name__ == "__main__":
    main()
