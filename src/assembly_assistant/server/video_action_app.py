"""Video action server (features 06, 07): Qwen3.5-9B on vLLM sees the newest seconds as one video.

Feature 07: finished actions are sampled (stratified reservoir); when the laptop disconnects,
an evaluation report with frames and frame ablation is written to logs/eval_<time>/.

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

from assembly_assistant.evaluation.report import Sample, build_report
from assembly_assistant.evaluation.reservoir import Offer, StratifiedReservoir
from assembly_assistant.server import config
from assembly_assistant.server.latency_log import LatencyLog
from assembly_assistant.server.motion import MotionDetector
from assembly_assistant.server.sampler import Frame, frame_count, sample_uniform
from assembly_assistant.server.smoother import LabelSmoother, Segment
from assembly_assistant.server.vlm import VideoVLM, VlmCall
from assembly_assistant.wire import unpack_frame

LOG_PREFIX = "video_actions"


@dataclass
class Sampling:
    """fps and window of the VLM input. Keys f and w on the laptop; kept on reconnect."""

    sample_fps: int
    window_s: int


@dataclass
class RecentCall:
    """A call that can still become the deciding call or a majority call of an action."""

    call_id: int
    frames: list[Frame]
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
        log: LatencyLog,
        sampling: Sampling,
        run_info: dict,
    ) -> None:
        self.ws = ws
        self.vlm = vlm
        self.log = log
        self.sampling = sampling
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
        self.motion_epoch = 0  # +1 at each motion on/off: a call from an older epoch is stale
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
                "model": self.vlm.model,
                "report_dir": project_path(self.report_dir),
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
            frame_id, ts_ms, jpeg = unpack_frame(message)
            if ts_ms <= self.last_ts_ms:
                continue
            self.last_ts_ms = ts_ms
            self.last_frame_id = frame_id
            self.frames_in += 1
            self.buffer.append(Frame(frame_id, ts_ms, jpeg))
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

    async def on_motion_start(self, frame_id: int) -> None:
        self.motion_epoch += 1
        self.log.write("motion_on", frame_id=frame_id, changed=round(self.motion.changed, 4))
        self.motion_on.set()
        # Starts "time to decision"; nothing is shown at motion on, so nothing ends here.
        self.smoother.reset(time.time(), frame_id)
        await self.send_display(None)

    async def on_motion_stop(self, frame_id: int) -> None:
        self.motion_epoch += 1
        self.motion_on.clear()
        self.log.write("motion_off", frame_id=frame_id)
        segment = self.smoother.reset(time.time(), frame_id)
        offer = self.finish_segment(segment)
        await self.send_display(segment)
        await self.send_sample(segment, offer)

    async def handle_text(self, message: str) -> None:
        """{"type": "set", "sample_fps": 8} or {"type": "set", "window_s": 2}."""
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            return
        if data.get("type") != "set":
            return
        if data.get("sample_fps") in config.FPS_CHOICES:
            self.sampling.sample_fps = data["sample_fps"]
        elif data.get("window_s") in config.WINDOW_CHOICES:
            self.sampling.window_s = data["window_s"]
        else:
            return
        self.log.write("set", sample_fps=self.sampling.sample_fps, window_s=self.sampling.window_s)
        print(f"Sampling: {self.sampling.sample_fps} fps x {self.sampling.window_s} s")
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

    async def run_call(self, frames: list[Frame], fps: int, window_s: int) -> None:
        epoch = self.motion_epoch
        call_id = self.log.calls + 1
        call = await asyncio.to_thread(
            self.vlm.classify_clip, [frame.jpeg for frame in frames], fps
        )
        # A call that ends after motion stopped (or stopped and started again) does not count.
        stale = epoch != self.motion_epoch or not self.motion_on.is_set()
        voted, segment, offer = False, None, None
        if not stale:
            voted, segment = self.smoother.add(
                call.action,
                call.object,
                call.confidence,
                time.time(),
                call_id=call_id,
                frame_id=self.last_frame_id,
            )
            if voted:  # same calls as the smoother's last SMOOTH_CALLS votes
                self.recent_calls.append(RecentCall(call_id, frames, fps, window_s, call, voted))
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
            frames=deciding.frames,
            fps=deciding.fps,
            window_s=deciding.window_s,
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


def warm_up(vlm: VideoVLM, log: LatencyLog) -> bool:
    """One call with 2 gray frames: checks vLLM and the video input before the laptop connects."""
    blank = np.full((480, 640, 3), 128, np.uint8)
    jpeg = cv2.imencode(".jpg", blank)[1].tobytes()
    call = vlm.classify_clip([jpeg, jpeg], config.SAMPLE_FPS)
    log.write("warmup", **call.as_dict())
    if call.action == "error":
        print(f"VLM warm-up failed: {call.error}", file=sys.stderr)
        print(
            f"Check: vLLM runs at {config.VLLM_BASE_URL} (scripts/serve_vllm.sh) and serves "
            f"{config.VLM_MODEL}.",
            file=sys.stderr,
        )
        return False
    print(f"VLM warm-up: {call.latency_ms:.0f} ms, {call.prompt_tokens} prompt tokens")
    return True


async def serve_forever(vlm: VideoVLM, log: LatencyLog, run_info: dict) -> None:
    sampling = Sampling(config.SAMPLE_FPS, config.WINDOW_S)
    busy = False

    async def handler(ws: ServerConnection) -> None:
        nonlocal busy
        if busy:
            await ws.close(1013, "another laptop is connected")
            return
        busy = True
        session = Session(ws, vlm, log, sampling, run_info)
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
    log = LatencyLog(config.LOG_DIR, prefix=LOG_PREFIX)
    print(f"Log file: {log.path}")
    run_info = {**vlm.describe(), "git": git_version()}
    log.write("run_start", **run_info, config=config_values())
    try:
        if not warm_up(vlm, log):
            sys.exit(1)
        asyncio.run(serve_forever(vlm, log, run_info))
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        print(f"Stopped. {log.calls} VLM calls in {log.path}")


if __name__ == "__main__":
    main()
