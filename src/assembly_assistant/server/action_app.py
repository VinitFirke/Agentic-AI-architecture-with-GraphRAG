"""Action server (feature 04): MediaPipe + motion gate + Qwen3-VL on kiserver.

Run with:  python -m assembly_assistant.server.action_app
The laptop connects with  python -m assembly_assistant.station.remote_client  through the tunnel.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from assembly_assistant.server import config
from assembly_assistant.server.gate import FrameRecord, MotionGate
from assembly_assistant.server.latency_log import LatencyLog
from assembly_assistant.server.motion_text import describe_motion
from assembly_assistant.server.vlm import ActionVLM
from assembly_assistant.station.hands.landmarker import HandTracker
from assembly_assistant.wire import hand_to_dict, unpack_frame


@dataclass
class Switches:
    """The two A/B switches. They stay set when the laptop reconnects."""

    gate_enabled: bool
    landmark_text: bool


class Session:
    """One connected laptop: three tasks (receive, process frames, VLM worker)."""

    def __init__(self, ws: ServerConnection, vlm: ActionVLM, log: LatencyLog, sw: Switches):
        self.ws = ws
        self.vlm = vlm
        self.log = log
        self.sw = sw
        # New tracker per session: MediaPipe VIDEO mode needs rising time stamps.
        self.tracker = make_tracker()
        self.gate = MotionGate(
            open_speed=config.GATE_OPEN_SPEED,
            open_frames=config.GATE_OPEN_FRAMES,
            close_speed=config.GATE_CLOSE_SPEED,
            close_frames=config.GATE_CLOSE_FRAMES,
            pre_roll_ms=config.GATE_PRE_ROLL_MS,
            buffer_ms=config.RING_BUFFER_MS,
        )
        self.latest_msg: tuple[bytes, float] | None = None  # newest frame, newest wins
        self.new_msg = asyncio.Event()
        self.new_frame = asyncio.Event()
        self.send_lock = asyncio.Lock()
        self.final_job: tuple[FrameRecord, FrameRecord] | None = None
        self.last_now_id = -1
        self.last_ts_ms = -1
        self.frames_in = 0
        self.frames_dropped = 0

    async def run(self) -> None:
        await self.send({"type": "state", **self.state()})
        tasks = [
            asyncio.create_task(self.receive()),
            asyncio.create_task(self.process()),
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
            self.tracker.close()

    def state(self) -> dict:
        return {
            "gate_enabled": self.sw.gate_enabled,
            "landmark_text": self.sw.landmark_text,
            "model": self.vlm.model,
        }

    async def send(self, message: dict) -> None:
        async with self.send_lock:
            await self.ws.send(json.dumps(message))

    async def receive(self) -> None:
        async for message in self.ws:
            if isinstance(message, bytes):
                self.frames_in += 1
                if self.latest_msg is not None:
                    self.frames_dropped += 1
                self.latest_msg = (message, time.perf_counter())
                self.new_msg.set()
            else:
                await self.handle_control(json.loads(message))

    async def handle_control(self, message: dict) -> None:
        if message.get("type") != "toggle":
            return
        name = message.get("name")
        if name == "gate":
            self.sw.gate_enabled = not self.sw.gate_enabled
            value = self.sw.gate_enabled
        elif name == "landmark_text":
            self.sw.landmark_text = not self.sw.landmark_text
            value = self.sw.landmark_text
        else:
            return
        self.log.write("toggle", name=name, value=value)
        print(f"Switch {name}: {'on' if value else 'off'}")
        await self.send({"type": "state", **self.state()})

    async def process(self) -> None:
        while True:
            await self.new_msg.wait()
            self.new_msg.clear()
            if self.latest_msg is None:
                continue
            message, arrived = self.latest_msg
            self.latest_msg = None

            frame_id, ts_ms, jpeg = unpack_frame(message)
            if int(ts_ms) <= self.last_ts_ms:
                continue
            self.last_ts_ms = int(ts_ms)
            hands = await asyncio.to_thread(self._detect, jpeg, int(ts_ms))
            if hands is None:
                continue
            frame = FrameRecord(frame_id, ts_ms, jpeg, hands, arrived)

            event = self.gate.update(frame)
            if event is not None:
                self.log.write(
                    "gate",
                    open=event == "opened",
                    frame_id=frame_id,
                    ts_ms=ts_ms,
                    speed=round(frame.speed, 4),
                    gate_enabled=self.sw.gate_enabled,
                )
                if event == "closed" and self.sw.gate_enabled and config.FINAL_CALL_ON_CLOSE:
                    self.final_job = (self.gate.before or frame, frame)

            await self.send(
                {
                    "type": "frame",
                    "frame_id": frame_id,
                    "hands": [hand_to_dict(hand) for hand in hands],
                    "gate_open": self.gate.is_open,
                    "speed": round(frame.speed, 3),
                }
            )
            self.new_frame.set()

    def _detect(self, jpeg: bytes, ts_ms: int):
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        return self.tracker.detect(image, ts_ms)

    def next_job(self) -> tuple[FrameRecord, FrameRecord, bool] | None:
        """(before, now, final_call) for the next VLM call, or None."""
        if self.final_job is not None:
            before, now = self.final_job
            self.final_job = None
            if now.frame_id != self.last_now_id:
                self.last_now_id = now.frame_id
                return before, now, True
        latest = self.gate.latest
        if latest is None or latest.frame_id == self.last_now_id:
            return None
        if self.sw.gate_enabled:
            if not self.gate.is_open or self.gate.before is None:
                return None
            before = self.gate.before
        else:
            before = self.gate.frame_before(latest.ts_ms)
        self.last_now_id = latest.frame_id
        return before, latest, False

    async def vlm_worker(self) -> None:
        """One call at a time; the next call takes the newest frame."""
        while True:
            await self.new_frame.wait()
            self.new_frame.clear()
            job = self.next_job()
            if job is None:
                continue
            before, now, final_call = job
            gate_enabled, landmark_text = self.sw.gate_enabled, self.sw.landmark_text
            gate_open = self.gate.is_open
            motion = describe_motion(before.hands, now.hands) if landmark_text else None

            started = time.perf_counter()
            call = await asyncio.to_thread(self.vlm.classify, before.jpeg, now.jpeg, motion)
            self.log.write(
                "call",
                call_id=self.log.calls + 1,
                gate_enabled=gate_enabled,
                landmark_text=landmark_text,
                gate_open=gate_open,
                final_call=final_call,
                frame_before=before.frame_id,
                frame_now=now.frame_id,
                ts_before_ms=round(before.ts_ms, 1),
                ts_now_ms=round(now.ts_ms, 1),
                num_hands=len(now.hands),
                motion_text=motion,
                frame_age_ms=round((started - now.arrived) * 1000, 2),
                **call.as_dict(),
            )
            if call.error and call.action == "error":
                print(f"VLM error: {call.error}", file=sys.stderr)
            await self.send(
                {
                    "type": "action",
                    "call_id": self.log.calls,
                    "action": call.action,
                    "latency_ms": round(call.latency_ms, 1),
                    "frame_now": now.frame_id,
                    "final_call": final_call,
                    "parse_ok": call.parse_ok,
                }
            )


def make_tracker() -> HandTracker:
    return HandTracker(
        model_path=config.HAND_MODEL_PATH,
        num_hands=config.NUM_HANDS,
        min_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
        min_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        flip_handedness=config.FLIP_HANDEDNESS,
    )


def make_vlm() -> ActionVLM:
    skip = config.VLM_SKIP_THINKING
    return ActionVLM(
        model=config.VLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.VLM_TEMPERATURE,
        keep_alive=config.VLM_KEEP_ALIVE,
        timeout_s=config.VLM_TIMEOUT_S,
        skip_thinking=skip,
        num_predict=config.VLM_NUM_PREDICT if skip else config.VLM_NUM_PREDICT_THINKING,
    )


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


def warm_up(vlm: ActionVLM, log: LatencyLog) -> bool:
    """Load the model into the GPU before the first real call."""
    blank = np.full((480, 640, 3), 128, np.uint8)
    jpeg = cv2.imencode(".jpg", blank)[1].tobytes()
    call = vlm.classify(jpeg, jpeg, None)
    log.write("warmup", **call.as_dict())
    if call.action == "error":
        print(f"VLM warm-up failed: {call.error}", file=sys.stderr)
        print(
            f"Check: 'ollama list' shows {config.VLM_MODEL}, and Ollama runs at "
            f"{config.OLLAMA_BASE_URL}.",
            file=sys.stderr,
        )
        return False
    print(f"VLM warm-up: {call.latency_ms:.0f} ms (load {call.ollama_load_ms} ms)")
    return True


async def serve_forever(vlm: ActionVLM, log: LatencyLog) -> None:
    switches = Switches(config.GATE_ENABLED, config.LANDMARK_TEXT_ENABLED)
    busy = False

    async def handler(ws: ServerConnection) -> None:
        nonlocal busy
        if busy:
            await ws.close(1013, "another laptop is connected")
            return
        busy = True
        session = Session(ws, vlm, log, switches)
        print(f"Laptop connected: {ws.remote_address}")
        log.write("connect", remote=str(ws.remote_address))
        try:
            await session.run()
        finally:
            busy = False
            log.write(
                "disconnect",
                frames_in=session.frames_in,
                frames_dropped=session.frames_dropped,
            )
            print(
                f"Laptop disconnected ({session.frames_in} frames, "
                f"{session.frames_dropped} dropped)."
            )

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
    if not config.HAND_MODEL_PATH.is_file():
        print(f"Hand model file not found: {config.HAND_MODEL_PATH}", file=sys.stderr)
        print(f'  mkdir -p "{config.HAND_MODEL_PATH.parent}"', file=sys.stderr)
        print(f'  curl -L -o "{config.HAND_MODEL_PATH}" {config.HAND_MODEL_URL}', file=sys.stderr)
        sys.exit(1)

    vlm = make_vlm()
    log = LatencyLog(config.LOG_DIR)
    print(f"Log file: {log.path}")
    log.write("run_start", **vlm.describe(), git=git_version(), config=config_values())
    try:
        if not warm_up(vlm, log):
            sys.exit(1)
        asyncio.run(serve_forever(vlm, log))
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        print(f"Stopped. {log.calls} VLM calls in {log.path}")


if __name__ == "__main__":
    main()
