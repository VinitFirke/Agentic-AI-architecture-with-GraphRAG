"""Raw action server (feature 05): Qwen3-VL sees the last 4 s of video (12 frames), no MediaPipe.

Run with:  python -m assembly_assistant.server.raw_action_app
The laptop connects with  python -m assembly_assistant.station.raw_client  through the tunnel.
Feature 04 (action_app) uses the same port: run only one of the two servers at a time.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from assembly_assistant.server import config
from assembly_assistant.server.action_app import config_values, git_version
from assembly_assistant.server.latency_log import LatencyLog
from assembly_assistant.server.vlm import ClipVLM
from assembly_assistant.wire import unpack_frame

LOG_PREFIX = "raw_actions"

SENTENCES = {
    "pick_up": "The user has picked up an object.",
    "place": "The user has placed an object.",
    "push": "The user has pushed an object.",
    "rotate": "The user has rotated an object.",
}


class Frame(NamedTuple):
    frame_id: int
    ts_ms: float
    jpeg: bytes  # original JPEG from the laptop (640x480)


class Session:
    """One connected laptop: two tasks (receive frames, VLM worker)."""

    def __init__(self, ws: ServerConnection, vlm: ClipVLM, log: LatencyLog) -> None:
        self.ws = ws
        self.vlm = vlm
        self.log = log
        self.window: deque[Frame] = deque(maxlen=config.RAW_MAX_FRAMES)
        self.new_frame = asyncio.Event()
        self.last_ts_ms = -1.0
        self.last_called_id = -1  # newest frame_id of the last call
        self.frames_in = 0

    async def run(self) -> None:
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

    async def receive(self) -> None:
        """Keep every frame of the last RAW_WINDOW_MS (RAW_MAX_FRAMES or fewer)."""
        async for message in self.ws:
            if not isinstance(message, bytes):
                continue  # this client sends no control messages
            frame_id, ts_ms, jpeg = unpack_frame(message)
            if ts_ms <= self.last_ts_ms:
                continue
            self.last_ts_ms = ts_ms
            self.frames_in += 1
            self.window.append(Frame(frame_id, ts_ms, jpeg))
            oldest_ts = ts_ms - config.RAW_WINDOW_MS
            while self.window and self.window[0].ts_ms < oldest_ts:
                self.window.popleft()
            self.new_frame.set()

    async def vlm_worker(self) -> None:
        """Calls back-to-back; each call takes the newest window."""
        while True:
            await self.new_frame.wait()
            self.new_frame.clear()
            if len(self.window) < config.RAW_MIN_FRAMES:
                continue
            if self.window[-1].frame_id == self.last_called_id:
                continue  # no new frame since the last call
            window = list(self.window)
            self.last_called_id = window[-1].frame_id
            await self.run_call(window)

    async def run_call(self, window: list[Frame]) -> None:
        # Every RAW_FRAME_STEP-th frame, counted back from the newest, so "now" is always in.
        frames = window[::-1][:: config.RAW_FRAME_STEP][::-1]
        call_id = self.log.calls + 1
        started = time.perf_counter()
        small = await asyncio.to_thread(shrink_all, [frame.jpeg for frame in frames])
        prep_ms = (time.perf_counter() - started) * 1000

        call = await asyncio.to_thread(self.vlm.classify_clip, small)
        numbers = call.key_frames or []
        key_frame_ids = [frames[k - 1].frame_id for k in numbers]

        key_dir: Path | None = None
        if call.action in SENTENCES and numbers:
            key_dir = self.log.path.with_suffix("") / f"call_{call_id:04d}_{call.action}"
            await asyncio.to_thread(save_key_frames, key_dir, [frames[k - 1] for k in numbers])

        fields = call.as_dict()
        fields.pop("key_frames")
        self.log.write(
            "call",
            call_id=call_id,
            key_frames=numbers,
            key_frame_ids=key_frame_ids,
            key_frame_dir=str(key_dir.relative_to(config.PROJECT_ROOT)) if key_dir else None,
            num_frames=len(frames),
            sent_frame_ids=[frame.frame_id for frame in frames],
            window_frames=len(window),
            window_ms=round(window[-1].ts_ms - window[0].ts_ms, 1),
            frame_first=window[0].frame_id,
            frame_last=window[-1].frame_id,
            prep_ms=round(prep_ms, 2),
            **fields,
        )
        if call.action == "error":
            print(f"VLM error: {call.error}", file=sys.stderr)
        elif call.action in SENTENCES:
            print(f"#{call_id} {call.action}: key frames {key_frame_ids}")
        await self.ws.send(
            json.dumps(
                {
                    "type": "action",
                    "call_id": call_id,
                    "action": call.action,
                    "message": SENTENCES.get(call.action),
                    "key_frames": key_frame_ids,
                    "num_frames": len(frames),
                    "latency_ms": round(call.latency_ms, 1),
                }
            )
        )


def shrink_all(jpegs: list[bytes]) -> list[bytes]:
    """JPEGs at the VLM size. A frame that already has this size is sent as it is.

    A frame that does not decode becomes a gray image, so the frame numbers stay the same.
    """
    size = (config.RAW_VLM_WIDTH, config.RAW_VLM_HEIGHT)
    params = [cv2.IMWRITE_JPEG_QUALITY, config.RAW_VLM_JPEG_QUALITY]
    small = []
    for jpeg in jpegs:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is not None and (image.shape[1], image.shape[0]) == size:
            small.append(jpeg)
            continue
        if image is None:
            image = np.full((size[1], size[0], 3), 128, np.uint8)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        small.append(cv2.imencode(".jpg", image, params)[1].tobytes())
    return small


def save_key_frames(folder: Path, frames: list[Frame]) -> None:
    """The original JPEGs (full size), as k01_frame001234.jpg, k02_..., in time order."""
    folder.mkdir(parents=True, exist_ok=True)
    for number, frame in enumerate(frames, start=1):
        (folder / f"k{number:02d}_frame{frame.frame_id:06d}.jpg").write_bytes(frame.jpeg)


def make_vlm() -> ClipVLM:
    skip = config.VLM_SKIP_THINKING
    return ClipVLM(
        model=config.VLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.VLM_TEMPERATURE,
        keep_alive=config.VLM_KEEP_ALIVE,
        timeout_s=config.VLM_TIMEOUT_S,
        skip_thinking=skip,
        num_predict=config.RAW_NUM_PREDICT if skip else config.VLM_NUM_PREDICT_THINKING,
        num_ctx=config.RAW_NUM_CTX,
        max_key_frames=config.RAW_MAX_KEY_FRAMES,
    )


def warm_up(vlm: ClipVLM, log: LatencyLog) -> bool:
    """Load the model with the same num_ctx before the first real call."""
    blank = np.full((config.RAW_VLM_HEIGHT, config.RAW_VLM_WIDTH, 3), 128, np.uint8)
    jpeg = cv2.imencode(".jpg", blank)[1].tobytes()
    call = vlm.classify_clip([jpeg, jpeg])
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


async def serve_forever(vlm: ClipVLM, log: LatencyLog) -> None:
    busy = False

    async def handler(ws: ServerConnection) -> None:
        nonlocal busy
        if busy:
            await ws.close(1013, "another laptop is connected")
            return
        busy = True
        session = Session(ws, vlm, log)
        print(f"Laptop connected: {ws.remote_address}")
        log.write("connect", remote=str(ws.remote_address))
        try:
            await session.run()
        finally:
            busy = False
            log.write("disconnect", frames_in=session.frames_in)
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
    print(f"Key frames: {log.path.with_suffix('')}/")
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
