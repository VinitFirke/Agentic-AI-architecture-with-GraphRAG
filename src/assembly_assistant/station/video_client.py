"""Video client (features 06-08): camera and window on the laptop, Qwen3.5-9B on kiserver.

Run with:  python -m assembly_assistant.station.video_client
First start vLLM (scripts/serve_vllm.sh) and  python -m assembly_assistant.server.video_action_app
on kiserver, then open the tunnel:  ssh -N -L 8766:127.0.0.1:8766 <user>@kiserver

Keys: q quit, f sampling fps (2 / 4 / 6 / 8), w window (2 / 3 / 4 s), d detector on/off.
Feature 07: actions sampled for the evaluation report get a banner and a * in the history; the
report is written on kiserver when this client quits.
Feature 08: the boxes of the YOLOE detector (newest frame of each call) and a GPU panel
(kiserver GPU, memory of our processes, vLLM KV cache).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import pyrealsense2 as rs
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect

from assembly_assistant.server.config import (
    BOX_COLORS,
    FPS_CHOICES,
    HISTORY_LEN,
    MIN_ACTION_CONFIDENCE,
    WINDOW_CHOICES,
)
from assembly_assistant.server.sampler import frame_count
from assembly_assistant.station import config
from assembly_assistant.station.ui.overlays import draw_boxes
from assembly_assistant.station.ui.panels import (
    FpsCounter,
    draw_action_label,
    draw_fps,
    draw_gpu_panel,
    draw_history,
    draw_lines,
)
from assembly_assistant.wire import pack_frame

ACTION_COLORS = {  # BGR
    "pick_up": (0, 220, 255),  # yellow
    "place": (0, 220, 0),  # green
    "push": (255, 160, 0),  # blue
    "rotate": (255, 0, 255),  # magenta
    "none": (220, 220, 220),  # light gray
    "unknown": (0, 140, 255),  # orange
    "error": (0, 0, 255),  # red
}
PAUSE_COLOR = (150, 150, 150)
BANNER_COLOR = (0, 255, 255)  # yellow
ACTIONS = ("pick_up", "place", "push", "rotate")
LABEL_Y = 75  # baseline of the large label: below the FPS text
WS_MAX_MESSAGE_BYTES = 4 * 1024 * 1024


class ServerResults:
    """Newest messages from the server, written by the receive thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state: dict = {}
        self.call: dict | None = None  # newest "call" message
        self.call_time = 0.0  # perf_counter time of the newest "call" message
        self.gpu: dict | None = None  # newest "gpu" message
        self.gpu_time = 0.0
        self.display: dict | None = None  # newest "display" message
        self.history: deque[dict] = deque(maxlen=HISTORY_LEN)  # finished actions, newest first
        self.sampled: set[float] = set()  # start times of the actions in the report sample now
        self.banner: tuple[str, float] | None = None  # text, perf_counter time to hide it
        self.closed = False
        self.close_reason = ""


def receive_loop(ws: ClientConnection, results: ServerResults) -> None:
    try:
        for message in ws:
            data = json.loads(message)
            kind = data.get("type")
            with results.lock:
                if kind == "state":
                    results.state = data
                elif kind == "call":
                    results.call = data
                    results.call_time = time.perf_counter()
                elif kind == "gpu":
                    results.gpu = data
                    results.gpu_time = time.perf_counter()
                elif kind == "display":
                    results.display = data
                    if data.get("segment"):
                        results.history.appendleft(data["segment"])
                elif kind == "sample":
                    on_sample(results, data)
    except ConnectionClosed as err:
        results.close_reason = str(err)
    finally:
        with results.lock:
            results.closed = True


def on_sample(results: ServerResults, data: dict) -> None:
    """An action entered the report sample, maybe replacing an older one of its label."""
    results.sampled.add(data["start"])
    text = f"SAMPLED for report: {data['action'].replace('_', ' ').upper()} #{data['slot']}"
    if data.get("replaced_start") is not None:
        results.sampled.discard(data["replaced_start"])
        replaced = time.strftime("%H:%M:%S", time.localtime(data["replaced_start"]))
        text += f" (replaces {replaced})"
    results.banner = (text, time.perf_counter() + config.SAMPLE_BANNER_S)


def start_camera() -> rs.pipeline:
    """Start the D435 color stream at the client size. Exit with code 1 if it fails."""
    pipeline = rs.pipeline()
    cfg = rs.config()
    if config.CAMERA_SERIAL:
        cfg.enable_device(config.CAMERA_SERIAL)
    cfg.enable_stream(
        rs.stream.color,
        config.CLIENT_WIDTH,
        config.CLIENT_HEIGHT,
        rs.format.bgr8,
        config.COLOR_FPS,
    )
    try:
        pipeline.start(cfg)
    except RuntimeError as err:
        print(f"Cannot start the RealSense camera: {err}", file=sys.stderr)
        sys.exit(1)
    return pipeline


def connect_to_server() -> ClientConnection:
    try:
        return connect(
            config.SERVER_WS_URL,
            max_size=WS_MAX_MESSAGE_BYTES,
            compression=None,
            open_timeout=5,
        )
    except (OSError, TimeoutError) as err:
        print(f"Cannot connect to {config.SERVER_WS_URL}: {err}", file=sys.stderr)
        print(
            "Check: the server runs on kiserver "
            "(python -m assembly_assistant.server.video_action_app), and the tunnel is open "
            "(ssh -N -L 8766:127.0.0.1:8766 <user>@kiserver).",
            file=sys.stderr,
        )
        sys.exit(1)


def window_closed() -> bool:
    return cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1


def main() -> None:
    ws = connect_to_server()  # before the camera: no server, no camera start
    results = ServerResults()
    receiver = threading.Thread(target=receive_loop, args=(ws, results), daemon=True)
    receiver.start()
    pipeline = start_camera()
    print(
        f"Connected to {config.SERVER_WS_URL}. Keys: '{config.FPS_KEY}' fps, "
        f"'{config.WINDOW_KEY}' window, '{config.DETECTOR_KEY}' detector, "
        f"'{config.QUIT_KEY}' quit."
    )
    try:
        run_loop(pipeline, ws, results)
    finally:
        pipeline.stop()
        ws.close()
        receiver.join(timeout=2)
        cv2.destroyAllWindows()
        print("Stopped.")
        report_dir = results.state.get("report_dir")
        if report_dir:
            print(f"The report is built on kiserver: {report_dir}/report.md")


def run_loop(pipeline: rs.pipeline, ws: ClientConnection, results: ServerResults) -> None:
    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    fps_counter = FpsCounter()
    frame_id = 0
    last_ts_ms = -1.0
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY]

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(config.FRAME_TIMEOUT_MS)
            except RuntimeError:
                print("No frame from the camera. Stopping.", file=sys.stderr)
                break
            color = frames.get_color_frame()
            if not color:
                continue
            ts_ms = color.get_timestamp()
            if ts_ms <= last_ts_ms:
                continue
            last_ts_ms = ts_ms

            image = np.asanyarray(color.get_data())
            frame_id += 1
            jpeg = cv2.imencode(".jpg", image, encode_params)[1].tobytes()
            try:
                ws.send(pack_frame(frame_id, ts_ms, jpeg))  # every frame
            except ConnectionClosed:
                print("The server closed the connection.", file=sys.stderr)
                break

            with results.lock:
                state, call, display = results.state, results.call, results.display
                call_age = time.perf_counter() - results.call_time
                gpu = results.gpu
                gpu_stale = time.perf_counter() - results.gpu_time > config.GPU_STALE_S
                history = list(results.history)
                sampled = set(results.sampled)
                banner = results.banner
                closed = results.closed
            if closed:
                print(f"The server closed the connection. {results.close_reason}", file=sys.stderr)
                break

            if banner is not None and time.perf_counter() > banner[1]:
                banner = None
            view = render(image, state, call, display, history, sampled, banner)
            if call and call.get("boxes") and call_age < config.BOX_FADE_S:
                draw_boxes(view, call["boxes"], BOX_COLORS)
            draw_gpu_panel(view, gpu, config.GPU_PANEL_WIDTH, gpu_stale)
            fps = fps_counter.tick()
            if config.SHOW_FPS:
                draw_fps(view, fps, config.LABEL_COLOR)
            cv2.imshow(config.WINDOW_NAME, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(config.QUIT_KEY) or window_closed():
                break
            if key == ord(config.FPS_KEY) and state:
                value = next_choice(FPS_CHOICES, state["sample_fps"])
                ws.send(json.dumps({"type": "set", "sample_fps": value}))
            elif key == ord(config.WINDOW_KEY) and state:
                value = next_choice(WINDOW_CHOICES, state["window_s"])
                ws.send(json.dumps({"type": "set", "window_s": value}))
            elif key == ord(config.DETECTOR_KEY) and state:
                ws.send(json.dumps({"type": "set", "detector": not state.get("detector")}))
    except KeyboardInterrupt:
        pass


def next_choice(choices: tuple[int, ...], current: int) -> int:
    if current not in choices:
        return choices[0]
    return choices[(choices.index(current) + 1) % len(choices)]


def action_text(action: str, obj: str | None, confidence: float | None) -> str:
    """'PICK UP - cylinder 78%'."""
    text = action.replace("_", " ").upper()
    if obj:
        text += f" - {obj}"
    if confidence is not None:
        text += f" {confidence:.0%}"
    return text


def render(
    live: np.ndarray,
    state: dict,
    call: dict | None,
    display: dict | None,
    history: list[dict],
    sampled: set[float],
    banner: tuple[str, float] | None,
) -> np.ndarray:
    view = live.copy()

    # Top center, large: the stable label or PAUSE
    if display is None or display["action"] == "pause":
        draw_action_label(view, "PAUSE", PAUSE_COLOR, scale=1.2, y=LABEL_Y)
    else:
        text = action_text(display["action"], display["object"], display["confidence"])
        color = ACTION_COLORS.get(display["action"], config.LABEL_COLOR)
        draw_action_label(view, text, color, scale=1.2, y=LABEL_Y)

    # Top right, small: finished actions, newest first; * = in the report sample now
    lines = []
    for segment in history:
        stamp = time.strftime("%H:%M:%S", time.localtime(segment["start"]))
        label = segment["action"].replace("_", " ").upper()
        mark = "* " if segment["start"] in sampled else ""
        line = (
            f"{mark}{stamp} {label} {segment['object']} {segment['confidence']:.0%} "
            f"{segment['duration_s']:.1f}s"
        )
        lines.append((line, ACTION_COLORS.get(segment["action"], config.LABEL_COLOR)))
    draw_history(view, lines)

    # Bottom left, 2 lines: sampling; motion, last call, raw answer
    lines = []
    if state:
        fps, window_s = state["sample_fps"], state["window_s"]
        detector = "detector ON" if state.get("detector") else "detector OFF"
        lines.append(f"{fps} fps x {window_s} s = {frame_count(fps, window_s)} frames | {detector}")
    parts = ["motion on" if display and display["motion"] else "motion off"]
    if call is not None:
        timing = f"call #{call['call_id']} {call['latency_ms'] / 1000:.2f} s"
        if call.get("detect_ms") is not None:
            timing += f" (+YOLOE {call['detect_ms']:.0f} ms)"
        parts.append(timing)
        raw = call["action"]
        if call["confidence"] is not None:
            raw += f" {call['confidence']:.0%}"
        low = call["confidence"] is not None and call["confidence"] < MIN_ACTION_CONFIDENCE
        if call["action"] in ACTIONS and low and not call.get("voted", True):
            raw += f" (below {MIN_ACTION_CONFIDENCE:.0%})"
        parts.append(f"raw: {raw}")
    lines.append(" | ".join(parts))
    draw_lines(view, lines, config.LABEL_COLOR)
    if banner is not None:  # above the bottom lines
        draw_lines(view, [banner[0], *([""] * len(lines))], BANNER_COLOR)
    return view


if __name__ == "__main__":
    main()
