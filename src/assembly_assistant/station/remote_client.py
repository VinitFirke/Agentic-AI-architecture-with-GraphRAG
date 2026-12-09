"""Remote client (feature 04): camera and window on the laptop, MediaPipe + VLM on kiserver.

Run with:  python -m assembly_assistant.station.remote_client
First open the tunnel:  ssh -N -L 8766:127.0.0.1:8766 <user>@kiserver
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np
import pyrealsense2 as rs
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect

from assembly_assistant.station import config
from assembly_assistant.station.ui.overlays import draw_hands
from assembly_assistant.station.ui.panels import (
    FpsCounter,
    draw_action_label,
    draw_fps,
    draw_lines,
)
from assembly_assistant.wire import hand_from_dict, pack_frame

ACTION_COLORS = {  # BGR
    "pick_up": (0, 220, 255),  # yellow
    "push": (255, 160, 0),  # blue
    "place": (0, 220, 0),  # green
    "rotate": (255, 0, 255),  # magenta
    "none": (220, 220, 220),  # light gray
    "unknown": (0, 140, 255),  # orange
    "error": (0, 0, 255),  # red
}
INACTIVE_COLOR = (150, 150, 150)
WS_MAX_MESSAGE_BYTES = 4 * 1024 * 1024


class ServerResults:
    """Newest messages from the server, written by the receive thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frame: dict | None = None  # newest "frame" result (+ "recv_time")
        self.action: dict | None = None  # newest "action" result
        self.state: dict = {}
        self.closed = False
        self.close_reason = ""


def receive_loop(ws: ClientConnection, results: ServerResults) -> None:
    try:
        for message in ws:
            data = json.loads(message)
            kind = data.get("type")
            with results.lock:
                if kind == "frame":
                    data["recv_time"] = time.perf_counter()
                    results.frame = data
                elif kind == "action":
                    results.action = data
                elif kind == "state":
                    results.state = data
    except ConnectionClosed as err:
        results.close_reason = str(err)
    finally:
        with results.lock:
            results.closed = True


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
            "(python -m assembly_assistant.server.action_app), and the tunnel is open "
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
        f"Connected to {config.SERVER_WS_URL}. Keys: '{config.GATE_KEY}' gate, "
        f"'{config.LANDMARK_TEXT_KEY}' landmark text, '{config.QUIT_KEY}' quit."
    )
    try:
        run_loop(pipeline, ws, results)
    finally:
        pipeline.stop()
        ws.close()
        receiver.join(timeout=2)
        cv2.destroyAllWindows()
        print("Stopped.")


def run_loop(pipeline: rs.pipeline, ws: ClientConnection, results: ServerResults) -> None:
    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    fps_counter = FpsCounter()
    sent: OrderedDict[int, tuple[np.ndarray, float]] = OrderedDict()  # frame_id -> image, time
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

            # Copy: the camera reuses its buffers, and the image is kept for up to 2 s.
            image = np.asanyarray(color.get_data()).copy()
            frame_id += 1
            jpeg = cv2.imencode(".jpg", image, encode_params)[1].tobytes()
            try:
                ws.send(pack_frame(frame_id, ts_ms, jpeg))
            except ConnectionClosed:
                print("The server closed the connection.", file=sys.stderr)
                break
            sent[frame_id] = (image, time.perf_counter())
            while len(sent) > config.SENT_FRAME_BUFFER:
                sent.popitem(last=False)

            with results.lock:
                frame_result, action, state = results.frame, results.action, results.state
                closed = results.closed
            if closed:
                print(f"The server closed the connection. {results.close_reason}", file=sys.stderr)
                break

            view = render(image, frame_result, action, state, sent)
            fps = fps_counter.tick()
            if config.SHOW_FPS:
                draw_fps(view, fps, config.LABEL_COLOR)
            cv2.imshow(config.WINDOW_NAME, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(config.QUIT_KEY) or window_closed():
                break
            if key == ord(config.GATE_KEY):
                ws.send(json.dumps({"type": "toggle", "name": "gate"}))
            elif key == ord(config.LANDMARK_TEXT_KEY):
                ws.send(json.dumps({"type": "toggle", "name": "landmark_text"}))
    except KeyboardInterrupt:
        pass


def render(
    live: np.ndarray,
    frame_result: dict | None,
    action: dict | None,
    state: dict,
    sent: OrderedDict[int, tuple[np.ndarray, float]],
) -> np.ndarray:
    """Show the frame of the newest server result, so the skeleton fits the image."""
    lines = []
    if frame_result is not None and frame_result["frame_id"] in sent:
        image, sent_time = sent[frame_result["frame_id"]]
        view = image.copy()
        hands = [hand_from_dict(hand) for hand in frame_result["hands"]]
        draw_hands(
            view,
            hands,
            point_color=config.LANDMARK_COLOR,
            line_color=config.CONNECTION_COLOR,
            label_color=config.LABEL_COLOR,
        )
        round_trip_ms = (frame_result["recv_time"] - sent_time) * 1000
        lines.append(f"Round trip: {round_trip_ms:.0f} ms")
        gate_open = frame_result["gate_open"]
    else:
        view = live.copy()
        lines.append("Waiting for the server ...")
        gate_open = False

    gate_enabled = state.get("gate_enabled", True)
    landmark_text = state.get("landmark_text", False)
    active = gate_open or not gate_enabled
    if action is not None:
        label = action["action"]
        color = ACTION_COLORS.get(label, config.LABEL_COLOR) if active else INACTIVE_COLOR
        draw_action_label(view, label if active else f"last: {label}", color)
        lines.append(f"VLM {action['latency_ms']:.0f} ms (#{action['call_id']})")

    gate_text = ("OPEN" if gate_open else "closed") if gate_enabled else "off (VLM always on)"
    lines.append(f"Gate: {gate_text} [{config.GATE_KEY}]")
    lines.append(f"Landmark text: {'on' if landmark_text else 'off'} [{config.LANDMARK_TEXT_KEY}]")
    draw_lines(view, lines, config.LABEL_COLOR)
    return view


if __name__ == "__main__":
    main()
