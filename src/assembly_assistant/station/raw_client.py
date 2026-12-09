"""Raw client (feature 05): camera and window on the laptop, Qwen3-VL on kiserver, no MediaPipe.

Run with:  python -m assembly_assistant.station.raw_client
First start  python -m assembly_assistant.server.raw_action_app  on kiserver,
then open the tunnel:  ssh -N -L 8766:127.0.0.1:8766 <user>@kiserver
"""

from __future__ import annotations

import json
import sys
import threading

import cv2
import numpy as np
import pyrealsense2 as rs
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection

from assembly_assistant.station import config
from assembly_assistant.station.remote_client import (
    ACTION_COLORS,
    connect_to_server,
    start_camera,
    window_closed,
)
from assembly_assistant.station.ui.panels import (
    FpsCounter,
    draw_action_label,
    draw_fps,
    draw_lines,
)
from assembly_assistant.wire import pack_frame

SENTENCE_SCALE = 0.8  # the longest sentence fits in 640 px


class RawResults:
    """Newest messages from the server, written by the receive thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.last_call: dict | None = None  # newest "action" message (any label)
        self.last_action: dict | None = None  # newest "action" message with a sentence
        self.closed = False
        self.close_reason = ""


def receive_loop(ws: ClientConnection, results: RawResults) -> None:
    try:
        for message in ws:
            data = json.loads(message)
            if data.get("type") != "action":
                continue
            with results.lock:
                results.last_call = data
                if data.get("message"):
                    results.last_action = data
    except ConnectionClosed as err:
        results.close_reason = str(err)
    finally:
        with results.lock:
            results.closed = True


def main() -> None:
    ws = connect_to_server()  # before the camera: no server, no camera start
    results = RawResults()
    receiver = threading.Thread(target=receive_loop, args=(ws, results), daemon=True)
    receiver.start()
    pipeline = start_camera()
    print(f"Connected to {config.SERVER_WS_URL}. Key: '{config.QUIT_KEY}' quit.")
    try:
        run_loop(pipeline, ws, results)
    finally:
        pipeline.stop()
        ws.close()
        receiver.join(timeout=2)
        cv2.destroyAllWindows()
        print("Stopped.")


def run_loop(pipeline: rs.pipeline, ws: ClientConnection, results: RawResults) -> None:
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
                last_call, last_action = results.last_call, results.last_action
                closed = results.closed
            if closed:
                print(f"The server closed the connection. {results.close_reason}", file=sys.stderr)
                break

            view = render(image, last_call, last_action)
            fps = fps_counter.tick()
            if config.SHOW_FPS:
                draw_fps(view, fps, config.LABEL_COLOR)
            cv2.imshow(config.WINDOW_NAME, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(config.QUIT_KEY) or window_closed():
                break
    except KeyboardInterrupt:
        pass


def render(live: np.ndarray, last_call: dict | None, last_action: dict | None) -> np.ndarray:
    """The live image, the last action sentence (kept) and one line about the last call."""
    view = live.copy()
    if last_action is not None:
        color = ACTION_COLORS.get(last_action["action"], config.LABEL_COLOR)
        draw_action_label(view, last_action["message"], color, scale=SENTENCE_SCALE)
    if last_call is None:
        line = "Waiting for the first VLM call ..."
    else:
        line = (
            f"Last call #{last_call['call_id']}: {last_call['action']} | "
            f"{last_call['latency_ms'] / 1000:.1f} s | {last_call['num_frames']} frames"
        )
    draw_lines(view, [line], config.LABEL_COLOR)
    return view


if __name__ == "__main__":
    main()
