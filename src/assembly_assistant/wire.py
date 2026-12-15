"""Messages between the laptop client and the video action server (features 06-09).

Laptop -> server
  binary: 4-byte length + JSON header {"frame_id", "ts_ms", "zoom"} + JPEG bytes
    zoom: [level, center x, center y] of the crop in the camera image (center 0..1); when it
    changes, the server forgets the old frames (feature 09)
  text:   {"type": "set", "sample_fps": 8}, {"type": "set", "window_s": 2}
          or  {"type": "set", "detector": false}  (YOLOE before the VLM on/off)
          or  {"type": "set", "demos": false}  (demonstrations in the prompt on/off)
          {"type": "demo", "label": "rotate"}  starts recording a demonstration; again = stop
Server -> laptop (text, JSON)
  {"type": "state", "sample_fps", "window_s", "detector", "detector_model", "model",
   "report_dir", "demos", "demos_used", "demo_counts"}
    report_dir: where the report of this session is written on kiserver (relative path)
    demos: demonstrations on/off; demos_used: how many are in the prompt when on;
    demo_counts: recorded clips per label
  {"type": "call", "call_id", "action", "object", "confidence", "latency_ms", "num_frames",
   "voted", "detector", "detect_ms", "demos", "boxes"}
    voted: false for error / unknown, and with the majority rule for an action answer below
           MIN_ACTION_CONFIDENCE
    demos: demonstrations in the prompt of this call
    boxes: detector boxes of the newest frame of the call that has any
           [{"label", "confidence", "box": [x1, y1, x2, y2]}] in pixels of the sent frame, or null
  {"type": "display", "action", "object", "confidence", "motion", "segment"}
    action: "pause" when there is no motion or the label is none
    segment: the finished action {"action", "object", "confidence", "start", "end",
             "duration_s", "deciding_call_id", ...} or null
  {"type": "sample", "action", "start", "slot", "replaced_start"}
    the finished action with this start time is in the report sample now (slot 1..k of its
    label); replaced_start: start time of the action it replaced, or null
  {"type": "demo", "event", "label", "duration_s", "reason"}
    event: "recording", "saved" or "discarded" (then reason says why)
  {"type": "gpu", "gpu_index", "gpu_name", "util_pct", "mem_total_mb", "mem_used_mb", "ours_mb",
   "ours_pids", "kv_cache_pct", "error"}
    about once a second; ours_mb = GPU memory of the server user's processes (vLLM + this
    server); kv_cache_pct = vLLM KV-cache use; a value that cannot be read is null
"""

from __future__ import annotations

import json
import struct

_LENGTH = struct.Struct(">I")


def pack_frame(frame_id: int, ts_ms: float, zoom: tuple[float, ...], jpeg: bytes) -> bytes:
    header = json.dumps({"frame_id": frame_id, "ts_ms": ts_ms, "zoom": zoom}).encode()
    return _LENGTH.pack(len(header)) + header + jpeg


def unpack_frame(data: bytes) -> tuple[int, float, tuple[float, ...], bytes]:
    (length,) = _LENGTH.unpack_from(data)
    header = json.loads(data[_LENGTH.size : _LENGTH.size + length])
    jpeg = data[_LENGTH.size + length :]
    return int(header["frame_id"]), float(header["ts_ms"]), tuple(header["zoom"]), jpeg
