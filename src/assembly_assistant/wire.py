"""Messages between the laptop client and the video action server (feature 06).

Laptop -> server
  binary: 4-byte length + JSON header {"frame_id", "ts_ms"} + JPEG bytes
  text:   {"type": "set", "sample_fps": 8}  or  {"type": "set", "window_s": 2}
Server -> laptop (text, JSON)
  {"type": "state", "sample_fps", "window_s", "model"}
  {"type": "call", "call_id", "action", "object", "confidence", "latency_ms", "num_frames"}
  {"type": "display", "action", "object", "confidence", "motion", "segment"}
    action: "pause" when there is no motion or the label is none
    segment: the finished action {"action", "object", "confidence", "start", "end",
             "duration_s"} or null
"""

from __future__ import annotations

import json
import struct

_LENGTH = struct.Struct(">I")


def pack_frame(frame_id: int, ts_ms: float, jpeg: bytes) -> bytes:
    header = json.dumps({"frame_id": frame_id, "ts_ms": ts_ms}).encode()
    return _LENGTH.pack(len(header)) + header + jpeg


def unpack_frame(data: bytes) -> tuple[int, float, bytes]:
    (length,) = _LENGTH.unpack_from(data)
    header = json.loads(data[_LENGTH.size : _LENGTH.size + length])
    return int(header["frame_id"]), float(header["ts_ms"]), data[_LENGTH.size + length :]
