"""Messages between the laptop client and the video action server (features 06 and 07).

Laptop -> server
  binary: 4-byte length + JSON header {"frame_id", "ts_ms"} + JPEG bytes
  text:   {"type": "set", "sample_fps": 8}  or  {"type": "set", "window_s": 2}
Server -> laptop (text, JSON)
  {"type": "state", "sample_fps", "window_s", "model", "report_dir"}
    report_dir: where the report of this session is written on kiserver (relative path)
  {"type": "call", "call_id", "action", "object", "confidence", "latency_ms", "num_frames",
   "voted"}
    voted: false for an action answer below MIN_ACTION_CONFIDENCE (and for error / unknown)
  {"type": "display", "action", "object", "confidence", "motion", "segment"}
    action: "pause" when there is no motion or the label is none
    segment: the finished action {"action", "object", "confidence", "start", "end",
             "duration_s", "deciding_call_id", ...} or null
  {"type": "sample", "action", "start", "slot", "replaced_start"}
    the finished action with this start time is in the report sample now (slot 1..k of its
    label); replaced_start: start time of the action it replaced, or null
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
