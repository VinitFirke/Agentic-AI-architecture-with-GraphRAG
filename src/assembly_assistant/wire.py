"""Messages between the laptop clients and the action servers (features 04 and 05).

Laptop -> server
  binary: 4-byte length + JSON header {"frame_id", "ts_ms"} + JPEG bytes
  text:   {"type": "toggle", "name": "gate" | "landmark_text"}
Server -> laptop (text, JSON)
  {"type": "state", "gate_enabled", "landmark_text", "model"}
  {"type": "frame", "frame_id", "hands", "gate_open", "speed"}
  {"type": "action", "call_id", "action", "latency_ms", "frame_now", "final_call", "parse_ok"}

Feature 05 (raw_action_app -> raw_client), same binary frame format
Server -> laptop (text, JSON)
  {"type": "action", "call_id", "action", "message", "key_frames", "num_frames", "latency_ms"}
  message: the sentence for an action, or null (none, unknown, error)
  key_frames: frame_id values of the saved key frames (empty list for none)
"""

from __future__ import annotations

import json
import struct

from assembly_assistant.station.hands.types import Hand

_LENGTH = struct.Struct(">I")


def pack_frame(frame_id: int, ts_ms: float, jpeg: bytes) -> bytes:
    header = json.dumps({"frame_id": frame_id, "ts_ms": ts_ms}).encode()
    return _LENGTH.pack(len(header)) + header + jpeg


def unpack_frame(data: bytes) -> tuple[int, float, bytes]:
    (length,) = _LENGTH.unpack_from(data)
    header = json.loads(data[_LENGTH.size : _LENGTH.size + length])
    return int(header["frame_id"]), float(header["ts_ms"]), data[_LENGTH.size + length :]


def hand_to_dict(hand: Hand) -> dict:
    return {
        "label": hand.label,
        "score": round(hand.score, 3),
        "points": [[round(x, 4), round(y, 4)] for x, y in hand.points],
    }


def hand_from_dict(data: dict) -> Hand:
    return Hand(
        label=data["label"],
        score=data["score"],
        points=[(x, y) for x, y in data["points"]],
    )
