"""JSON Lines log of the VLM calls: one file per server run, one JSON object per line."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class LatencyLog:
    def __init__(self, log_dir: Path, prefix: str = "vlm_actions") -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = log_dir / f"{prefix}_{stamp}.jsonl"
        self._file = self.path.open("a", encoding="utf-8")
        self.calls = 0

    def write(self, record_type: str, **fields: Any) -> None:
        """Write one line and flush it, so nothing is lost on Ctrl+C."""
        if record_type == "call":
            self.calls += 1
        line = {"type": record_type, "time": datetime.now().astimezone().isoformat(), **fields}
        self._file.write(json.dumps(line, default=str) + "\n")
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self.write("run_end", calls=self.calls)
            self._file.close()
