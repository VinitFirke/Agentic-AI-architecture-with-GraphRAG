"""GPU numbers for the laptop's GPU panel (feature 08).

NVML (nvidia-ml-py) gives the GPU name, utilization and the memory of each process; only the
processes of our own Linux user count as "ours" (the GPU is shared with other users). vLLM's
/metrics gives the share of its KV cache that is in use. Never raises: a value that cannot be
read is None, and the first error is in "error".
"""

from __future__ import annotations

import getpass
import os
import urllib.request

import psutil

KV_METRIC = "vllm:kv_cache_usage_perc"
MB = 1024 * 1024


class GpuMonitor:
    def __init__(self, index: int, metrics_url: str) -> None:
        self.index = index
        self.metrics_url = metrics_url
        self.user = getpass.getuser()
        self._nvml = None
        self._handle = None
        self.name: str | None = None
        self.init_error: str | None = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self.name = name.decode() if isinstance(name, bytes) else name
        except Exception as err:  # no NVML, no GPU, no driver
            self.init_error = f"NVML: {type(err).__name__}: {err}"

    def read(self) -> dict:
        stats: dict = {
            "gpu_index": self.index,
            "gpu_name": self.name,
            "util_pct": None,
            "mem_total_mb": None,
            "mem_used_mb": None,  # all processes, all users
            "ours_mb": None,  # processes of our Linux user (vLLM engine, this server)
            "ours_pids": [],
            "kv_cache_pct": None,
            "error": self.init_error,
        }
        if self._nvml is not None:
            try:
                self._read_nvml(stats)
            except Exception as err:
                stats["error"] = f"NVML: {type(err).__name__}: {err}"
        try:
            stats["kv_cache_pct"] = self._read_kv_cache()
        except OSError as err:
            stats["error"] = stats["error"] or f"vLLM metrics: {err}"
        return stats

    def _read_nvml(self, stats: dict) -> None:
        nvml, handle = self._nvml, self._handle
        stats["util_pct"] = nvml.nvmlDeviceGetUtilizationRates(handle).gpu
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        stats["mem_total_mb"] = round(memory.total / MB)
        stats["mem_used_mb"] = round(memory.used / MB)
        ours, pids = 0, []
        for proc in nvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if not self._is_ours(proc.pid):
                continue
            pids.append(proc.pid)
            ours += proc.usedGpuMemory or 0  # None when the driver hides it
        stats["ours_mb"] = round(ours / MB)
        stats["ours_pids"] = pids

    def _is_ours(self, pid: int) -> bool:
        if pid == os.getpid():
            return True
        try:
            return psutil.Process(pid).username() == self.user
        except psutil.Error:
            return False

    def _read_kv_cache(self) -> float | None:
        """Largest KV-cache use of all engines, in percent; None if vLLM has no such metric."""
        with urllib.request.urlopen(self.metrics_url, timeout=1) as response:
            text = response.read().decode("utf-8", "replace")
        values = [
            float(line.rsplit(" ", 1)[1])
            for line in text.splitlines()
            if line.startswith(KV_METRIC + "{") or line.startswith(KV_METRIC + " ")
        ]
        return round(max(values) * 100, 1) if values else None

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
