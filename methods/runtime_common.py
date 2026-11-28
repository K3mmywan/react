from __future__ import annotations

import subprocess
import os
import threading
import time
from statistics import median
from typing import Callable


class NvmlDeltaSampler:
    """Sample process-external GPU allocation at the protocol's 5 ms cadence."""

    def __init__(self, interval_s: float = 0.005) -> None:
        self.interval_s = interval_s
        self.values: list[int] = []
        self.baseline: int | None = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
            self.handle = (pynvml.nvmlDeviceGetHandleByIndex(int(visible)) if visible.isdigit()
                           else pynvml.nvmlDeviceGetHandleByUUID(visible))
        except Exception:
            self.handle = None

    def read_mib(self) -> int | None:
        if self.handle is not None:
            try:
                import pynvml
                return int(pynvml.nvmlDeviceGetMemoryInfo(self.handle).used // 1024**2)
            except Exception:
                pass
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL,
            )
            return int(output.strip().splitlines()[0])
        except Exception:
            return None

    def _loop(self) -> None:
        while not self.stop.is_set():
            value = self.read_mib()
            if value is not None:
                self.values.append(value)
            self.stop.wait(self.interval_s)

    def __enter__(self) -> "NvmlDeltaSampler":
        self.baseline = self.read_mib()
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set(); self.thread.join()

    def delta_gb(self) -> float:
        if self.baseline is None or not self.values:
            return 0.0
        return max(0, max(self.values) - self.baseline) * 1024**2 / 1e9


def runtime_measure(load_and_first: Callable, draw: Callable, cameras: list) -> dict:
    import torch

    torch.zeros(1, device="cuda")
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    with NvmlDeltaSampler() as sampler:
        start = time.perf_counter()
        model, first = load_and_first()
        torch.cuda.synchronize()
        csl_s = time.perf_counter() - start
    memory_gb = sampler.delta_gb()
    with torch.no_grad():
        for index in range(10):
            draw(model, cameras[index % len(cameras)])
    torch.cuda.synchronize()
    throughput_start = time.perf_counter()
    with torch.no_grad():
        for camera in cameras:
            draw(model, camera)
    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - throughput_start
    elapsed_ms = elapsed_s * 1000.0
    return {
        "csl_s": csl_s, "memory_gb": memory_gb, "fps": 1000.0 * len(cameras) / elapsed_ms,
        "wall_ms_per_frame": elapsed_ms / len(cameras), "first_frame_shape": list(first.shape),
        "memory_definition": "NVML incremental peak in exact CSL window",
        "fps_definition": "wall-clock throughput of complete render() calls with CUDA synchronization at loop boundaries",
    }


def medians(records: list[dict]) -> dict:
    return {key: median(float(row[key]) for row in records) for key in ("csl_s", "memory_gb", "fps")}
