"""Memory tracking utilities for CPU RSS and CUDA peak VRAM."""

from __future__ import annotations

import os
import tracemalloc
from dataclasses import dataclass

import psutil
import torch


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in megabytes."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def get_peak_memory_mb(device: torch.device | None = None) -> float:
    """Return peak memory usage in MB (CUDA max allocated if on CUDA, else process RSS)."""
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    return get_process_rss_mb()


@dataclass
class MemorySnapshot:
    """Captured memory statistics around an inference run."""

    rss_before_mb: float
    rss_after_mb: float
    rss_delta_mb: float
    peak_python_alloc_mb: float
    peak_cuda_mb: float = 0.0

    @property
    def peak_mb(self) -> float:
        """Primary peak metric: CUDA peak if non-zero, otherwise post-run RSS."""
        return self.peak_cuda_mb if self.peak_cuda_mb > 0 else self.rss_after_mb


class MemoryTracker:
    """Context manager measuring CPU RSS delta, Python allocations, and CUDA peak memory."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device
        self.snapshot: MemorySnapshot | None = None
        self._rss_before: float = 0.0
        self._started_tracemalloc: bool = False

    def __enter__(self) -> MemoryTracker:
        self._rss_before = get_process_rss_mb()
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._started_tracemalloc = True
        else:
            tracemalloc.reset_peak()

        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        _, peak_bytes = tracemalloc.get_traced_memory()
        if self._started_tracemalloc:
            tracemalloc.stop()

        rss_after = get_process_rss_mb()
        peak_cuda = 0.0
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            peak_cuda = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

        self.snapshot = MemorySnapshot(
            rss_before_mb=round(self._rss_before, 3),
            rss_after_mb=round(rss_after, 3),
            rss_delta_mb=round(max(0.0, rss_after - self._rss_before), 3),
            peak_python_alloc_mb=round(peak_bytes / (1024 * 1024), 3),
            peak_cuda_mb=round(peak_cuda, 3),
        )
