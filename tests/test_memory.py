"""Tests for CPU/CUDA memory tracking helpers."""

import torch

from llm_optimizer.utils.memory import MemoryTracker, get_peak_memory_mb


def test_memory_tracker_records_snapshot() -> None:
    device = torch.device("cpu")
    with MemoryTracker(device) as tracker:
        _ = [i for i in range(10000)]

    assert tracker.snapshot is not None
    assert tracker.snapshot.rss_before_mb > 0
    assert tracker.snapshot.rss_after_mb > 0
    assert tracker.snapshot.peak_python_alloc_mb >= 0
    assert get_peak_memory_mb(device) > 0
