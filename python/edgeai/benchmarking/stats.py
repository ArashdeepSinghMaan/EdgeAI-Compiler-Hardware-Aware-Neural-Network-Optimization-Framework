"""Latency statistics and optimization-analysis formulas from the methodology spec."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np


@dataclass
class LatencyStats:
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    fps: float
    iterations: int

    def as_dict(self) -> dict:
        return asdict(self)


def measure(fn: Callable[[], None], warmup: int = 10, iterations: int = 100) -> LatencyStats:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    s = np.asarray(samples)
    mean = float(s.mean())
    return LatencyStats(mean, *(float(np.percentile(s, p)) for p in (50, 90, 95, 99)),
                        fps=1000.0 / mean if mean else 0.0, iterations=iterations)


def latency_improvement(baseline: float, optimized: float) -> float:
    return (baseline - optimized) / baseline * 100.0


def memory_reduction(baseline: float, optimized: float) -> float:
    return (baseline - optimized) / baseline * 100.0


def throughput_improvement(baseline_fps: float, optimized_fps: float) -> float:
    return (optimized_fps - baseline_fps) / baseline_fps * 100.0


def speedup(baseline: float, optimized: float) -> float:
    return baseline / optimized
