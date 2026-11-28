"""Reference affine INT8 quantization (mirrors quantization/int8 in C++)."""
from __future__ import annotations

import numpy as np

QMIN, QMAX = -128, 127


def asymmetric_params(min_val: float, max_val: float) -> tuple[float, int]:
    min_val, max_val = min(min_val, 0.0), max(max_val, 0.0)
    rng = max_val - min_val
    scale = rng / (QMAX - QMIN) if rng > 0 else 1.0
    zp = int(np.clip(round(QMIN - min_val / scale), QMIN, QMAX))
    return scale, zp


def quantize(x: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return np.clip(np.round(x / scale) + zp, QMIN, QMAX).astype(np.int8)


def dequantize(q: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return (q.astype(np.int32) - zp).astype(np.float32) * np.float32(scale)
