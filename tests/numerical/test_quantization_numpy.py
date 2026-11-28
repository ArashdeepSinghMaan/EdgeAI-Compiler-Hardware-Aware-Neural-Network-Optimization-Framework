"""Numerical checks for the Python quantization utilities."""
import numpy as np

from edgeai.quantization.affine import asymmetric_params, dequantize, quantize


def test_roundtrip_error_bounded():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, size=10_000).astype(np.float32)
    scale, zp = asymmetric_params(float(x.min()), float(x.max()))
    x_hat = dequantize(quantize(x, scale, zp), scale, zp)
    assert np.max(np.abs(x - x_hat)) <= scale / 2 + 1e-6


def test_zero_exact():
    scale, zp = asymmetric_params(-1.3, 4.7)
    assert dequantize(quantize(np.array([0.0]), scale, zp), scale, zp)[0] == 0.0
