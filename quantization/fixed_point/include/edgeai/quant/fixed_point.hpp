#pragma once

#include <cstdint>
#include <vector>

namespace edgeai::quant {

/// Q-format helpers. Q(m.n): n fractional bits.
std::int32_t ToFixed(float x, int frac_bits);
float FromFixed(std::int32_t q, int frac_bits);

/// INT8 x INT8 dot product with INT32 accumulation (no overflow for len <= 2^16).
std::int32_t DotInt8(const std::int8_t* a, const std::int8_t* b, std::size_t len);

/// Requantize an INT32 accumulator to INT8 with a fixed-point multiplier
/// (gemmlowp-style): out = clamp(round(acc * multiplier / 2^31 >> shift) + zp).
std::int8_t Requantize(std::int32_t acc, std::int32_t multiplier, int shift, std::int32_t zp);

/// Decompose a real multiplier in (0, 1) into (int32 multiplier, right shift).
void QuantizeMultiplier(double real_multiplier, std::int32_t* multiplier, int* shift);

}  // namespace edgeai::quant
