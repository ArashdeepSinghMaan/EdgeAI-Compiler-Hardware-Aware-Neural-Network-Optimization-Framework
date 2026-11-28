#include "edgeai/quant/fixed_point.hpp"

#include <algorithm>
#include <cmath>

namespace edgeai::quant {

std::int32_t ToFixed(float x, int frac_bits) {
    return static_cast<std::int32_t>(std::lround(std::ldexp(x, frac_bits)));
}

float FromFixed(std::int32_t q, int frac_bits) {
    return std::ldexp(static_cast<float>(q), -frac_bits);
}

std::int32_t DotInt8(const std::int8_t* a, const std::int8_t* b, std::size_t len) {
    std::int32_t acc = 0;
    for (std::size_t i = 0; i < len; ++i) {
        acc += static_cast<std::int32_t>(a[i]) * static_cast<std::int32_t>(b[i]);
    }
    return acc;
}

void QuantizeMultiplier(double real_multiplier, std::int32_t* multiplier, int* shift) {
    if (real_multiplier <= 0.0) {
        *multiplier = 0;
        *shift = 0;
        return;
    }
    int exp = 0;
    const double q = std::frexp(real_multiplier, &exp);  // q in [0.5, 1)
    auto q_fixed = static_cast<std::int64_t>(std::llround(q * (1LL << 31)));
    if (q_fixed == (1LL << 31)) {
        q_fixed /= 2;
        ++exp;
    }
    *multiplier = static_cast<std::int32_t>(q_fixed);
    *shift = -exp;  // right shift
}

std::int8_t Requantize(std::int32_t acc, std::int32_t multiplier, int shift, std::int32_t zp) {
    const std::int64_t prod = static_cast<std::int64_t>(acc) * multiplier;
    const int total_shift = 31 + shift;
    const std::int64_t round = total_shift > 0 ? (1LL << (total_shift - 1)) : 0;
    const std::int64_t scaled = total_shift > 0 ? (prod + round) >> total_shift : prod;
    const auto out = static_cast<std::int32_t>(scaled) + zp;
    return static_cast<std::int8_t>(std::clamp(out, -128, 127));
}

}  // namespace edgeai::quant
