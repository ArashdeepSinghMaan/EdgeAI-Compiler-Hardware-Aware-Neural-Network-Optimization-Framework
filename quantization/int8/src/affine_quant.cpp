#include "edgeai/quant/affine_quant.hpp"

#include <algorithm>
#include <cmath>

namespace edgeai::quant {

QuantParams ComputeAsymmetricParams(float min_val, float max_val) {
    QuantParams p;
    // Range must include zero so that 0.0f is exactly representable.
    min_val = std::min(min_val, 0.0f);
    max_val = std::max(max_val, 0.0f);
    const float range = max_val - min_val;
    p.scale = range > 0.0f ? range / static_cast<float>(p.qmax - p.qmin) : 1.0f;
    const float zp = static_cast<float>(p.qmin) - min_val / p.scale;
    p.zero_point = std::clamp(static_cast<std::int32_t>(std::lround(zp)), p.qmin, p.qmax);
    return p;
}

QuantParams ComputeSymmetricParams(float abs_max) {
    QuantParams p;
    p.qmin = -127;  // restricted range keeps symmetry
    p.scale = abs_max > 0.0f ? abs_max / 127.0f : 1.0f;
    p.zero_point = 0;
    return p;
}

std::int8_t Quantize(float x, const QuantParams& p) {
    const auto q = static_cast<std::int32_t>(std::lround(x / p.scale)) + p.zero_point;
    return static_cast<std::int8_t>(std::clamp(q, p.qmin, p.qmax));
}

float Dequantize(std::int8_t q, const QuantParams& p) {
    return static_cast<float>(static_cast<std::int32_t>(q) - p.zero_point) * p.scale;
}

std::vector<std::int8_t> QuantizeTensor(const std::vector<float>& x, const QuantParams& p) {
    std::vector<std::int8_t> out(x.size());
    std::transform(x.begin(), x.end(), out.begin(), [&](float v) { return Quantize(v, p); });
    return out;
}

std::vector<float> DequantizeTensor(const std::vector<std::int8_t>& q, const QuantParams& p) {
    std::vector<float> out(q.size());
    std::transform(q.begin(), q.end(), out.begin(), [&](std::int8_t v) { return Dequantize(v, p); });
    return out;
}

}  // namespace edgeai::quant
