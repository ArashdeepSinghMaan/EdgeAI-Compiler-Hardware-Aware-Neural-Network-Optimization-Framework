#pragma once

#include <cstdint>
#include <vector>

namespace edgeai::quant {

struct QuantParams {
    float scale = 1.0f;
    std::int32_t zero_point = 0;
    std::int32_t qmin = -128;
    std::int32_t qmax = 127;
};

/// Asymmetric min/max calibration for signed INT8.
QuantParams ComputeAsymmetricParams(float min_val, float max_val);

/// Symmetric calibration (zero_point = 0), typical for weights.
QuantParams ComputeSymmetricParams(float abs_max);

/// q = clamp(round(x / scale) + zero_point, qmin, qmax)
std::int8_t Quantize(float x, const QuantParams& p);

/// x = (q - zero_point) * scale
float Dequantize(std::int8_t q, const QuantParams& p);

std::vector<std::int8_t> QuantizeTensor(const std::vector<float>& x, const QuantParams& p);
std::vector<float> DequantizeTensor(const std::vector<std::int8_t>& q, const QuantParams& p);

}  // namespace edgeai::quant
