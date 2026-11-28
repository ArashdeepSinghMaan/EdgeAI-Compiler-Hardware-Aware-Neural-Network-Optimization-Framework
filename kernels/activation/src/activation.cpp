#include "edgeai/kernels/activation.hpp"

#include <algorithm>
#include <cmath>

namespace edgeai::kernels {

void Relu(const float* in, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) out[i] = in[i] > 0.0f ? in[i] : 0.0f;
}

void Sigmoid(const float* in, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) out[i] = 1.0f / (1.0f + std::exp(-in[i]));
}

void Softmax(const float* in, float* out, std::size_t n) {
    if (n == 0) return;
    const float max_v = *std::max_element(in, in + n);
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = std::exp(in[i] - max_v);
        sum += out[i];
    }
    for (std::size_t i = 0; i < n; ++i) out[i] /= sum;
}

}  // namespace edgeai::kernels
