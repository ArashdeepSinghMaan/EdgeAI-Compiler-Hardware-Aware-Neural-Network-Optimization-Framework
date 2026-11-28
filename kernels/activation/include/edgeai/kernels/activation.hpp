#pragma once

#include <cstddef>

namespace edgeai::kernels {

void Relu(const float* in, float* out, std::size_t n);
void Sigmoid(const float* in, float* out, std::size_t n);
/// Numerically stable softmax over a contiguous vector of length n.
void Softmax(const float* in, float* out, std::size_t n);

}  // namespace edgeai::kernels
