#pragma once

#include <cstddef>

namespace edgeai::kernels {

void Add(const float* a, const float* b, float* out, std::size_t n);
void Mul(const float* a, const float* b, float* out, std::size_t n);

}  // namespace edgeai::kernels
