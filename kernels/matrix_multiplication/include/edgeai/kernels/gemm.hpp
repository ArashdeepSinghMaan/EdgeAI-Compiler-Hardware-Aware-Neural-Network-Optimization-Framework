#pragma once

#include <cstddef>

namespace edgeai::kernels {

/// Row-major C[M x N] = A[M x K] * B[K x N]. C is overwritten.

/// Variant 1: textbook i-j-k triple loop (reference implementation).
void GemmNaive(const float* A, const float* B, float* C, std::size_t M, std::size_t N,
               std::size_t K);

/// Variant 2: i-k-j loop order with cache blocking over M, N and K.
void GemmBlocked(const float* A, const float* B, float* C, std::size_t M, std::size_t N,
                 std::size_t K, std::size_t block = 64);

#if defined(EDGEAI_HAS_AVX2)
/// Variant 3: cache-blocked + AVX2/FMA inner kernel.
void GemmAvx2(const float* A, const float* B, float* C, std::size_t M, std::size_t N,
              std::size_t K);
#endif

}  // namespace edgeai::kernels
