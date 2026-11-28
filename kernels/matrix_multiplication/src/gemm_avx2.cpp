#include <immintrin.h>

#include <algorithm>
#include <cstring>

#include "edgeai/kernels/gemm.hpp"

namespace edgeai::kernels {

void GemmAvx2(const float* A, const float* B, float* C, std::size_t M, std::size_t N,
              std::size_t K) {
    constexpr std::size_t kBlock = 64;
    std::memset(C, 0, M * N * sizeof(float));
#if defined(EDGEAI_HAS_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t i0 = 0; i0 < M; i0 += kBlock) {
        const std::size_t i_end = std::min(i0 + kBlock, M);
        for (std::size_t k0 = 0; k0 < K; k0 += kBlock) {
            const std::size_t k_end = std::min(k0 + kBlock, K);
            for (std::size_t i = i0; i < i_end; ++i) {
                float* c_row = C + i * N;
                for (std::size_t k = k0; k < k_end; ++k) {
                    const __m256 a = _mm256_set1_ps(A[i * K + k]);
                    const float* b_row = B + k * N;
                    std::size_t j = 0;
                    for (; j + 8 <= N; j += 8) {
                        __m256 c = _mm256_loadu_ps(c_row + j);
                        c = _mm256_fmadd_ps(a, _mm256_loadu_ps(b_row + j), c);
                        _mm256_storeu_ps(c_row + j, c);
                    }
                    for (; j < N; ++j) c_row[j] += A[i * K + k] * b_row[j];
                }
            }
        }
    }
}

}  // namespace edgeai::kernels
