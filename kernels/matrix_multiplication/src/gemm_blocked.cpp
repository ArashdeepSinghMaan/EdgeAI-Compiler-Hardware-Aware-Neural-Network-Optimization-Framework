#include <algorithm>
#include <cstring>

#include "edgeai/kernels/gemm.hpp"

namespace edgeai::kernels {

void GemmBlocked(const float* A, const float* B, float* C, std::size_t M, std::size_t N,
                 std::size_t K, std::size_t block) {
    std::memset(C, 0, M * N * sizeof(float));
#if defined(EDGEAI_HAS_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t i0 = 0; i0 < M; i0 += block) {
        const std::size_t i_end = std::min(i0 + block, M);
        for (std::size_t k0 = 0; k0 < K; k0 += block) {
            const std::size_t k_end = std::min(k0 + block, K);
            for (std::size_t j0 = 0; j0 < N; j0 += block) {
                const std::size_t j_end = std::min(j0 + block, N);
                for (std::size_t i = i0; i < i_end; ++i) {
                    for (std::size_t k = k0; k < k_end; ++k) {
                        const float a = A[i * K + k];
                        const float* b_row = B + k * N;
                        float* c_row = C + i * N;
                        for (std::size_t j = j0; j < j_end; ++j) c_row[j] += a * b_row[j];
                    }
                }
            }
        }
    }
}

}  // namespace edgeai::kernels
