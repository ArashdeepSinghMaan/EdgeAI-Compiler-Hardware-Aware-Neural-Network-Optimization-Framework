// Compare naive / cache-blocked / (optional) AVX2 GEMM.
// Usage: bench_gemm [M] [N] [K] [warmup] [iters]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "edgeai/kernels/gemm.hpp"
#include "edgeai/profiling/latency.hpp"

using namespace edgeai;

static void Report(const char* name, const profiling::LatencyStats& s, double gflop) {
    std::printf("%-12s mean %8.3f ms  p50 %8.3f  p95 %8.3f  p99 %8.3f  %7.2f GFLOP/s\n", name,
                s.mean_ms, s.p50_ms, s.p95_ms, s.p99_ms, gflop / (s.mean_ms / 1000.0));
}

int main(int argc, char** argv) {
    const std::size_t M = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 256;
    const std::size_t N = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 256;
    const std::size_t K = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 256;
    const int warmup = argc > 4 ? std::atoi(argv[4]) : 3;
    const int iters = argc > 5 ? std::atoi(argv[5]) : 10;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> A(M * K), B(K * N), C(M * N);
    for (auto& v : A) v = dist(rng);
    for (auto& v : B) v = dist(rng);

    const double gflop = 2.0 * M * N * K / 1e9;
    std::printf("GEMM M=%zu N=%zu K=%zu  warmup=%d iters=%d\n", M, N, K, warmup, iters);

    Report("naive", profiling::Measure([&] { kernels::GemmNaive(A.data(), B.data(), C.data(), M, N, K); }, warmup, iters), gflop);
    Report("blocked", profiling::Measure([&] { kernels::GemmBlocked(A.data(), B.data(), C.data(), M, N, K); }, warmup, iters), gflop);
#if defined(EDGEAI_HAS_AVX2)
    Report("avx2", profiling::Measure([&] { kernels::GemmAvx2(A.data(), B.data(), C.data(), M, N, K); }, warmup, iters), gflop);
#endif
    return 0;
}
