#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <numeric>
#include <vector>

namespace edgeai::profiling {

struct LatencyStats {
    double mean_ms = 0, p50_ms = 0, p90_ms = 0, p95_ms = 0, p99_ms = 0, min_ms = 0, max_ms = 0;
    double fps = 0;
    int iterations = 0;
};

inline double Percentile(std::vector<double> sorted, double pct) {
    if (sorted.empty()) return 0.0;
    const double rank = pct / 100.0 * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(rank));
    const auto hi = static_cast<std::size_t>(std::ceil(rank));
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - static_cast<double>(lo));
}

/// Runs `fn` for `warmup` untimed iterations then `iterations` timed ones.
inline LatencyStats Measure(const std::function<void()>& fn, int warmup, int iterations) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    LatencyStats s;
    s.iterations = iterations;
    if (samples.empty()) return s;
    s.mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    s.p50_ms = Percentile(samples, 50);
    s.p90_ms = Percentile(samples, 90);
    s.p95_ms = Percentile(samples, 95);
    s.p99_ms = Percentile(samples, 99);
    s.min_ms = samples.front();
    s.max_ms = samples.back();
    s.fps = s.mean_ms > 0 ? 1000.0 / s.mean_ms : 0.0;
    return s;
}

}  // namespace edgeai::profiling
