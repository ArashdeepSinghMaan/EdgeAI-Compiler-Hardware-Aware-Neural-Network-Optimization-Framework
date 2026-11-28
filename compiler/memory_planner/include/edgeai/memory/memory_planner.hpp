#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "edgeai/ir/graph.hpp"

namespace edgeai::memory {

struct TensorLifetime {
    std::string tensor;
    int first_use = 0;  ///< Step index (in topological order) of the producer.
    int last_use = 0;   ///< Step index of the final consumer.
    std::int64_t size_bytes = 0;
};

struct MemoryPlan {
    std::unordered_map<std::string, std::int64_t> offsets;  ///< Arena offset per tensor.
    std::int64_t arena_size = 0;     ///< Bytes needed with buffer reuse.
    std::int64_t naive_size = 0;     ///< Bytes needed with one buffer per tensor.
    std::vector<TensorLifetime> lifetimes;
};

/// Computes tensor lifetimes over the topological order and assigns arena
/// offsets with a greedy-by-size first-fit allocator. Graph inputs, outputs
/// and constants are excluded (they live in externally managed buffers).
MemoryPlan PlanMemory(const ir::Graph& graph, std::int64_t alignment = 64);

}  // namespace edgeai::memory
