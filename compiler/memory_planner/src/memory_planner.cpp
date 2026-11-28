#include "edgeai/memory/memory_planner.hpp"

#include <algorithm>
#include <unordered_set>

#include "edgeai/analysis/topological_sort.hpp"

namespace edgeai::memory {
namespace {

std::int64_t AlignUp(std::int64_t v, std::int64_t a) { return (v + a - 1) / a * a; }

struct Placed {
    std::int64_t offset, size;
    int first, last;
};

bool Overlaps(int a0, int a1, int b0, int b1) { return a0 <= b1 && b0 <= a1; }

}  // namespace

MemoryPlan PlanMemory(const ir::Graph& graph, std::int64_t alignment) {
    MemoryPlan plan;
    const auto order = analysis::TopologicalSort(graph);

    std::unordered_set<std::string> external(graph.inputs().begin(), graph.inputs().end());
    external.insert(graph.outputs().begin(), graph.outputs().end());

    std::unordered_map<std::string, TensorLifetime> lt;
    for (int step = 0; step < static_cast<int>(order.size()); ++step) {
        const auto& n = graph.node(order[step]);
        for (const auto& out : n.outputs) {
            auto info = graph.tensor(out);
            if (external.count(out) || !info || info->is_constant) continue;
            const auto bytes = info->SizeInBytes();
            if (bytes <= 0) continue;
            lt[out] = {out, step, step, AlignUp(bytes, alignment)};
        }
        for (const auto& in : n.inputs) {
            auto it = lt.find(in);
            if (it != lt.end()) it->second.last_use = step;
        }
    }

    for (auto& [_, l] : lt) {
        plan.lifetimes.push_back(l);
        plan.naive_size += l.size_bytes;
    }
    // Greedy by size (largest first), first-fit into gaps of non-overlapping lifetimes.
    std::sort(plan.lifetimes.begin(), plan.lifetimes.end(),
              [](const auto& a, const auto& b) {
                  return a.size_bytes != b.size_bytes ? a.size_bytes > b.size_bytes
                                                      : a.tensor < b.tensor;
              });

    std::vector<Placed> placed;
    for (const auto& l : plan.lifetimes) {
        std::vector<Placed> conflicts;
        for (const auto& p : placed) {
            if (Overlaps(l.first_use, l.last_use, p.first, p.last)) conflicts.push_back(p);
        }
        std::sort(conflicts.begin(), conflicts.end(),
                  [](const Placed& a, const Placed& b) { return a.offset < b.offset; });
        std::int64_t offset = 0;
        for (const auto& c : conflicts) {
            if (offset + l.size_bytes <= c.offset) break;
            offset = std::max(offset, c.offset + c.size);
        }
        placed.push_back({offset, l.size_bytes, l.first_use, l.last_use});
        plan.offsets[l.tensor] = offset;
        plan.arena_size = std::max(plan.arena_size, offset + l.size_bytes);
    }
    return plan;
}

}  // namespace edgeai::memory
