#include "edgeai/analysis/topological_sort.hpp"

#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace edgeai::analysis {

std::vector<ir::NodeId> TopologicalSort(const ir::Graph& graph) {
    const auto& nodes = graph.nodes();

    // Map each tensor to the node that produces it.
    std::unordered_map<std::string, ir::NodeId> producer;
    for (const auto& n : nodes) {
        if (n.removed) continue;
        for (const auto& out : n.outputs) producer[out] = n.id;
    }

    std::unordered_map<ir::NodeId, int> in_degree;
    std::unordered_map<ir::NodeId, std::vector<ir::NodeId>> successors;
    std::size_t live = 0;
    for (const auto& n : nodes) {
        if (n.removed) continue;
        ++live;
        in_degree.emplace(n.id, 0);
        for (const auto& in : n.inputs) {
            auto it = producer.find(in);
            if (it == producer.end()) continue;  // graph input or constant
            successors[it->second].push_back(n.id);
            ++in_degree[n.id];
        }
    }

    // Seed with nodes in original order for deterministic output.
    std::queue<ir::NodeId> ready;
    for (const auto& n : nodes) {
        if (!n.removed && in_degree[n.id] == 0) ready.push(n.id);
    }

    std::vector<ir::NodeId> order;
    order.reserve(live);
    while (!ready.empty()) {
        auto id = ready.front();
        ready.pop();
        order.push_back(id);
        for (auto succ : successors[id]) {
            if (--in_degree[succ] == 0) ready.push(succ);
        }
    }

    if (order.size() != live) {
        throw std::runtime_error("TopologicalSort: graph '" + graph.name() + "' contains a cycle");
    }
    return order;
}

}  // namespace edgeai::analysis
