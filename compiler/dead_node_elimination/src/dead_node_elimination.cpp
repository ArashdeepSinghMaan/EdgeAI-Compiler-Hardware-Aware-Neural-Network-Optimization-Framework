#include "edgeai/passes/dead_node_elimination.hpp"

#include <unordered_set>
#include <vector>

namespace edgeai::passes {

bool DeadNodeElimination::Run(ir::Graph& graph) {
    // Backward reachability from graph outputs.
    std::unordered_set<std::string> needed(graph.outputs().begin(), graph.outputs().end());
    std::unordered_set<ir::NodeId> live;
    std::vector<std::string> worklist(graph.outputs().begin(), graph.outputs().end());

    while (!worklist.empty()) {
        auto tensor = worklist.back();
        worklist.pop_back();
        auto producer = graph.Producer(tensor);
        if (producer == ir::kInvalidNode || !live.insert(producer).second) continue;
        for (const auto& in : graph.node(producer).inputs) {
            if (needed.insert(in).second) worklist.push_back(in);
        }
    }

    bool changed = false;
    for (auto& n : graph.mutable_nodes()) {
        if (!n.removed && !live.count(n.id)) {
            n.removed = true;
            changed = true;
        }
    }
    return changed;
}

}  // namespace edgeai::passes
