#include "edgeai/passes/constant_folding.hpp"

namespace edgeai::passes {

bool ConstantFolding::Run(ir::Graph& graph) {
    bool changed = false;
    for (auto& n : graph.mutable_nodes()) {
        if (n.removed || n.inputs.empty()) continue;
        bool all_const = true;
        for (const auto& in : n.inputs) {
            auto t = graph.tensor(in);
            if (!t || !t->is_constant) {
                all_const = false;
                break;
            }
        }
        if (!all_const) continue;
        for (const auto& out : n.outputs) {
            auto* t = graph.mutable_tensor(out);
            if (t && !t->is_constant) {
                t->is_constant = true;
                changed = true;
            }
        }
        // TODO(phase-2): evaluate node, attach data, mark node removed.
    }
    return changed;
}

}  // namespace edgeai::passes
