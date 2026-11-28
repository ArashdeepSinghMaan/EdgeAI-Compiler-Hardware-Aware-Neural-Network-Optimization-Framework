#include "edgeai/frontend/shape_inference.hpp"

#include <set>
#include <string>

#include "edgeai/analysis/topological_sort.hpp"

namespace edgeai::frontend {

int InferShapes(ir::Graph& graph) {
    static const std::set<std::string> kShapePreserving = {
        "Relu", "Sigmoid", "Softmax", "BatchNormalization", "Add", "Mul"};

    int inferred = 0;
    for (auto id : analysis::TopologicalSort(graph)) {
        const auto& n = graph.node(id);
        if (!kShapePreserving.count(n.op_type) || n.inputs.empty() || n.outputs.empty()) continue;
        auto in = graph.tensor(n.inputs[0]);
        if (!in || in->shape.empty()) continue;
        auto* out = graph.mutable_tensor(n.outputs[0]);
        if (!out) {
            ir::TensorInfo t;
            t.name = n.outputs[0];
            graph.AddTensor(t);
            out = graph.mutable_tensor(n.outputs[0]);
        }
        if (out->shape.empty()) {
            out->shape = in->shape;
            if (out->dtype == ir::DataType::kUnknown) out->dtype = in->dtype;
            out->layout = in->layout;
            ++inferred;
        }
    }
    return inferred;
}

}  // namespace edgeai::frontend
