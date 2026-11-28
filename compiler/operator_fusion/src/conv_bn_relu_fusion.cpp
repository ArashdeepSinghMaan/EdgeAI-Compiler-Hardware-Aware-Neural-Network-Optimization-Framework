#include "edgeai/passes/conv_bn_relu_fusion.hpp"

#include <algorithm>

namespace edgeai::passes {
namespace {

bool IsGraphOutput(const ir::Graph& g, const std::string& t) {
    return std::find(g.outputs().begin(), g.outputs().end(), t) != g.outputs().end();
}

/// Returns the single consumer of `tensor` if it has op_type `op`, else kInvalidNode.
ir::NodeId SoleConsumerOfType(const ir::Graph& g, const std::string& tensor,
                              const std::string& op) {
    if (IsGraphOutput(g, tensor)) return ir::kInvalidNode;
    auto consumers = g.Consumers(tensor);
    if (consumers.size() != 1) return ir::kInvalidNode;
    return g.node(consumers[0]).op_type == op ? consumers[0] : ir::kInvalidNode;
}

}  // namespace

bool ConvBnReluFusion::Run(ir::Graph& graph) {
    bool changed = false;
    for (std::size_t i = 0; i < graph.nodes().size(); ++i) {
        auto& conv = graph.mutable_nodes()[i];
        if (conv.removed || conv.op_type != "Conv" || conv.outputs.size() != 1) continue;

        auto bn_id = SoleConsumerOfType(graph, conv.outputs[0], "BatchNormalization");
        if (bn_id == ir::kInvalidNode) continue;
        auto& bn = graph.node(bn_id);

        // Fused node keeps Conv inputs and appends BN parameters (scale, B, mean, var).
        conv.inputs.insert(conv.inputs.end(), bn.inputs.begin() + 1, bn.inputs.end());
        conv.op_type = "FusedConvBn";
        conv.outputs = bn.outputs;
        bn.removed = true;

        auto relu_id = SoleConsumerOfType(graph, conv.outputs[0], "Relu");
        if (relu_id != ir::kInvalidNode) {
            auto& relu = graph.node(relu_id);
            conv.op_type = "FusedConvBnRelu";
            conv.outputs = relu.outputs;
            relu.removed = true;
        }
        conv.name += "_fused";
        changed = true;
    }
    return changed;
}

}  // namespace edgeai::passes
