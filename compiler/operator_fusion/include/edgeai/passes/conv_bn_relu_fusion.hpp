#pragma once

#include "edgeai/optimizer/pass.hpp"

namespace edgeai::passes {

/// Fuses Conv -> BatchNormalization -> Relu chains into a single
/// "FusedConvBnRelu" node when each intermediate has exactly one consumer
/// and is not a graph output. Conv -> BatchNormalization is fused as "FusedConvBn".
///
/// Weight folding (W' = W * gamma / sqrt(var + eps), b' = ...) is performed
/// at lowering time; this pass rewrites graph structure only.
class ConvBnReluFusion final : public optimizer::Pass {
public:
    std::string Name() const override { return "ConvBnReluFusion"; }
    bool Run(ir::Graph& graph) override;
};

}  // namespace edgeai::passes
