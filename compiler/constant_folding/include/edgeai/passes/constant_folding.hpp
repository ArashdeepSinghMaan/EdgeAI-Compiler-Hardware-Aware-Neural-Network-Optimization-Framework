#pragma once

#include "edgeai/optimizer/pass.hpp"

namespace edgeai::passes {

/// Marks nodes whose inputs are all constants as foldable and folds them.
/// Phase 2 TODO: evaluate folded nodes with the scalar CPU backend and store the
/// resulting initializer data. Currently this pass only propagates constness
/// metadata so downstream passes can reason about it.
class ConstantFolding final : public optimizer::Pass {
public:
    std::string Name() const override { return "ConstantFolding"; }
    bool Run(ir::Graph& graph) override;
};

}  // namespace edgeai::passes
