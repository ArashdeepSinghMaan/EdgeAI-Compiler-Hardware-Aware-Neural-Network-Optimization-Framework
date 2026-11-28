#pragma once

#include "edgeai/optimizer/pass.hpp"

namespace edgeai::passes {

/// Removes nodes whose outputs do not (transitively) reach any graph output.
class DeadNodeElimination final : public optimizer::Pass {
public:
    std::string Name() const override { return "DeadNodeElimination"; }
    bool Run(ir::Graph& graph) override;
};

}  // namespace edgeai::passes
