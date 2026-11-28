#pragma once

#include <string>

#include "edgeai/ir/graph.hpp"

namespace edgeai::optimizer {

/// Base class for all graph transformation passes.
class Pass {
public:
    virtual ~Pass() = default;
    virtual std::string Name() const = 0;
    /// Apply the transformation in place. Returns true if the graph changed.
    virtual bool Run(ir::Graph& graph) = 0;
};

}  // namespace edgeai::optimizer
