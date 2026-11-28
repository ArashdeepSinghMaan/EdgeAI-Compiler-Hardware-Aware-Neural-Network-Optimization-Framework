#pragma once

#include "edgeai/ir/tensor_info.hpp"
#include "edgeai/optimizer/pass.hpp"

namespace edgeai::passes {

/// Phase 2/3: choose per-backend preferred layout (NCHW vs NHWC), insert
/// Transpose nodes at boundaries and cancel adjacent inverse transposes.
class LayoutOptimizer final : public optimizer::Pass {
public:
    explicit LayoutOptimizer(ir::Layout target) : target_(target) {}
    std::string Name() const override { return "LayoutOptimizer"; }
    bool Run(ir::Graph& /*graph*/) override { return false; }  // TODO(phase-3)

private:
    ir::Layout target_;
};

}  // namespace edgeai::passes
