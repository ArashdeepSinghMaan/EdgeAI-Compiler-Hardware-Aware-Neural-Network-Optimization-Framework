#pragma once

#include "edgeai/ir/graph.hpp"

namespace edgeai::frontend {

/// Propagates shapes/dtypes for element-wise and activation ops.
/// Phase 1 TODO: Conv, Pool, MatMul/Gemm, Reshape, Transpose, Concat.
/// Returns the number of tensors whose shape was newly inferred.
int InferShapes(ir::Graph& graph);

}  // namespace edgeai::frontend
