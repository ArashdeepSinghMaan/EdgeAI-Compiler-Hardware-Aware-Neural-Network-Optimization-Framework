#pragma once

#include <vector>

#include "edgeai/ir/graph.hpp"

namespace edgeai::analysis {

/// Kahn's algorithm over live nodes. Returns node ids in a valid execution order.
/// Throws std::runtime_error if the graph contains a cycle.
std::vector<ir::NodeId> TopologicalSort(const ir::Graph& graph);

}  // namespace edgeai::analysis
