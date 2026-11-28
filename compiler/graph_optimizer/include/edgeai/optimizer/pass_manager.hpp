#pragma once

#include <memory>
#include <string>
#include <vector>

#include "edgeai/optimizer/pass.hpp"

namespace edgeai::optimizer {

struct PassResult {
    std::string pass_name;
    bool changed = false;
    std::size_t nodes_before = 0;
    std::size_t nodes_after = 0;
    double elapsed_ms = 0.0;
};

/// Runs a pipeline of passes, validating the graph after each one.
class PassManager {
public:
    void Add(std::unique_ptr<Pass> pass) { passes_.push_back(std::move(pass)); }

    /// Runs the pipeline repeatedly until a fixed point or `max_iterations`.
    std::vector<PassResult> Run(ir::Graph& graph, int max_iterations = 4);

private:
    std::vector<std::unique_ptr<Pass>> passes_;
};

}  // namespace edgeai::optimizer
