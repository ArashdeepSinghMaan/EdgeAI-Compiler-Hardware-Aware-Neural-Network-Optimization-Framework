#include "edgeai/optimizer/pass_manager.hpp"

#include <chrono>
#include <stdexcept>

namespace edgeai::optimizer {

std::vector<PassResult> PassManager::Run(ir::Graph& graph, int max_iterations) {
    std::vector<PassResult> results;
    for (int iter = 0; iter < max_iterations; ++iter) {
        bool any_changed = false;
        for (auto& pass : passes_) {
            PassResult r;
            r.pass_name = pass->Name();
            r.nodes_before = graph.NumLiveNodes();
            const auto t0 = std::chrono::steady_clock::now();
            r.changed = pass->Run(graph);
            const auto t1 = std::chrono::steady_clock::now();
            r.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            graph.Compact();
            r.nodes_after = graph.NumLiveNodes();

            std::string err;
            if (!graph.Validate(&err)) {
                throw std::runtime_error("Pass '" + r.pass_name + "' produced invalid graph: " + err);
            }
            any_changed |= r.changed;
            results.push_back(r);
        }
        if (!any_changed) break;
    }
    return results;
}

}  // namespace edgeai::optimizer
