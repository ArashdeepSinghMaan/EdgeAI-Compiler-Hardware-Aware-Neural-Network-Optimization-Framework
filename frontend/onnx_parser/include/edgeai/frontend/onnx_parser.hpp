#pragma once

#include <string>

#include "edgeai/ir/graph.hpp"

namespace edgeai::frontend {

/// Load an ONNX model into the IR. Available when built with EDGEAI_ENABLE_ONNX=ON.
/// The Python frontend (python/edgeai/frontend/onnx_loader.py) is the Phase 1 path.
ir::Graph LoadOnnx(const std::string& path);

}  // namespace edgeai::frontend
