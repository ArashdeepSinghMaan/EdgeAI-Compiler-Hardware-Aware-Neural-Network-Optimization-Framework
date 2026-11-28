// Native ONNX parser (enabled with -DEDGEAI_ENABLE_ONNX=ON).
#include "edgeai/frontend/onnx_parser.hpp"

#include <stdexcept>

namespace edgeai::frontend {

ir::Graph LoadOnnx(const std::string& path) {
    // TODO(phase-1): parse onnx::ModelProto, map initializers to constant
    // TensorInfo, map NodeProto -> ir::Node, AttributeProto -> ir::Attribute.
    throw std::runtime_error("LoadOnnx not yet implemented: " + path);
}

}  // namespace edgeai::frontend
