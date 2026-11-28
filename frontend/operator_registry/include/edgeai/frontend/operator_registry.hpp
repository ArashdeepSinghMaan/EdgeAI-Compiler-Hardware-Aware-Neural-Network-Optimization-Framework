#pragma once

#include <string>
#include <vector>

namespace edgeai::frontend {

struct OperatorSchema {
    std::string op_type;
    int min_inputs;
    int max_inputs;
    int num_outputs;
    std::string description;
};

/// Phase 1 supported ONNX operator subset.
const std::vector<OperatorSchema>& SupportedOperators();

bool IsSupported(const std::string& op_type);

}  // namespace edgeai::frontend
