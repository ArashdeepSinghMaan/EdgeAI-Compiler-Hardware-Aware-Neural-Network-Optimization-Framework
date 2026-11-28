#include "edgeai/frontend/operator_registry.hpp"

#include <algorithm>

namespace edgeai::frontend {

const std::vector<OperatorSchema>& SupportedOperators() {
    static const std::vector<OperatorSchema> kOps = {
        {"Conv", 2, 3, 1, "Convolution"},
        {"Relu", 1, 1, 1, "Activation"},
        {"Add", 2, 2, 1, "Element-wise addition"},
        {"Mul", 2, 2, 1, "Element-wise multiplication"},
        {"MatMul", 2, 2, 1, "Matrix multiplication"},
        {"Gemm", 2, 3, 1, "General matrix multiplication"},
        {"MaxPool", 1, 1, 1, "Maximum pooling"},
        {"AveragePool", 1, 1, 1, "Average pooling"},
        {"BatchNormalization", 5, 5, 1, "Feature normalization"},
        {"GlobalAveragePool", 1, 1, 1, "Global spatial pooling"},
        {"Reshape", 2, 2, 1, "Tensor shape transformation"},
        {"Transpose", 1, 1, 1, "Tensor dimension permutation"},
        {"Concat", 1, 64, 1, "Tensor concatenation"},
        {"Sigmoid", 1, 1, 1, "Sigmoid activation"},
        {"Softmax", 1, 1, 1, "Probability normalization"},
    };
    return kOps;
}

bool IsSupported(const std::string& op_type) {
    const auto& ops = SupportedOperators();
    return std::any_of(ops.begin(), ops.end(),
                       [&](const OperatorSchema& s) { return s.op_type == op_type; });
}

}  // namespace edgeai::frontend
