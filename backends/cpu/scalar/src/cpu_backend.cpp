#include <set>

#include "edgeai/backends/backend.hpp"

namespace edgeai::backends {

bool CpuScalarBackend::Supports(const std::string& op_type) const {
    static const std::set<std::string> kOps = {"Relu", "Sigmoid", "Softmax", "Add", "Mul",
                                               "MatMul", "Gemm"};
    return kOps.count(op_type) > 0;
}

}  // namespace edgeai::backends
