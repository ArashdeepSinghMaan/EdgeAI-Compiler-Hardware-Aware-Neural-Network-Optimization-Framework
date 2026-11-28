#pragma once

#include <string>

#include "edgeai/ir/graph.hpp"

namespace edgeai::backends {

/// Hardware-abstraction interface: the compiler frontend never depends on a
/// concrete backend, only on this interface.
class Backend {
public:
    virtual ~Backend() = default;
    virtual std::string Name() const = 0;
    /// Returns true if this backend has a kernel for the given op type.
    virtual bool Supports(const std::string& op_type) const = 0;
};

class CpuScalarBackend final : public Backend {
public:
    std::string Name() const override { return "cpu_scalar"; }
    bool Supports(const std::string& op_type) const override;
};

}  // namespace edgeai::backends
