#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace edgeai::ir {

enum class DataType : std::uint8_t {
    kUnknown = 0,
    kFloat32,
    kFloat16,
    kInt8,
    kUInt8,
    kInt32,
    kInt64,
    kBool,
};

/// Size in bytes of one element of the given type (0 for kUnknown).
std::size_t ElementSize(DataType dtype);

/// Human-readable name, e.g. "FP32".
std::string ToString(DataType dtype);

}  // namespace edgeai::ir
