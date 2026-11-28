#pragma once

#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "edgeai/ir/data_type.hpp"

namespace edgeai::ir {

enum class Layout : std::uint8_t { kUnknown = 0, kNCHW, kNHWC, kRowMajor };

/// Static metadata describing a tensor value flowing through the graph.
struct TensorInfo {
    std::string name;
    std::vector<std::int64_t> shape;  ///< -1 marks a dynamic dimension.
    DataType dtype = DataType::kUnknown;
    Layout layout = Layout::kUnknown;
    bool is_constant = false;  ///< Initializer / compile-time constant.

    bool HasStaticShape() const {
        for (auto d : shape) {
            if (d < 0) return false;
        }
        return true;
    }

    /// Number of elements; returns -1 if the shape is dynamic.
    std::int64_t NumElements() const {
        if (!HasStaticShape()) return -1;
        return std::accumulate(shape.begin(), shape.end(), std::int64_t{1},
                               [](std::int64_t a, std::int64_t b) { return a * b; });
    }

    /// Size in bytes; returns -1 if the shape is dynamic.
    std::int64_t SizeInBytes() const {
        const auto n = NumElements();
        return n < 0 ? -1 : n * static_cast<std::int64_t>(ElementSize(dtype));
    }
};

}  // namespace edgeai::ir
