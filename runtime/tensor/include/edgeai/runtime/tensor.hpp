#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "edgeai/ir/data_type.hpp"

namespace edgeai::runtime {

/// Owning, 64-byte-aligned runtime tensor (cache-line and AVX-512 friendly).
class Tensor {
public:
    static constexpr std::size_t kAlignment = 64;

    Tensor() = default;
    Tensor(std::vector<std::int64_t> shape, ir::DataType dtype);

    const std::vector<std::int64_t>& shape() const { return shape_; }
    ir::DataType dtype() const { return dtype_; }
    std::size_t num_elements() const { return num_elements_; }
    std::size_t size_bytes() const { return num_elements_ * ir::ElementSize(dtype_); }

    void* data() { return data_.get(); }
    const void* data() const { return data_.get(); }
    template <typename T> T* data_as() { return static_cast<T*>(data()); }
    template <typename T> const T* data_as() const { return static_cast<const T*>(data()); }

private:
    struct AlignedDeleter {
        void operator()(void* p) const;
    };
    std::vector<std::int64_t> shape_;
    ir::DataType dtype_ = ir::DataType::kUnknown;
    std::size_t num_elements_ = 0;
    std::unique_ptr<void, AlignedDeleter> data_;
};

}  // namespace edgeai::runtime
