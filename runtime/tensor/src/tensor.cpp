#include "edgeai/runtime/tensor.hpp"

#include <cstdlib>
#include <cstring>
#include <new>

namespace edgeai::runtime {

void Tensor::AlignedDeleter::operator()(void* p) const { std::free(p); }

Tensor::Tensor(std::vector<std::int64_t> shape, ir::DataType dtype)
    : shape_(std::move(shape)), dtype_(dtype) {
    num_elements_ = 1;
    for (auto d : shape_) num_elements_ *= static_cast<std::size_t>(d);
    std::size_t bytes = size_bytes();
    bytes = (bytes + kAlignment - 1) / kAlignment * kAlignment;
    if (bytes == 0) bytes = kAlignment;
    void* p = std::aligned_alloc(kAlignment, bytes);
    if (!p) throw std::bad_alloc();
    std::memset(p, 0, bytes);
    data_.reset(p);
}

}  // namespace edgeai::runtime
