#pragma once

#include <cstddef>

namespace edgeai::kernels {

struct Conv2dParams {
    std::size_t batch, in_c, in_h, in_w;
    std::size_t out_c, k_h, k_w;
    std::size_t stride_h = 1, stride_w = 1;
    std::size_t pad_h = 0, pad_w = 0;
};

// TODO(phase-3): direct NCHW convolution and im2col + GEMM variant.

}  // namespace edgeai::kernels
