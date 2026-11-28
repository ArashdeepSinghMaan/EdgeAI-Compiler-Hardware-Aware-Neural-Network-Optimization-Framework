// Minimal CUDA kernel for Phase 5 experiments.
#include <cuda_runtime.h>

namespace edgeai::cuda {

__global__ void VectorAddKernel(const float* a, const float* b, float* c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

void VectorAdd(const float* d_a, const float* d_b, float* d_c, int n, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int blocks = (n + kThreads - 1) / kThreads;
    VectorAddKernel<<<blocks, kThreads, 0, stream>>>(d_a, d_b, d_c, n);
}

}  // namespace edgeai::cuda
