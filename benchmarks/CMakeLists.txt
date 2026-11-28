add_executable(bench_gemm cpu/bench_gemm.cpp)
target_link_libraries(bench_gemm PRIVATE edgeai::kernels edgeai::profiling)
