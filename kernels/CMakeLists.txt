add_library(edgeai_kernels
  matrix_multiplication/src/gemm_naive.cpp
  matrix_multiplication/src/gemm_blocked.cpp
  activation/src/activation.cpp
  tensor_operations/src/elementwise.cpp
)
add_library(edgeai::kernels ALIAS edgeai_kernels)
target_include_directories(edgeai_kernels PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/matrix_multiplication/include
  ${CMAKE_CURRENT_SOURCE_DIR}/activation/include
  ${CMAKE_CURRENT_SOURCE_DIR}/tensor_operations/include
  ${CMAKE_CURRENT_SOURCE_DIR}/convolution/include
)
target_link_libraries(edgeai_kernels PUBLIC edgeai::options)

if(EDGEAI_ENABLE_AVX2)
  target_sources(edgeai_kernels PRIVATE matrix_multiplication/src/gemm_avx2.cpp)
endif()
