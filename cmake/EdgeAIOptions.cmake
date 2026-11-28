# Shared compile settings applied through an interface target.
add_library(edgeai_options INTERFACE)
add_library(edgeai::options ALIAS edgeai_options)

target_compile_options(edgeai_options INTERFACE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
)

if(EDGEAI_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED)
  target_link_libraries(edgeai_options INTERFACE OpenMP::OpenMP_CXX)
  target_compile_definitions(edgeai_options INTERFACE EDGEAI_HAS_OPENMP=1)
endif()

if(EDGEAI_ENABLE_AVX2)
  target_compile_options(edgeai_options INTERFACE -mavx2 -mfma)
  target_compile_definitions(edgeai_options INTERFACE EDGEAI_HAS_AVX2=1)
endif()

if(EDGEAI_ENABLE_NEON)
  target_compile_definitions(edgeai_options INTERFACE EDGEAI_HAS_NEON=1)
endif()

if(EDGEAI_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(edgeai_options INTERFACE EDGEAI_HAS_CUDA=1)
endif()
