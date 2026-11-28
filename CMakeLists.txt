cmake_minimum_required(VERSION 3.22)
project(EdgeAICompiler VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ----------------------------------------------------------------------------
# Options: hardware-specific dependencies stay optional
# ----------------------------------------------------------------------------
option(EDGEAI_BUILD_TESTS       "Build GoogleTest unit tests"        ON)
option(EDGEAI_BUILD_BENCHMARKS  "Build benchmark executables"        ON)
option(EDGEAI_ENABLE_OPENMP     "Enable OpenMP multithreading"       OFF)
option(EDGEAI_ENABLE_AVX2       "Enable x86 AVX2/FMA kernels"        OFF)
option(EDGEAI_ENABLE_NEON       "Enable ARM64 NEON kernels"          OFF)
option(EDGEAI_ENABLE_CUDA       "Enable CUDA backend"                OFF)
option(EDGEAI_ENABLE_TENSORRT   "Enable TensorRT backend"            OFF)
option(EDGEAI_ENABLE_ONNX       "Enable native ONNX protobuf parser" OFF)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(EdgeAIOptions)

# ----------------------------------------------------------------------------
# Components
# ----------------------------------------------------------------------------
add_subdirectory(compiler)
add_subdirectory(frontend)
add_subdirectory(quantization)
add_subdirectory(kernels)
add_subdirectory(backends)
add_subdirectory(runtime)
add_subdirectory(profiling)

if(EDGEAI_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(EDGEAI_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

message(STATUS "EdgeAI Compiler configuration:")
message(STATUS "  OpenMP   : ${EDGEAI_ENABLE_OPENMP}")
message(STATUS "  AVX2     : ${EDGEAI_ENABLE_AVX2}")
message(STATUS "  NEON     : ${EDGEAI_ENABLE_NEON}")
message(STATUS "  CUDA     : ${EDGEAI_ENABLE_CUDA}")
message(STATUS "  TensorRT : ${EDGEAI_ENABLE_TENSORRT}")
message(STATUS "  ONNX     : ${EDGEAI_ENABLE_ONNX}")
