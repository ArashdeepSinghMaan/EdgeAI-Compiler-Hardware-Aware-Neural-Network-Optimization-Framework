# Prefer a system GoogleTest (apt install libgtest-dev), else fetch it.
find_package(GTest CONFIG QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(edgeai_unit_tests
  unit/test_graph.cpp
  unit/test_topological_sort.cpp
  unit/test_passes.cpp
  unit/test_memory_planner.cpp
  unit/test_gemm.cpp
  unit/test_quantization.cpp
)
target_link_libraries(edgeai_unit_tests PRIVATE
  edgeai::compiler edgeai::frontend edgeai::kernels edgeai::quantization
  edgeai::runtime GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(edgeai_unit_tests)
