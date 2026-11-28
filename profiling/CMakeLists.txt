add_library(edgeai_profiling INTERFACE)
add_library(edgeai::profiling ALIAS edgeai_profiling)
target_include_directories(edgeai_profiling INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/latency/include)
