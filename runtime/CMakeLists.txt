add_library(edgeai_runtime tensor/src/tensor.cpp)
add_library(edgeai::runtime ALIAS edgeai_runtime)
target_include_directories(edgeai_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/tensor/include)
target_link_libraries(edgeai_runtime PUBLIC edgeai::compiler)
