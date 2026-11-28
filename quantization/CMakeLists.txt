add_library(edgeai_quantization
  int8/src/affine_quant.cpp
  fixed_point/src/fixed_point.cpp
)
add_library(edgeai::quantization ALIAS edgeai_quantization)
target_include_directories(edgeai_quantization PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/int8/include
  ${CMAKE_CURRENT_SOURCE_DIR}/fixed_point/include
)
target_link_libraries(edgeai_quantization PUBLIC edgeai::options)
