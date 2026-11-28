add_library(edgeai_frontend
  operator_registry/src/operator_registry.cpp
  shape_inference/src/shape_inference.cpp
)
add_library(edgeai::frontend ALIAS edgeai_frontend)
target_include_directories(edgeai_frontend PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/operator_registry/include
  ${CMAKE_CURRENT_SOURCE_DIR}/shape_inference/include
  ${CMAKE_CURRENT_SOURCE_DIR}/onnx_parser/include
)
target_link_libraries(edgeai_frontend PUBLIC edgeai::compiler)

if(EDGEAI_ENABLE_ONNX)
  # Native C++ ONNX loading via protobuf. Until then, use the Python frontend
  # (python/edgeai/frontend) which exports the IR as JSON.
  find_package(ONNX REQUIRED)
  target_sources(edgeai_frontend PRIVATE onnx_parser/src/onnx_parser.cpp)
  target_link_libraries(edgeai_frontend PUBLIC onnx onnx_proto)
endif()
