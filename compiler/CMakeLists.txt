add_library(edgeai_compiler
  ir/src/graph.cpp
  ir/src/data_type.cpp
  graph_analysis/src/topological_sort.cpp
  graph_optimizer/src/pass_manager.cpp
  dead_node_elimination/src/dead_node_elimination.cpp
  constant_folding/src/constant_folding.cpp
  operator_fusion/src/conv_bn_relu_fusion.cpp
  memory_planner/src/memory_planner.cpp
)
add_library(edgeai::compiler ALIAS edgeai_compiler)

target_include_directories(edgeai_compiler PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/ir/include
  ${CMAKE_CURRENT_SOURCE_DIR}/graph_analysis/include
  ${CMAKE_CURRENT_SOURCE_DIR}/graph_optimizer/include
  ${CMAKE_CURRENT_SOURCE_DIR}/dead_node_elimination/include
  ${CMAKE_CURRENT_SOURCE_DIR}/constant_folding/include
  ${CMAKE_CURRENT_SOURCE_DIR}/operator_fusion/include
  ${CMAKE_CURRENT_SOURCE_DIR}/layout_optimizer/include
  ${CMAKE_CURRENT_SOURCE_DIR}/memory_planner/include
)
target_link_libraries(edgeai_compiler PUBLIC edgeai::options)
