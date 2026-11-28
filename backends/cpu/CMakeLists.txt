add_library(edgeai_backend_cpu scalar/src/cpu_backend.cpp)
add_library(edgeai::backend_cpu ALIAS edgeai_backend_cpu)
target_include_directories(edgeai_backend_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edgeai_backend_cpu PUBLIC edgeai::compiler edgeai::kernels)
