add_library(edgeai_backend_cuda src/vector_add.cu)
target_link_libraries(edgeai_backend_cuda PUBLIC edgeai::options CUDA::cudart)
set_target_properties(edgeai_backend_cuda PROPERTIES CUDA_ARCHITECTURES "75;86;87")
