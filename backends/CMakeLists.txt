add_subdirectory(cpu)

if(EDGEAI_ENABLE_CUDA)
  add_subdirectory(cuda)
endif()

if(EDGEAI_ENABLE_TENSORRT)
  add_subdirectory(tensorrt)
endif()
