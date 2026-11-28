# TensorRT backend: requires TensorRT headers/libs (e.g. JetPack on Jetson Orin).
find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS /usr/include/x86_64-linux-gnu /usr/include/aarch64-linux-gnu)
find_library(NVINFER_LIB nvinfer)
find_library(NVONNXPARSER_LIB nvonnxparser)

if(NOT TENSORRT_INCLUDE_DIR OR NOT NVINFER_LIB)
  message(FATAL_ERROR "TensorRT not found. Disable with -DEDGEAI_ENABLE_TENSORRT=OFF")
endif()

add_library(edgeai_backend_tensorrt src/trt_engine.cpp)
target_include_directories(edgeai_backend_tensorrt PUBLIC ${TENSORRT_INCLUDE_DIR})
target_link_libraries(edgeai_backend_tensorrt PUBLIC ${NVINFER_LIB} ${NVONNXPARSER_LIB} CUDA::cudart)
