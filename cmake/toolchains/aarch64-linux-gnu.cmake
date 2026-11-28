# Cross-compile for ARM64 Linux (e.g. Jetson Orin, Raspberry Pi 4/5).
# Requires: sudo apt install g++-aarch64-linux-gnu
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(CMAKE_C_COMPILER   aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)

set(EDGEAI_ENABLE_NEON ON CACHE BOOL "" FORCE)
set(EDGEAI_ENABLE_AVX2 OFF CACHE BOOL "" FORCE)
