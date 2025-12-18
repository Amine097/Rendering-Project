cmake_minimum_required(VERSION 3.18)

# Allow nvcc to work with VS 2025 (unsupported officially, but OK)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")

project(RenderingIntroProject LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ---- Compiler warnings ----
# IMPORTANT: only apply MSVC flags to C++,
# NOT to CUDA, otherwise nvcc gets confused.
if (MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/W3>
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->
    )
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
    )
endif()

# Separate compilation for CUDA
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# ---- Include dirs ----
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/external)

# ---- Executable ----
add_executable(rendering_intro
    src/main.cpp
    src/camera.cpp
    src/accel_naive.cpp
    src/renderer.cpp
    src/bvh.cpp
    src/heatmap.cpp
    src/mesh_loader.cpp
    src/gpu_naive.cu
    src/accel_grid.cpp   
    src/lbvh.cpp
    src/hlbvh.cpp
    src/gpu_bvh.cu
    src/gpu_lbvh.cu
    
  "include/lbvh.h" "src/lbvh.cpp"   "src/hlbvh.cpp" "include/gpu_common.h")

# We DON'T add extra /W3 for CUDA here anymore.
# nvcc already forwards the right flags to cl.exe.