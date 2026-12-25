cmake_minimum_required(VERSION 3.16)
project(lityx_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LITYX_EXTERNAL_AI_TU "Compile lityx_ai.cpp as a separate translation unit instead of unity include" ON)
option(LITYX_BUILD_FAST_VM "Build lx-fast native Fast-VM executable" ON)
option(LITYX_BUILD_CUDA "Build optional NVIDIA CUDA trainer shared library (lityx_cuda)" OFF)
option(LITYX_BUILD_ROCM "Build optional AMD ROCm/HIP trainer shared library (lityx_rocm)" OFF)
option(LITYX_BUILD_METAL "Build optional Apple Silicon Metal/MPS trainer shared library (lityx_metal)" OFF)
option(LITYX_BUILD_SYCL "Build optional Intel oneAPI SYCL/oneMKL trainer shared library (lityx_sycl)" OFF)
option(LITYX_BUILD_TESTS "Build CTest unit tests" ON)

find_package(Threads REQUIRED)

set(LITYX_INC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(LITYX_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(LITYX_VM_DIR  "${CMAKE_CURRENT_SOURCE_DIR}/../cpp-vm")

add_library(lityx_runtime STATIC
  "${LITYX_SRC_DIR}/lityx_gc.cpp"
  "${LITYX_SRC_DIR}/lityx_runtime.cpp"
  "${LITYX_SRC_DIR}/lityx_stdlib.cpp"
  "${LITYX_SRC_DIR}/lityx_c_api.cpp"
)
target_include_directories(lityx_runtime PUBLIC "${LITYX_INC_DIR}")
target_compile_definitions(lityx_runtime PUBLIC LITYX_SEPARATE_GL_BACKEND)
target_link_libraries(lityx_runtime PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

if(LITYX_EXTERNAL_AI_TU)
  add_library(lityx_ai STATIC "${LITYX_SRC_DIR}/lityx_ai.cpp")
  target_include_directories(lityx_ai PUBLIC "${LITYX_INC_DIR}")
  target_link_libraries(lityx_ai PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

  add_library(lityx_lai STATIC "${LITYX_SRC_DIR}/lityx_lai.cpp")
  target_compile_definitions(lityx_lai PUBLIC LITYX_EXTERNAL_AI_TU)
  target_include_directories(lityx_lai PUBLIC "${LITYX_INC_DIR}")
  target_link_libraries(lityx_lai PUBLIC lityx_ai Threads::Threads ${CMAKE_DL_LIBS})
else()
  add_library(lityx_lai STATIC "${LITYX_SRC_DIR}/lityx_lai.cpp")
  target_include_directories(lityx_lai PUBLIC "${LITYX_INC_DIR}")
  target_link_libraries(lityx_lai PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

if(WIN32)
  target_link_libraries(lityx_lai PUBLIC ws2_32 shell32 advapi32 psapi)
  target_compile_definitions(lityx_lai PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()

if(LITYX_BUILD_FAST_VM AND EXISTS "${LITYX_VM_DIR}/lityx_fast_vm.cpp")
  add_executable(lx-fast "${LITYX_VM_DIR}/lityx_fast_vm.cpp")
  target_include_directories(lx-fast PRIVATE "${LITYX_INC_DIR}")
  if(LITYX_EXTERNAL_AI_TU)
    target_compile_definitions(lx-fast PRIVATE LITYX_SEPARATE_LAI)
    target_link_libraries(lx-fast PRIVATE lityx_lai)
  else()
    target_link_libraries(lx-fast PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    if(WIN32)
      target_link_libraries(lx-fast PRIVATE gdi32 user32 ws2_32 shell32 advapi32)
    endif()
  endif()
endif()

if(LITYX_BUILD_CUDA AND EXISTS "${LITYX_SRC_DIR}/lityx_cuda_trainer.cu")
  enable_language(CUDA)
  add_library(lityx_cuda SHARED "${LITYX_SRC_DIR}/lityx_cuda_trainer.cu")
  set_target_properties(lityx_cuda PROPERTIES CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
  target_include_directories(lityx_cuda PRIVATE "${LITYX_INC_DIR}")
  target_link_libraries(lityx_cuda PRIVATE cublas cudart)
endif()

if(LITYX_BUILD_ROCM AND EXISTS "${LITYX_SRC_DIR}/lityx_rocm_trainer.cpp")
  find_program(LITYX_HIPCC hipcc REQUIRED)
  set(LITYX_ROCM_SO "${CMAKE_CURRENT_BINARY_DIR}/liblityx_rocm.so")
  add_custom_command(
    OUTPUT "${LITYX_ROCM_SO}"
    COMMAND "${LITYX_HIPCC}" -O3 -std=c++17 -fPIC -shared
            -I"${LITYX_INC_DIR}"
            "${LITYX_SRC_DIR}/lityx_rocm_trainer.cpp"
            -o "${LITYX_ROCM_SO}" -lrocblas -lamdhip64
    DEPENDS "${LITYX_SRC_DIR}/lityx_rocm_trainer.cpp" "${LITYX_INC_DIR}/lityx_gpu_trainer_abi.h"
    COMMENT "Building AMD ROCm/HIP resident trainer (liblityx_rocm.so)"
  )
  add_custom_target(lityx_rocm ALL DEPENDS "${LITYX_ROCM_SO}")
endif()

if(LITYX_BUILD_METAL AND APPLE AND EXISTS "${LITYX_SRC_DIR}/lityx_metal_trainer.mm")
  enable_language(OBJCXX)
  add_library(lityx_metal SHARED "${LITYX_SRC_DIR}/lityx_metal_trainer.mm")
  set_target_properties(lityx_metal PROPERTIES
    OBJCXX_STANDARD 17
    POSITION_INDEPENDENT_CODE ON
    SUFFIX ".dylib"
  )
  target_compile_options(lityx_metal PRIVATE -fobjc-arc)
  target_include_directories(lityx_metal PRIVATE "${LITYX_INC_DIR}")
  target_link_libraries(lityx_metal PRIVATE
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework Foundation"
  )
endif()

if(LITYX_BUILD_SYCL AND EXISTS "${LITYX_SRC_DIR}/lityx_sycl_trainer.cpp")
  find_program(LITYX_ICPX icpx REQUIRED)
  set(LITYX_SYCL_SO "${CMAKE_CURRENT_BINARY_DIR}/liblityx_sycl.so")
  add_custom_command(
    OUTPUT "${LITYX_SYCL_SO}"
    COMMAND "${LITYX_ICPX}" -O3 -std=c++17 -fsycl -fPIC -shared -qmkl=parallel
            -I"${LITYX_INC_DIR}"
            "${LITYX_SRC_DIR}/lityx_sycl_trainer.cpp"
            -o "${LITYX_SYCL_SO}"
    DEPENDS "${LITYX_SRC_DIR}/lityx_sycl_trainer.cpp" "${LITYX_INC_DIR}/lityx_gpu_trainer_abi.h"
    COMMENT "Building Intel oneAPI SYCL/oneMKL resident trainer (liblityx_sycl.so)"
  )
  add_custom_target(lityx_sycl ALL DEPENDS "${LITYX_SYCL_SO}")
endif()

if(LITYX_BUILD_TESTS AND TARGET lx-fast)
  enable_testing()
  add_test(NAME lx_fast_version COMMAND lx-fast version)
endif()
