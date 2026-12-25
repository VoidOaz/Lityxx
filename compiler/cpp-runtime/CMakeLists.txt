cmake_minimum_required(VERSION 3.16)
project(lityx_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LITYX_EXTERNAL_AI_TU "Compile lityx_ai.cpp as a separate translation unit instead of unity include" ON)
option(LITYX_BUILD_FAST_VM "Build lx-fast native Fast-VM executable" ON)
option(LITYX_BUILD_CUDA "Build optional CUDA trainer shared library (lityx_cuda)" OFF)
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
  target_link_libraries(lityx_cuda PRIVATE cublas cudart)
endif()

if(LITYX_BUILD_TESTS AND TARGET lx-fast)
  enable_testing()
  add_test(NAME lx_fast_version COMMAND lx-fast version)
endif()
