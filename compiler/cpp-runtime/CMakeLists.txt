cmake_minimum_required(VERSION 3.16)
project(lityx_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(lityx_rt STATIC
  src/lityx_gc.cpp
  src/lityx_runtime.cpp
  src/lityx_stdlib.cpp
  src/lityx_gl_backend.cpp
  src/lityx_c_api.cpp
)
target_compile_definitions(lityx_rt PRIVATE LITYX_SEPARATE_GL_BACKEND)

add_library(lityx_rt_shared SHARED
  src/lityx_gc.cpp
  src/lityx_runtime.cpp
  src/lityx_stdlib.cpp
  src/lityx_gl_backend.cpp
  src/lityx_c_api.cpp
)
target_compile_definitions(lityx_rt_shared PRIVATE LITYX_BUILD_SHARED LITYX_SEPARATE_GL_BACKEND)

target_include_directories(lityx_rt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(lityx_rt_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WIN32)
  target_link_libraries(lityx_rt PUBLIC opengl32 gdi32 user32 ws2_32)
  target_link_libraries(lityx_rt_shared PUBLIC opengl32 gdi32 user32 ws2_32)
else()
  target_link_libraries(lityx_rt PUBLIC ${CMAKE_DL_LIBS})
  target_link_libraries(lityx_rt_shared PUBLIC ${CMAKE_DL_LIBS})
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(test_ligame3d tests/test_ligame3d.cpp)
  target_link_libraries(test_ligame3d PRIVATE lityx_rt)
  add_test(NAME ligame3d_smoke COMMAND test_ligame3d)
endif()
