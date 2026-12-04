cmake_minimum_required(VERSION 3.21)
project(sonder_xray VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(XRAY_BUILD_TESTS "Build tests" ON)
option(XRAY_STATIC_RUNTIME "Link the C/C++ runtime statically (single portable .exe)" ON)

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8 /EHsc)
  if(XRAY_STATIC_RUNTIME)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  endif()
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(xray_core STATIC
  src/gguf.cpp
  src/json.cpp
  src/telemetry.cpp
  src/http_server.cpp
  src/collector.cpp
  src/console.cpp
  src/si_link.cpp
  src/faults_win.cpp
  src/probe_win.cpp
  src/probe_linux.cpp)
target_include_directories(xray_core PUBLIC src)
target_compile_definitions(xray_core PUBLIC XRAY_VERSION="${PROJECT_VERSION}")

if(WIN32)
  target_compile_definitions(xray_core PUBLIC _WIN32_WINNT=0x0A00 UNICODE _UNICODE)
  target_link_libraries(xray_core PUBLIC ws2_32 psapi pdh dxgi advapi32)
  if(MINGW AND XRAY_STATIC_RUNTIME)
    target_link_options(xray_core PUBLIC -static)
  endif()
else()
  find_package(Threads REQUIRED)
  target_link_libraries(xray_core PUBLIC Threads::Threads)
endif()

add_executable(sonder-xray src/main.cpp)
target_link_libraries(sonder-xray PRIVATE xray_core)
if(WIN32)
  target_sources(sonder-xray PRIVATE packaging/sonder-xray.rc)
endif()

if(XRAY_BUILD_TESTS)
  enable_testing()
  add_executable(xray_tests tests/test_main.cpp tests/test_gguf.cpp tests/test_telemetry.cpp
                            tests/test_collector.cpp tests/test_http.cpp)
  target_link_libraries(xray_tests PRIVATE xray_core)
  add_test(NAME xray_tests COMMAND xray_tests)
endif()

install(TARGETS sonder-xray RUNTIME DESTINATION bin)
