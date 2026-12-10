cmake_minimum_required(VERSION 3.16.0)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# can be overridden from the command line, e.g. -DCMAKE_CXX_STANDARD=23
if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CLUE_NATIVE_ARCH "Enable native architecture optimizations" ON)

if(MSVC)
  string(APPEND CMAKE_CXX_FLAGS_DEBUG " /DCLUE_DEBUG /W4 /WX")
  string(APPEND CMAKE_CXX_FLAGS " /O2 /bigobj")
else()
  string(
    APPEND
    CMAKE_CXX_FLAGS_DEBUG
    " -DCLUE_DEBUG -D_GLIBCXX_ASSERTIONS -Wall -Wextra -Wpedantic -Wpedantic -Werror"
  )
  string(APPEND CMAKE_CXX_FLAGS
         " -O2 -funroll-loops -funsafe-math-optimizations -ftree-vectorize")
  if(CLUE_NATIVE_ARCH)
    string(APPEND CMAKE_CXX_FLAGS " -march=native")
  endif()
endif()

find_package(Boost 1.75.0 REQUIRED COMPONENTS atomic)

option(CLUE_USE_SYSTEM_ALPAKA
       "Use an installed alpaka instead of downloading it" OFF)
if(CLUE_USE_SYSTEM_ALPAKA)
  find_package(alpaka 2.2.0 REQUIRED)
else()
  include(FetchContent)
  FetchContent_Declare(
    alpaka
    URL https://github.com/alpaka-group/alpaka/archive/refs/tags/2.2.0.tar.gz)
  FetchContent_MakeAvailable(alpaka)
endif()

# create lib directory in CLUEstering folder
file(MAKE_DIRECTORY ../lib)

# Convolutional Kernels
nanobind_add_module(CLUE_Convolutional_Kernels NB_STATIC NOMINSIZE
                    ${CMAKE_CURRENT_SOURCE_DIR}/binding_kernels.cpp)
target_include_directories(CLUE_Convolutional_Kernels
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(CLUE_Convolutional_Kernels PRIVATE alpaka::alpaka
                                                         Boost::atomic)
target_compile_definitions(
  CLUE_Convolutional_Kernels PRIVATE ALPAKA_HOST_ONLY
                                     ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED)
target_precompile_headers(
  CLUE_Convolutional_Kernels PRIVATE <alpaka/alpaka.hpp> <nanobind/nanobind.h>
  <nanobind/ndarray.h>)
set_target_properties(
  CLUE_Convolutional_Kernels
  PROPERTIES LIBRARY_OUTPUT_DIRECTORY
             ${CMAKE_CURRENT_BINARY_DIR}/../../lib/CLUEstering/lib/)
install(TARGETS CLUE_Convolutional_Kernels LIBRARY DESTINATION CLUEstering/lib
                                                   COMPONENT python)
# copy shared library for local testing
add_custom_command(
  TARGET CLUE_Convolutional_Kernels
  POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:CLUE_Convolutional_Kernels>
          ${CMAKE_CURRENT_SOURCE_DIR}/../lib/)

add_subdirectory(serial)

find_package(TBB)
if(TBB_FOUND)
  add_subdirectory(tbb)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND NOT DEFINED OpenMP_CXX_FLAGS)
  execute_process(
    COMMAND brew --prefix libomp
    OUTPUT_VARIABLE _clue_libomp_prefix
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _clue_brew_result
    ERROR_QUIET)
  if(_clue_brew_result EQUAL 0 AND EXISTS
                                   "${_clue_libomp_prefix}/lib/libomp.dylib")
    set(OpenMP_CXX_FLAGS "-Xclang -fopenmp -I${_clue_libomp_prefix}/include")
    set(OpenMP_CXX_LIB_NAMES omp)
    set(OpenMP_omp_LIBRARY "${_clue_libomp_prefix}/lib/libomp.dylib")
  endif()
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  add_subdirectory(openmp)
endif()

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  add_subdirectory(cuda)
endif()

# GPU HIP
check_language(HIP)
if(CMAKE_HIP_COMPILER)
  add_subdirectory(hip)
endif()
