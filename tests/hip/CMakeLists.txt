enable_language(HIP)
find_package(HIP)

if(NOT DEFINED CMAKE_HIP_STANDARD)
  set(CMAKE_HIP_STANDARD ${CMAKE_CXX_STANDARD})
endif()
set(CMAKE_HIP_STANDARD_REQUIRED ON)

# Without a physical GPU, CMake/hipcc may not have a device to pick a default
# architecture from; fall back to a fixed one for compile-only CI runs.
if(NOT AMD_GPU_PRESENT AND NOT CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx90a)
endif()

file(GLOB sources ${CMAKE_SOURCE_DIR}/tests/*.cpp)
foreach(src IN LISTS sources)
  set_source_files_properties(${src} PROPERTIES LANGUAGE HIP)
endforeach()

foreach(source ${sources})
  get_filename_component(test_name ${source} NAME_WE)
  set(target hip_${test_name})

  add_executable(${target} ${source})
  add_test(NAME ${target} COMMAND ${CMAKE_CURRENT_BINARY_DIR}/hip/${test_name})
  target_include_directories(
    ${target} PRIVATE ${CMAKE_SOURCE_DIR}/include ${doctest_SOURCE_DIR}
                      ${HIP_INCLUDE_DIR})
  target_link_libraries(${target} PRIVATE alpaka::alpaka Boost::atomic fmt::fmt)
  target_compile_definitions(
    ${target} PRIVATE ALPAKA_ACC_GPU_HIP_ENABLED
                      TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/data")
  set_target_properties(
    ${target}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/hip
               OUTPUT_NAME ${test_name})
endforeach()
