# SPDX-License-Identifier: MIT
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.22)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES "86-real")
  endif()
  project(tundra_parallel LANGUAGES CXX CUDA)
  enable_testing()
  option(STRATA_BUILD_TESTS "Build the CUDA parallel engine test" ON)
  # Some systems also ship an older libcudart in /usr/lib. Prefer the
  # runtime that nvcc actually selected, not the first system library.
  list(PREPEND CMAKE_LIBRARY_PATH ${CMAKE_CUDA_HOST_IMPLICIT_LINK_DIRECTORIES})
  add_library(tundra_core INTERFACE)
  if(TUNDRA_CORE_INCLUDE)
    target_include_directories(tundra_core INTERFACE "${TUNDRA_CORE_INCLUDE}")
  endif()
elseif(NOT CMAKE_CUDA_COMPILER OR STRATA_HIP_GFX906)
  return()
endif()

find_package(CUDAToolkit REQUIRED)
get_filename_component(_engine "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(_tp "${_engine}/src/tp")
add_library(tundra_parallel STATIC
  parallel_engine.cpp hybrid_topology.cpp transport.cu ep_dispatch.cu
  ${_tp}/comm.cu ${_tp}/split_kv.cu ${_tp}/sharded_head.cu ${_tp}/head_cert.cu
  ${_tp}/cvec_tp.cu ${_tp}/shard_loader.cpp ${_tp}/hybrid_moe.cpp
  ${_tp}/config.cpp ${_tp}/adaptive_draft.cpp ${_tp}/superblock_prefill.cpp)
target_include_directories(tundra_parallel PUBLIC "${_engine}/include")
target_link_libraries(tundra_parallel PUBLIC tundra_core CUDA::cudart)
if(TARGET strata_kernels_cpu)
  target_link_libraries(tundra_parallel PRIVATE strata_kernels_cpu)
endif()
if(TARGET strata_comm_gpu)
  target_link_libraries(tundra_parallel PRIVATE strata_comm_gpu)
else()
  target_sources(tundra_parallel PRIVATE "${_engine}/src/comm/uniep_kernels.cu")
endif()

function(_parallel_cuda target)
  target_compile_features(${target} PUBLIC cxx_std_20)
  if(NOT AMPERE_PROFILE)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
  endif()
  if(CMAKE_VERSION VERSION_LESS 3.25)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--std=c++20>)
  else()
    set_target_properties(${target} PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  endif()
  if(MSVC)
    target_compile_definitions(${target} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  endif()
endfunction()
_parallel_cuda(tundra_parallel)

# MPI and NCCL are separate, optional transports in src/tp/CMakeLists.txt.
# The in-process PCIe path does not require them on Linux or Windows.
if(STRATA_BUILD_TESTS)
  add_executable(parallel_engine_test "${_engine}/tests/modular/parallel_engine_test.cu")
  target_link_libraries(parallel_engine_test PRIVATE tundra_parallel)
  _parallel_cuda(parallel_engine_test)
  foreach(n 1 2 4)
    add_test(NAME parallel_engine_${n} COMMAND parallel_engine_test ${n})
    set_tests_properties(parallel_engine_${n} PROPERTIES SKIP_RETURN_CODE 77 LABELS "modular;gpu;cuda;sm86"
                         RESOURCE_LOCK parallel_gpus TIMEOUT 120)
  endforeach()
endif()

if(STRATA_BUILD_TESTS)
  add_executable(tundra_mgpu_transport_test "${_engine}/tests/modular/mgpu_transport_test.cu")
  target_link_libraries(tundra_mgpu_transport_test PRIVATE tundra_parallel)
  _parallel_cuda(tundra_mgpu_transport_test)
  foreach(n 2 4)
    add_test(NAME mgpu_transport_${n} COMMAND tundra_mgpu_transport_test ${n})
    set_tests_properties(mgpu_transport_${n} PROPERTIES SKIP_RETURN_CODE 77 LABELS "modular;gpu;cuda;sm86"
                         RESOURCE_LOCK parallel_gpus TIMEOUT 180)
  endforeach()
endif()
