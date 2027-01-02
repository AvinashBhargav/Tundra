# Modular Tundra v2 target graph.
#
# engine/CMakeLists.txt includes this file once, after every backend and model
# family target exists. A subsystem is built from its own directory when that
# directory has a CMakeLists.txt. Otherwise an INTERFACE target of the same
# name stands in, so the graph configures with any subset of the subsystems.
#
#   tundra_core         src/modular/core
#   tundra_plugins      src/modular/plugins      links core
#   tundra_parallel     src/modular/parallel     links core (owns src/tp)
#   tundra_experts      src/modular/experts      links core
#   tundra_gpu_plugins  src/modular/gpu_plugins  links core plugins experts parallel
#   tundra_adapters     src/modular/adapters/{hy41,qwen4,glimmer_nano,inkling_dsv41}
#
# A subsystem CMakeLists.txt defines the target named above (one adapter
# defines tundra_adapter_<family>). If it uses other names, the canonical
# name becomes an INTERFACE target over the libraries it did define.
# Inside a subsystem these are available:
#
#   tundra_headers         INTERFACE target, engine/include with C++20
#   TUNDRA_MODULAR_CUDA    ON for a native NVIDIA CUDA build
#   TUNDRA_MODULAR_TESTS   ON when the test programs are built
#   tundra_modular_test()  registers a program from tests/modular with CTest
#
# The tundra_modular target builds every modular target. Modular tests
# carry the CTest label "modular" (ctest -L modular).
#
# The top-level C++20 setting, the pinned CUDA architectures, -O3 in Release,
# the ptxas receipts and the release path mapping all come from the directory
# scope, so a subsystem must not override them. Under an Ampere profile every
# modular target joins the product closure that SpillGate inspects.
include_guard(GLOBAL)

option(TUNDRA_MODULAR "Build the modular Tundra v2 subsystems that are present" ON)
set(TUNDRA_MODULAR_HOST_SUBSYSTEMS "core;plugins" CACHE STRING
    "Modular subsystems that also build without native CUDA")
set(TUNDRA_MODULAR_STACK_FRAMES "reject" CACHE STRING
    "ModularSpillGate policy for a device stack frame with no spill: reject or report")
set_property(CACHE TUNDRA_MODULAR_STACK_FRAMES PROPERTY STRINGS reject report)

get_filename_component(_tundra_engine "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

get_property(_tundra_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906 AND NOT STRATA_ENABLE_HIP AND "CUDA" IN_LIST _tundra_languages)
  set(TUNDRA_MODULAR_CUDA ON)
else()
  set(TUNDRA_MODULAR_CUDA OFF)
endif()
if(STRATA_BUILD_TESTS)
  set(TUNDRA_MODULAR_TESTS ON)
else()
  set(TUNDRA_MODULAR_TESTS OFF)
endif()

add_library(tundra_headers INTERFACE)
target_include_directories(tundra_headers INTERFACE "${_tundra_engine}/include")
target_compile_features(tundra_headers INTERFACE cxx_std_20)
# MSVC reads sources as UTF-8. nvcc takes a host flag only through -Xcompiler.
target_compile_options(tundra_headers INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>)

# Every buildsystem target below a directory, nested subdirectories included.
function(_tundra_targets_below dir out)
  get_property(found DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
  get_property(children DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(child IN LISTS children)
    _tundra_targets_below("${child}" nested)
    list(APPEND found ${nested})
  endforeach()
  set(${out} "${found}" PARENT_SCOPE)
endfunction()

# Label the tests that a subsystem registered itself.
function(_tundra_label_tests dir)
  if(CMAKE_VERSION VERSION_LESS 3.28)
    return()
  endif()
  get_property(tests DIRECTORY "${dir}" PROPERTY TESTS)
  foreach(test IN LISTS tests)
    set_property(TEST "${test}" DIRECTORY "${dir}" APPEND PROPERTY LABELS modular)
  endforeach()
  get_property(children DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(child IN LISTS children)
    _tundra_label_tests("${child}")
  endforeach()
endfunction()

# Link with the keyword that fits the kind of target.
function(_tundra_link target)
  get_target_property(real "${target}" ALIASED_TARGET)
  if(real)
    set(target "${real}")
  endif()
  get_target_property(kind "${target}" TYPE)
  if(kind STREQUAL "INTERFACE_LIBRARY")
    target_link_libraries("${target}" INTERFACE ${ARGN})
  elseif(kind STREQUAL "EXECUTABLE")
    target_link_libraries("${target}" PRIVATE ${ARGN})
  elseif(NOT kind STREQUAL "UTILITY")
    target_link_libraries("${target}" PUBLIC ${ARGN})
  endif()
endfunction()

# Absolute paths of the CUDA sources of one target.
function(_tundra_cuda_sources target out)
  set(found)
  get_target_property(kind "${target}" TYPE)
  if(NOT kind STREQUAL "INTERFACE_LIBRARY" AND NOT kind STREQUAL "UTILITY")
    get_target_property(sources "${target}" SOURCES)
    get_target_property(base "${target}" SOURCE_DIR)
    foreach(source IN LISTS sources)
      if(source MATCHES "\\.cu$" AND NOT source MATCHES "\\$<")
        cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY "${base}" NORMALIZE)
        list(APPEND found "${source}")
      endif()
    endforeach()
  endif()
  set(${out} "${found}" PARENT_SCOPE)
endfunction()

# tundra_modular_test(<name> SOURCES <file>... [LIBS <target>...] [GPU])
# A relative source is taken from tests/modular. A GPU test may exit with 77
# on a machine with no usable card, which CTest reports as skipped.
function(tundra_modular_test name)
  cmake_parse_arguments(arg "GPU" "" "SOURCES;LIBS" ${ARGN})
  if(NOT TUNDRA_MODULAR_TESTS OR NOT arg_SOURCES)
    return()
  endif()
  set(sources)
  foreach(source IN LISTS arg_SOURCES)
    cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY "${_tundra_engine}/tests/modular" NORMALIZE)
    list(APPEND sources "${source}")
  endforeach()
  add_executable(${name} ${sources})
  target_link_libraries(${name} PRIVATE tundra_headers ${arg_LIBS})
  add_test(NAME ${name} COMMAND ${name})
  if(arg_GPU)
    set_tests_properties(${name} PROPERTIES LABELS "modular;gpu" SKIP_RETURN_CODE 77)
  else()
    set_tests_properties(${name} PROPERTIES LABELS "modular")
  endif()
  set_property(GLOBAL APPEND PROPERTY TUNDRA_MODULAR_TARGETS ${name})
endfunction()

# _tundra_subsystem(<name> <target> <directory below src/modular> [dependency targets])
function(_tundra_subsystem name target dir)
  set(source "${_tundra_engine}/src/modular/${dir}")
  set(state "placeholder")
  if(EXISTS "${source}/CMakeLists.txt")
    if(NOT TUNDRA_MODULAR)
      set(state "off")
    elseif(NOT TUNDRA_MODULAR_CUDA AND NOT name IN_LIST TUNDRA_MODULAR_HOST_SUBSYSTEMS)
      set(state "no-cuda")
    else()
      set(state "built")
    endif()
  endif()
  if(state STREQUAL "built")
    # The CUDA dialect follows the host one, which the top level sets to C++20.
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_subdirectory("${source}" "${CMAKE_CURRENT_BINARY_DIR}/modular/${dir}")
    _tundra_targets_below("${source}" defined)
    if(NOT TARGET ${target})
      set(libraries)
      foreach(item IN LISTS defined)
        get_target_property(kind "${item}" TYPE)
        if(kind MATCHES "_LIBRARY$")
          list(APPEND libraries "${item}")
        endif()
      endforeach()
      add_library(${target} INTERFACE)
      target_link_libraries(${target} INTERFACE ${libraries})
    endif()
    foreach(item IN LISTS defined)
      _tundra_link("${item}" tundra_headers)
    endforeach()
    _tundra_label_tests("${source}")
    set_property(GLOBAL APPEND PROPERTY TUNDRA_MODULAR_TARGETS ${defined})
  else()
    add_library(${target} INTERFACE)
  endif()
  _tundra_link(${target} tundra_headers ${ARGN})
  set_property(GLOBAL APPEND PROPERTY TUNDRA_MODULAR_SUMMARY "${name}=${state}")
endfunction()

_tundra_subsystem(core tundra_core core)
_tundra_subsystem(plugins tundra_plugins plugins tundra_core)
_tundra_subsystem(parallel tundra_parallel parallel tundra_core)
_tundra_subsystem(experts tundra_experts experts tundra_core)
_tundra_subsystem(gpu_plugins tundra_gpu_plugins gpu_plugins
  tundra_core tundra_plugins tundra_experts tundra_parallel)
set(_tundra_adapters)
foreach(_family hy41 qwen4 glimmer_nano inkling_dsv41)
  _tundra_subsystem(adapter_${_family} tundra_adapter_${_family} adapters/${_family}
    tundra_core tundra_plugins tundra_parallel tundra_experts tundra_gpu_plugins)
  list(APPEND _tundra_adapters tundra_adapter_${_family})
endforeach()
add_library(tundra_adapters INTERFACE)
target_link_libraries(tundra_adapters INTERFACE tundra_headers ${_tundra_adapters})

# A test in tests/modular that no target compiles is registered here against
# the subsystem its name points at, so no test is left out of the build.
function(_tundra_unclaimed_tests)
  if(NOT TUNDRA_MODULAR OR NOT TUNDRA_MODULAR_TESTS)
    return()
  endif()
  file(GLOB tests CONFIGURE_DEPENDS
    "${_tundra_engine}/tests/modular/*_test.cpp" "${_tundra_engine}/tests/modular/*_test.cu")
  if(NOT tests)
    return()
  endif()
  _tundra_targets_below("${CMAKE_SOURCE_DIR}" everything)
  set(claimed)
  foreach(item IN LISTS everything)
    get_target_property(kind "${item}" TYPE)
    if(kind STREQUAL "INTERFACE_LIBRARY" OR kind STREQUAL "UTILITY")
      continue()
    endif()
    get_target_property(sources "${item}" SOURCES)
    get_target_property(base "${item}" SOURCE_DIR)
    foreach(source IN LISTS sources)
      if(NOT source MATCHES "\\$<")
        cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY "${base}" NORMALIZE)
        list(APPEND claimed "${source}")
      endif()
    endforeach()
  endforeach()
  get_property(summary GLOBAL PROPERTY TUNDRA_MODULAR_SUMMARY)
  foreach(test IN LISTS tests)
    cmake_path(GET test STEM name)
    if(test IN_LIST claimed OR TARGET ${name})
      continue()
    endif()
    set(owner adapters)
    foreach(pair "core_cli_test=core" "plugin_registry_test=plugins" "parallel_engine_test=parallel"
                 "tiered_experts_test=experts" "gpu_plugins_test=gpu_plugins"
                 "agnes_parity_test=adapter_qwen4")
      if(pair MATCHES "^${name}=(.+)$")
        set(owner "${CMAKE_MATCH_1}")
      endif()
    endforeach()
    if(name MATCHES "^adapter_(.+)_test$")
      set(family "${CMAKE_MATCH_1}")
      if(TARGET tundra_adapter_${family})
        set(owner "adapter_${family}")
      endif()
    endif()
    cmake_path(GET test EXTENSION LAST_ONLY extension)
    set(gpu)
    if(extension STREQUAL ".cu")
      set(gpu GPU)
    endif()
    if((gpu AND NOT TUNDRA_MODULAR_CUDA) OR (NOT owner STREQUAL "adapters" AND NOT "${owner}=built" IN_LIST summary))
      message(STATUS "tundra modular: ${name} is not built, ${owner} is not part of this build")
      continue()
    endif()
    tundra_modular_test(${name} SOURCES "${test}" LIBS tundra_${owner} ${gpu})
    message(STATUS "tundra modular: ${name} registered against tundra_${owner}")
  endforeach()
endfunction()
_tundra_unclaimed_tests()

# Runs after the Ampere profile has created its product and gate targets.
function(_tundra_modular_finish)
  get_property(targets GLOBAL PROPERTY TUNDRA_MODULAR_TARGETS)
  get_property(summary GLOBAL PROPERTY TUNDRA_MODULAR_SUMMARY)
  list(REMOVE_DUPLICATES targets)
  set(buildable)
  set(with_cuda)
  foreach(item IN LISTS targets)
    get_target_property(kind "${item}" TYPE)
    if(kind STREQUAL "INTERFACE_LIBRARY" OR kind STREQUAL "UTILITY")
      continue()
    endif()
    list(APPEND buildable "${item}")
    _tundra_cuda_sources("${item}" kernels)
    if(kernels)
      list(APPEND with_cuda "${item}")
    endif()
    if(kind STREQUAL "EXECUTABLE")
      # A direct launch of a modular program honours the product environment prefix too.
      if(AMPERE_PROFILE AND TARGET brand_env)
        target_sources("${item}" PRIVATE $<TARGET_OBJECTS:brand_env>)
      endif()
      # On Windows a model path with non-ASCII letters needs the UTF-8 code page.
      if(COMMAND strata_utf8_manifest)
        strata_utf8_manifest("${item}")
      endif()
    endif()
  endforeach()
  add_custom_target(tundra_modular)
  if(buildable)
    add_dependencies(tundra_modular ${buildable})
  endif()
  list(LENGTH buildable count)
  list(LENGTH with_cuda cuda_count)
  list(JOIN summary " " summary)
  message(STATUS "tundra modular: ${summary}, ${count} targets, ${cuda_count} with CUDA sources")
  if(NOT TARGET ampere-products)
    return()
  endif()
  # SpillGate audits the Ninja closure of ampere-products. Put every modular
  # target into that closure, linked into a product or not.
  if(buildable)
    add_dependencies(ampere-products ${buildable})
  endif()
  if(NOT TARGET SpillGate)
    return()
  endif()
  set(launcher_seen "capture.py")
  foreach(item IN LISTS with_cuda)
    get_target_property(archs "${item}" CUDA_ARCHITECTURES)
    get_target_property(launcher "${item}" CUDA_COMPILER_LAUNCHER)
    if(NOT "${archs}" STREQUAL "${CMAKE_CUDA_ARCHITECTURES}")
      message(FATAL_ERROR "${item} sets CUDA_ARCHITECTURES='${archs}', ${AMPERE_PROFILE} pins '${CMAKE_CUDA_ARCHITECTURES}'")
    endif()
    if(NOT "${launcher}" MATCHES "${launcher_seen}")
      message(FATAL_ERROR "${item} drops the ptxas receipt launcher, SpillGate cannot audit its objects")
    endif()
  endforeach()
  set(stack)
  if(TUNDRA_MODULAR_STACK_FRAMES STREQUAL "report")
    set(stack --report-stack-frames)
  elseif(NOT TUNDRA_MODULAR_STACK_FRAMES STREQUAL "reject")
    message(FATAL_ERROR "TUNDRA_MODULAR_STACK_FRAMES must be reject or report")
  endif()
  add_custom_target(ModularSpillGate
    COMMAND "${Python3_EXECUTABLE}" "${_tundra_engine}/../downstream/gate/modular_spills.py"
            --cuobjdump "${CUDAToolkit_BIN_DIR}/cuobjdump${CMAKE_EXECUTABLE_SUFFIX}"
            --arch "${CMAKE_CUDA_ARCHITECTURES}" --source "${_tundra_engine}" ${stack} ${buildable}
    DEPENDS ampere-products VERBATIM)
  foreach(gate SpillGate SpillGateBytes SpillGateStrict)
    if(TARGET ${gate})
      add_dependencies(${gate} ModularSpillGate)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _tundra_modular_finish)
