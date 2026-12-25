# Standalone experimental Torch operators. Do not include them in the default OPP.
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    return()
endif()
cmake_minimum_required(VERSION 3.20)
project(relief_dispatch LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(BISHENG bisheng REQUIRED)
find_program(PATCH patch REQUIRED)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(ASC "$ENV{ASCEND_HOME_PATH}")
set(OPS_TRANSFORMER_ROOT "" CACHE PATH "CANN ops-transformer sources")
set(HEADER mc2/moe_distribute_dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h)
if(NOT EXISTS "${OPS_TRANSFORMER_ROOT}/${HEADER}")
    message(FATAL_ERROR "Set OPS_TRANSFORMER_ROOT to the ops-transformer 9.3.0 source tree")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import torch,importlib.util;print(torch.__path__[0],importlib.util.find_spec('torch_npu').submodule_search_locations[0],int(torch._C._GLIBCXX_USE_CXX11_ABI),sep=';')"
    OUTPUT_VARIABLE deps OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(GET deps 0 TORCH)
list(GET deps 1 NPU)
list(GET deps 2 ABI)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH "$ORIGIN")
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
set(CMAKE_INSTALL_RPATH "$ORIGIN")
include_directories(common "${ASC}/include" "${ASC}/include/hccl" "${ASC}/include/hcomm"
    "${TORCH}/include" "${TORCH}/include/torch/csrc/api/include" "${NPU}/include"
    "${NPU}/include/third_party/hccl/inc" "${NPU}/include/third_party/acl/inc")
link_directories("${TORCH}/lib" "${NPU}/lib" "${ASC}/lib64")
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${ABI})
add_compile_options(-O2)
link_libraries(torch_npu torch_cpu c10 ascendc_runtime ascendcl runtime profapi hccl hcomm)
set(OUTPUT_DIR "${ROOT}/vllm_ascend/_relief_ops")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mc2/moe_distribute_dispatch_v2/op_kernel")
set(GENERATED "${CMAKE_CURRENT_BINARY_DIR}/${HEADER}")
add_custom_command(OUTPUT "${GENERATED}"
    COMMAND "${PATCH}" -s --batch --fuzz=0 -o "${GENERATED}" "${OPS_TRANSFORMER_ROOT}/${HEADER}"
            -i "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/dispatch.patch"
    DEPENDS "${OPS_TRANSFORMER_ROOT}/${HEADER}" op_kernel/dispatch.patch VERBATIM)
function(ascend_object name kernel)
    set(object "${CMAKE_CURRENT_BINARY_DIR}/${name}_kernel.o")
    add_custom_command(OUTPUT "${object}"
        COMMAND "${BISHENG}" -O3 -std=c++17 -fPIC -c --npu-arch=dav-3510 --cce-auto-sync=off
            -Wno-deprecated-declarations "-I${CMAKE_CURRENT_BINARY_DIR}" "-I${CMAKE_CURRENT_SOURCE_DIR}/op_kernel"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/common"
            "-I${OPS_TRANSFORMER_ROOT}/mc2/moe_distribute_dispatch_v2/op_kernel" "-I${OPS_TRANSFORMER_ROOT}"
            "-I${ASC}/include" "-I${ASC}/include/hcomm" "-I${ASC}/pkg_inc" "-I${ASC}/pkg_inc/base"
            "${kernel}" -o "${object}"
        DEPENDS "${kernel}" ${ARGN} VERBATIM)
    set(${name}_object "${object}" PARENT_SCOPE)
endfunction()
ascend_object(dispatch8 "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/entry.asc"
    "${GENERATED}" common/abi.h op_kernel/solve.h op_kernel/compact.h op_kernel/stages.h)
add_library(dispatch8 SHARED op_host/dispatch.cpp "${dispatch8_object}")
target_link_libraries(dispatch8 PRIVATE opapi_transformer nnopbase)
set_target_properties(dispatch8 PROPERTIES PREFIX "")
install(TARGETS dispatch8 LIBRARY DESTINATION "${OUTPUT_DIR}")

# Explicit test target only. Never install a replay kernel into the plugin.
ascend_object(replay8 "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/replay.asc" op_kernel/solve.h op_kernel/compact.h)
add_library(replay8 SHARED EXCLUDE_FROM_ALL "${replay8_object}")
set_target_properties(replay8 PROPERTIES PREFIX "" LINKER_LANGUAGE CXX)
