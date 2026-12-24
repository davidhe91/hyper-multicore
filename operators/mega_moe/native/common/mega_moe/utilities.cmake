# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
find_program(ASCEND_BISHENG bisheng HINTS "${CANN_ROOT}/tools/bisheng_compiler/bin" REQUIRED)
find_library(ASCENDC_HOST_RUNTIME ascendc_runtime
    PATHS "${CANN_ROOT}/lib64" "${CANN_ROOT}/aarch64-linux/lib64" REQUIRED NO_DEFAULT_PATH)
if(NOT HP_MULTICORE_NPU_ARCHS)
    message(FATAL_ERROR "HP_MULTICORE_NPU_ARCHS must come from the build SoC selection")
endif()
set(UTILITY_SOURCE "${HP_COMPONENT_DIR}/ops/common/mega_moe/utilities.asc")
set(UTILITY_OBJECTS)
foreach(utility_arch IN LISTS HP_MULTICORE_NPU_ARCHS)
    if(NOT utility_arch MATCHES "^(2201|3510)$")
        message(FATAL_ERROR "Unsupported MoE utility architecture ${utility_arch}")
    endif()
    set(utility_object "${CMAKE_CURRENT_BINARY_DIR}/mega_moe_utilities_${utility_arch}.o")
    set(route_sort_options)
    set(route_sort_dependencies)
    if(utility_arch STREQUAL "3510")
        if(NOT EXISTS "${HP_ROUTE_SORT_HEADERS}/moe_init_routing_v2")
            message(FATAL_ERROR "Missing assembled Ascend950 route sort headers")
        endif()
        list(APPEND route_sort_options -DHMC_MX_INDEXED_ROUTE=1
            "-I${HP_ROUTE_SORT_HEADERS}" "-I${HP_ROUTE_SORT_HEADERS}/shared/common/include")
        file(GLOB_RECURSE route_sort_dependencies CONFIGURE_DEPENDS "${HP_ROUTE_SORT_HEADERS}/*.h")
        list(APPEND route_sort_dependencies
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/adapters/arch35/route_indices.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/adapters/arch35/expert_order.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/indexed_route_record.h")
    endif()
    add_custom_command(OUTPUT "${utility_object}"
        COMMAND "${ASCEND_BISHENG}" -x asc "--npu-arch=dav-${utility_arch}" --cce-auto-sync=off
            "-DHMC_UTILITY_SUFFIX=_arch${utility_arch}" "-DHMC_UTILITY_ARCH=${utility_arch}"
            -std=c++17 -O2 -fPIC -c "${UTILITY_SOURCE}"
            -o "${utility_object}"
            "-I${CANN_ROOT}/asc" "-I${CANN_ROOT}/asc/include"
            "-I${CANN_ROOT}/asc/include/interface" "-I${CANN_ROOT}/asc/include/utils"
            "-I${CANN_ROOT}/asc/impl" "-I${CANN_ROOT}/include"
            "-I${CANN_ROOT}/include/runtime" "-I${CANN_ROOT}/pkg_inc" "-I${CANN_ROOT}/pkg_inc/runtime"
            ${route_sort_options}
        DEPENDS "${UTILITY_SOURCE}" ${route_sort_dependencies}
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/replica_planning.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/replica_validation.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/guest_bands.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/replica_cuts.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/replica_capacity.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/home_prefix.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/contracts/mx_row_wave.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/adapters/arch35/mx_top8.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/contracts/mx_token_wave.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/route_metadata.h"
            "${HP_COMPONENT_DIR}/ops/common/mega_moe/route_validation.h" VERBATIM)
    set_source_files_properties("${utility_object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    list(APPEND UTILITY_OBJECTS "${utility_object}")
endforeach()

target_sources(hyper_multicore_torch PRIVATE ${UTILITY_OBJECTS})
foreach(utility_arch IN LISTS HP_MULTICORE_NPU_ARCHS)
    target_compile_definitions(${HP_TORCH_TARGET} PRIVATE "HMC_UTILITY_ARCH${utility_arch}=1")
endforeach()
