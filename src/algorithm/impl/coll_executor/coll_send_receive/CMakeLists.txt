# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
set(src_list
    ${CMAKE_CURRENT_SOURCE_DIR}/coll_batch_send_recv_executor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/coll_batch_send_recv_retry_executor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/coll_send_executor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/coll_receive_executor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/coll_batch_write_executor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../coll_XOR/send_recv_xor_check.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../coll_XOR/device_xor_pub.cc
)

target_sources(hccl_alg PRIVATE
    ${src_list}
)

if(BUILD_OPEN_PROJECT)
    if(CCACHE_PROGRAM)
        set(BISHENG_CCACHE ${CCACHE_PROGRAM})
    endif()

    set(CCE_DIR ${ASCEND_CANN_PACKAGE_PATH}/tools/ccec_compiler/bin)
    set(SEND_RECV_XOR_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../coll_XOR/send_recv_xor_aiv_kernel.h)
    set(SEND_RECV_XOR_KERNEL_TMP ${CMAKE_CURRENT_BINARY_DIR}/send_recv_xor_aiv_kernel_tmp.o)
    set(SEND_RECV_XOR_KERNEL_BIN ${CMAKE_CURRENT_BINARY_DIR}/send_recv_xor_aiv_kernel.o)
    message(STATUS "send_recv_xor_aiv_kernel output: ${SEND_RECV_XOR_KERNEL_BIN}")

    add_custom_target(send_recv_xor_aiv_kernel ALL
        DEPENDS ${SEND_RECV_XOR_KERNEL_BIN})
    add_custom_command(OUTPUT ${SEND_RECV_XOR_KERNEL_BIN}
        COMMAND ${BISHENG_CCACHE} ${CCE_DIR}/ccec -c -x cce -O2 ${SEND_RECV_XOR_KERNEL_SRC}
                -o ${SEND_RECV_XOR_KERNEL_TMP}
                --cce-aicore-arch=dav-c220-vec
                --cce-aicore-input-parameter-size=2048
                --cce-aicore-only
                -mllvm -cce-aicore-function-stack-size=0x4000
                -mllvm -cce-aicore-stack-size=0x4000
                -I${ASCEND_CANN_PACKAGE_PATH}/include/ascendc/basic_api/
                -I${ASCEND_CANN_PACKAGE_PATH}/include/ascendc/basic_api/interface/
                -I${ASCEND_CANN_PACKAGE_PATH}/include/ascendc/include/adv_api/
                -I${ASCEND_CANN_PACKAGE_PATH}/include/ascendc/highlevel_api
                -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux/ascendc/include/basic_api/impl/
                -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux/asc/
                -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux/asc/impl/basic_api/
                -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux/asc/impl/simt_api/
                -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux/asc/impl/micro_api/
                -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux/include/basic_api/
                -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux/include/simt_api/
                -I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux/include/micro_api/
                -I${ASCEND_CANN_PACKAGE_PATH}/include/hccl/
                -I${CMAKE_CURRENT_SOURCE_DIR}/../coll_XOR
                -mllvm -cce-aicore-record-overflow=false
                -mllvm -cce-aicore-addr-transform
                -mllvm --cce-aicore-jump-expand=true
                -std=c++17
        COMMAND ${CCE_DIR}/ld.lld -m aicorelinux -Ttext=0 ${SEND_RECV_XOR_KERNEL_TMP} -static -o ${SEND_RECV_XOR_KERNEL_BIN}
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${SEND_RECV_XOR_KERNEL_SRC}
    )
endif()
