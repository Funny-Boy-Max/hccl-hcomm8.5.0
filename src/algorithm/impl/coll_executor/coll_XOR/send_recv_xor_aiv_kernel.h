/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SEND_RECV_XOR_AIV_KERNEL_H
#define SEND_RECV_XOR_AIV_KERNEL_H

#include <cstdint>

#include "kernel_operator.h"

using namespace AscendC;

#define EXPORT_XOR_META_INFO(kernel_name)                                                     \
static const struct FunLevelKType kernel_name##_kernel_type_section __attribute__             \
((used, section(".ascend.meta." #kernel_name)))                                               \
= {{F_TYPE_KTYPE, sizeof(unsigned int), K_TYPE_AIV}}

namespace {
constexpr uint32_t SEND_RECV_XOR_MAGIC = 0x58524356U; // "XRCV"
constexpr uint16_t SEND_RECV_XOR_VER = 1U;
constexpr uint16_t SEND_RECV_XOR_FLAG_LAST = 0x1U;

constexpr uint32_t OFF_MAGIC = 0U;   // u32
constexpr uint32_t OFF_VERSION = 4U; // u16
constexpr uint32_t OFF_FLAGS = 6U;   // u16
constexpr uint32_t OFF_MSG_ID = 8U;  // u32
constexpr uint32_t OFF_SEG_ID = 12U; // u32
constexpr uint32_t OFF_PAYLOAD = 16U;// u64
constexpr uint32_t OFF_XOR64 = 24U;  // u64

__aicore__ inline void KernelTrapIf(bool cond)
{
    if (cond) {
        trap();
    }
}

__aicore__ inline uint16_t LoadU16LE(const __gm__ uint8_t *p)
{
    return static_cast<uint16_t>(p[0]) |
           (static_cast<uint16_t>(p[1]) << 8);
}

__aicore__ inline uint32_t LoadU32LE(const __gm__ uint8_t *p)
{
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

__aicore__ inline uint64_t LoadU64LE(const __gm__ uint8_t *p)
{
    uint64_t v = 0;
    v |= static_cast<uint64_t>(p[0]);
    v |= static_cast<uint64_t>(p[1]) << 8;
    v |= static_cast<uint64_t>(p[2]) << 16;
    v |= static_cast<uint64_t>(p[3]) << 24;
    v |= static_cast<uint64_t>(p[4]) << 32;
    v |= static_cast<uint64_t>(p[5]) << 40;
    v |= static_cast<uint64_t>(p[6]) << 48;
    v |= static_cast<uint64_t>(p[7]) << 56;
    return v;
}

__aicore__ inline void StoreU16LE(__gm__ uint8_t *p, uint16_t v)
{
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
}

__aicore__ inline void StoreU32LE(__gm__ uint8_t *p, uint32_t v)
{
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

__aicore__ inline void StoreU64LE(__gm__ uint8_t *p, uint64_t v)
{
    p[0] = static_cast<uint8_t>(v & 0xFFULL);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFULL);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFULL);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFULL);
    p[4] = static_cast<uint8_t>((v >> 32) & 0xFFULL);
    p[5] = static_cast<uint8_t>((v >> 40) & 0xFFULL);
    p[6] = static_cast<uint8_t>((v >> 48) & 0xFFULL);
    p[7] = static_cast<uint8_t>((v >> 56) & 0xFFULL);
}

__aicore__ inline uint64_t CalcPartialXor(const __gm__ uint8_t *payload, uint64_t payloadBytes, uint32_t blockNum)
{
    const uint32_t blockIdx = GetBlockIdx();
    uint64_t x = 0;
    for (uint64_t i = blockIdx; i < payloadBytes; i += static_cast<uint64_t>(blockNum)) {
        x ^= (static_cast<uint64_t>(payload[i]) << ((i & 0x7ULL) * 8ULL));
    }
    return x;
}

__aicore__ inline uint64_t ReduceWorkspaceXor(const __gm__ uint64_t *workspace, uint32_t blockNum)
{
    uint64_t x = 0;
    for (uint32_t i = 0; i < blockNum; ++i) {
        x ^= workspace[i];
    }
    return x;
}
} // namespace

extern "C" __global__ __aicore__ void SendRecvXorPartialKernel(
    uint64_t payloadAddr,
    uint64_t workspaceAddr,
    uint64_t payloadBytes,
    uint32_t blockNum,
    uint32_t reserved0,
    uint32_t reserved1,
    uint32_t reserved2)
{
    (void)reserved0;
    (void)reserved1;
    (void)reserved2;

    const uint32_t blockIdx = GetBlockIdx();
    if (blockIdx >= blockNum) {
        return;
    }

    __gm__ const uint8_t *payload = (__gm__ const uint8_t *)(uintptr_t)payloadAddr;
    __gm__ uint64_t *workspace = (__gm__ uint64_t *)(uintptr_t)workspaceAddr;
    KernelTrapIf(workspace == nullptr);
    KernelTrapIf(payloadBytes > 0 && payload == nullptr);

    workspace[blockIdx] = CalcPartialXor(payload, payloadBytes, blockNum);
}
EXPORT_XOR_META_INFO(SendRecvXorPartialKernel);

extern "C" __global__ __aicore__ void SendRecvXorBuildTrailerKernel(
    uint64_t trailerAddr,
    uint64_t workspaceAddr,
    uint64_t payloadBytes,
    uint32_t msgId,
    uint32_t segId,
    uint32_t isLastSeg,
    uint32_t blockNum)
{
    if (GetBlockIdx() != 0) {
        return;
    }

    __gm__ uint8_t *trailer = (__gm__ uint8_t *)(uintptr_t)trailerAddr;
    __gm__ const uint64_t *workspace = (__gm__ const uint64_t *)(uintptr_t)workspaceAddr;
    KernelTrapIf(trailer == nullptr);
    KernelTrapIf(workspace == nullptr);

    const uint64_t xor64 = ReduceWorkspaceXor(workspace, blockNum);

    StoreU32LE(trailer + OFF_MAGIC, SEND_RECV_XOR_MAGIC);
    StoreU16LE(trailer + OFF_VERSION, SEND_RECV_XOR_VER);
    StoreU16LE(trailer + OFF_FLAGS, (isLastSeg != 0U) ? SEND_RECV_XOR_FLAG_LAST : 0U);
    StoreU32LE(trailer + OFF_MSG_ID, msgId);
    StoreU32LE(trailer + OFF_SEG_ID, segId);
    StoreU64LE(trailer + OFF_PAYLOAD, payloadBytes);
    StoreU64LE(trailer + OFF_XOR64, xor64);
}
EXPORT_XOR_META_INFO(SendRecvXorBuildTrailerKernel);

extern "C" __global__ __aicore__ void SendRecvXorVerifyTrailerKernel(
    uint64_t trailerAddr,
    uint64_t workspaceAddr,
    uint64_t payloadBytes,
    uint32_t expectMsgId,
    uint32_t expectSegId,
    uint32_t expectLastSeg,
    uint32_t blockNum)
{
    if (GetBlockIdx() != 0) {
        return;
    }

    __gm__ const uint8_t *trailer = (__gm__ const uint8_t *)(uintptr_t)trailerAddr;
    __gm__ const uint64_t *workspace = (__gm__ const uint64_t *)(uintptr_t)workspaceAddr;
    KernelTrapIf(trailer == nullptr);
    KernelTrapIf(workspace == nullptr);

    const uint32_t magic = LoadU32LE(trailer + OFF_MAGIC);
    const uint16_t ver = LoadU16LE(trailer + OFF_VERSION);
    const uint16_t flags = LoadU16LE(trailer + OFF_FLAGS);
    const uint32_t msgId = LoadU32LE(trailer + OFF_MSG_ID);
    const uint32_t segId = LoadU32LE(trailer + OFF_SEG_ID);
    const uint64_t trailerPayload = LoadU64LE(trailer + OFF_PAYLOAD);
    const uint64_t remoteXor = LoadU64LE(trailer + OFF_XOR64);

    KernelTrapIf(magic != SEND_RECV_XOR_MAGIC);
    KernelTrapIf(ver != SEND_RECV_XOR_VER);
    KernelTrapIf(msgId != expectMsgId);
    KernelTrapIf(segId != expectSegId);
    KernelTrapIf(trailerPayload != payloadBytes);

    const bool gotLast = ((flags & SEND_RECV_XOR_FLAG_LAST) != 0U);
    const bool expLast = (expectLastSeg != 0U);
    KernelTrapIf(gotLast != expLast);

    const uint64_t localXor = ReduceWorkspaceXor(workspace, blockNum);
    KernelTrapIf(localXor != remoteXor);
}
EXPORT_XOR_META_INFO(SendRecvXorVerifyTrailerKernel);

#endif // SEND_RECV_XOR_AIV_KERNEL_H
