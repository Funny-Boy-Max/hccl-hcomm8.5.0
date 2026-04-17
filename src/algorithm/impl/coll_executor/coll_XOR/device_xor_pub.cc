#include "device_xor_pub.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "acl/acl_rt.h"
#include "launch_device.h"
#include "log.h"

namespace hccl {
namespace {
constexpr char HCCL_SEND_RECV_XOR_BIN_PATH_ENV[] = "HCCL_SEND_RECV_XOR_BIN_PATH";
constexpr char SEND_RECV_XOR_PARTIAL_KERNEL_NAME[] = "SendRecvXorPartialKernel";
constexpr char SEND_RECV_XOR_BUILD_KERNEL_NAME[] = "SendRecvXorBuildTrailerKernel";
constexpr char SEND_RECV_XOR_VERIFY_KERNEL_NAME[] = "SendRecvXorVerifyTrailerKernel";

constexpr u32 SEND_RECV_XOR_MAX_BLOCKS = 32;
constexpr u64 SEND_RECV_XOR_BLOCK_GRAIN_BYTES = 256 * 1024ULL;

#pragma pack(push, 1)
struct SendRecvXorPartialArgs {
    u64 payloadAddr;
    u64 workspaceAddr;
    u64 payloadBytes;
    u32 blockNum;
    u32 reserved0;
    u32 reserved1;
    u32 reserved2;
};

struct SendRecvXorBuildArgs {
    u64 trailerAddr;
    u64 workspaceAddr;
    u64 payloadBytes;
    u32 msgId;
    u32 segId;
    u32 isLastSeg;
    u32 blockNum;
};

struct SendRecvXorVerifyArgs {
    u64 trailerAddr;
    u64 workspaceAddr;
    u64 payloadBytes;
    u32 expectMsgId;
    u32 expectSegId;
    u32 expectLastSeg;
    u32 blockNum;
};
#pragma pack(pop)

std::mutex gXorKernelMutex;
aclrtBinHandle gXorKernelBin = nullptr;
bool gXorKernelLoaded = false;

u32 CalcBlockDim(u64 payloadBytes)
{
    if (payloadBytes == 0) {
        return 1;
    }

    u64 blocks = (payloadBytes + SEND_RECV_XOR_BLOCK_GRAIN_BYTES - 1) / SEND_RECV_XOR_BLOCK_GRAIN_BYTES;
    blocks = std::max<u64>(1, std::min<u64>(blocks, SEND_RECV_XOR_MAX_BLOCKS));
    return static_cast<u32>(blocks);
}

HcclResult EnsureXorKernelLoaded()
{
    std::lock_guard<std::mutex> lock(gXorKernelMutex);
    if (gXorKernelLoaded) {
        return HCCL_SUCCESS;
    }

    const char *binPath = std::getenv(HCCL_SEND_RECV_XOR_BIN_PATH_ENV);
    CHK_PRT_RET(binPath == nullptr || binPath[0] == '\0',
        HCCL_ERROR("[SendRecvXorKernel] env[%s] is empty", HCCL_SEND_RECV_XOR_BIN_PATH_ENV),
        HCCL_E_PARA);

    CHK_RET(LoadBinaryFromFile(binPath, ACL_RT_BINARY_LOAD_OPT_LAZY_LOAD, 1, gXorKernelBin));
    gXorKernelLoaded = true;
    HCCL_INFO("[SendRecvXorKernel] load success, path[%s]", binPath);
    return HCCL_SUCCESS;
}

HcclResult LaunchXorKernel(
    const char *kernelName,
    const void *hostArgs,
    u64 hostArgsSize,
    u32 blockDim,
    Stream &stream)
{
    aclrtFuncHandle funcHandle = nullptr;
    aclError aclRet = aclrtBinaryGetFunction(gXorKernelBin, kernelName, &funcHandle);
    CHK_PRT_RET(aclRet != ACL_SUCCESS,
        HCCL_ERROR("[SendRecvXorKernel] get func failed, kernel[%s], aclRet[%d]", kernelName, aclRet),
        HCCL_E_RUNTIME);

    aclrtLaunchKernelAttr attr = {};
    attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE;
    attr.value.engineType = ACL_RT_ENGINE_TYPE_AIV;
    aclrtLaunchKernelCfg cfg = {};
    cfg.numAttrs = 1;
    cfg.attrs = &attr;

    aclRet = aclrtLaunchKernelWithHostArgs(
        funcHandle,
        blockDim,
        stream.ptr(),
        &cfg,
        const_cast<void *>(hostArgs),
        hostArgsSize,
        nullptr,
        0);
    CHK_PRT_RET(aclRet != ACL_SUCCESS,
        HCCL_ERROR("[SendRecvXorKernel] launch failed, kernel[%s], aclRet[%d]", kernelName, aclRet),
        HCCL_E_RUNTIME);

    return HCCL_SUCCESS;
}
} // namespace

HcclResult DeviceBuildSendRecvXorTrailerAsync(
    HcclDispatcher dispatcher,
    Stream &stream,
    const DeviceMem &payloadDev,
    const DeviceMem &trailerDev,
    const DeviceMem &workspaceDev,
    u64 payloadBytes,
    u32 msgId,
    u32 segId,
    bool isLastSeg)
{
    (void)dispatcher;
    CHK_RET(EnsureXorKernelLoaded());

    const u32 blockNum = CalcBlockDim(payloadBytes);
    const u64 workspaceNeedBytes = static_cast<u64>(blockNum) * sizeof(u64);
    CHK_PRT_RET(workspaceDev.size() < workspaceNeedBytes,
        HCCL_ERROR("[DeviceBuildSendRecvXorTrailerAsync] workspace too small, need[%llu], got[%llu]",
            static_cast<unsigned long long>(workspaceNeedBytes),
            static_cast<unsigned long long>(workspaceDev.size())),
        HCCL_E_MEMORY);

    SendRecvXorPartialArgs partialArgs = {};
    partialArgs.payloadAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(payloadDev.ptr()));
    partialArgs.workspaceAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(workspaceDev.ptr()));
    partialArgs.payloadBytes = payloadBytes;
    partialArgs.blockNum = blockNum;
    CHK_RET(LaunchXorKernel(
        SEND_RECV_XOR_PARTIAL_KERNEL_NAME,
        &partialArgs,
        sizeof(partialArgs),
        blockNum,
        stream));

    SendRecvXorBuildArgs buildArgs = {};
    buildArgs.trailerAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(trailerDev.ptr()));
    buildArgs.workspaceAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(workspaceDev.ptr()));
    buildArgs.payloadBytes = payloadBytes;
    buildArgs.msgId = msgId;
    buildArgs.segId = segId;
    buildArgs.isLastSeg = static_cast<u32>(isLastSeg ? 1 : 0);
    buildArgs.blockNum = blockNum;
    CHK_RET(LaunchXorKernel(
        SEND_RECV_XOR_BUILD_KERNEL_NAME,
        &buildArgs,
        sizeof(buildArgs),
        1,
        stream));

    return HCCL_SUCCESS;
}

HcclResult DeviceVerifySendRecvXorTrailerAsync(
    HcclDispatcher dispatcher,
    Stream &stream,
    const DeviceMem &payloadDev,
    const DeviceMem &trailerDev,
    const DeviceMem &workspaceDev,
    u64 payloadBytes,
    u32 expectMsgId,
    u32 expectSegId,
    bool expectLastSeg)
{
    (void)dispatcher;
    CHK_RET(EnsureXorKernelLoaded());

    const u32 blockNum = CalcBlockDim(payloadBytes);
    const u64 workspaceNeedBytes = static_cast<u64>(blockNum) * sizeof(u64);
    CHK_PRT_RET(workspaceDev.size() < workspaceNeedBytes,
        HCCL_ERROR("[DeviceVerifySendRecvXorTrailerAsync] workspace too small, need[%llu], got[%llu]",
            static_cast<unsigned long long>(workspaceNeedBytes),
            static_cast<unsigned long long>(workspaceDev.size())),
        HCCL_E_MEMORY);

    SendRecvXorPartialArgs partialArgs = {};
    partialArgs.payloadAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(payloadDev.ptr()));
    partialArgs.workspaceAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(workspaceDev.ptr()));
    partialArgs.payloadBytes = payloadBytes;
    partialArgs.blockNum = blockNum;
    CHK_RET(LaunchXorKernel(
        SEND_RECV_XOR_PARTIAL_KERNEL_NAME,
        &partialArgs,
        sizeof(partialArgs),
        blockNum,
        stream));

    SendRecvXorVerifyArgs verifyArgs = {};
    verifyArgs.trailerAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(trailerDev.ptr()));
    verifyArgs.workspaceAddr = static_cast<u64>(reinterpret_cast<uintptr_t>(workspaceDev.ptr()));
    verifyArgs.payloadBytes = payloadBytes;
    verifyArgs.expectMsgId = expectMsgId;
    verifyArgs.expectSegId = expectSegId;
    verifyArgs.expectLastSeg = static_cast<u32>(expectLastSeg ? 1 : 0);
    verifyArgs.blockNum = blockNum;
    CHK_RET(LaunchXorKernel(
        SEND_RECV_XOR_VERIFY_KERNEL_NAME,
        &verifyArgs,
        sizeof(verifyArgs),
        1,
        stream));

    return HCCL_SUCCESS;
}

} // namespace hccl
