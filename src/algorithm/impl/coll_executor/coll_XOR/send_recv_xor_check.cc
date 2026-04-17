#include "send_recv_xor_check.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <string>

#include "adapter_rts_common.h"
#include "device_xor_pub.h"
#include "log.h"

namespace hccl {
namespace {
constexpr u32 FNV1A_32_OFFSET_BASIS = 2166136261U;
constexpr u32 FNV1A_32_PRIME = 16777619U;

u32 Fnv1a32Append(u32 hash, const void *data, u64 len)
{
    const u8 *p = static_cast<const u8 *>(data);
    for (u64 i = 0; i < len; ++i) {
        hash ^= static_cast<u32>(p[i]);
        hash *= FNV1A_32_PRIME;
    }
    return hash;
}

bool ParseEnvBool(const char *envName, bool defaultVal)
{
    const char *v = std::getenv(envName);
    if (v == nullptr) {
        return defaultVal;
    }

    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });

    return (s == "1" || s == "true" || s == "on" || s == "yes");
}

u32 ParseEnvU32(const char *envName, u32 defaultVal)
{
    const char *v = std::getenv(envName);
    if (v == nullptr || v[0] == '\0') {
        return defaultVal;
    }

    char *end = nullptr;
    unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') {
        return defaultVal;
    }
    if (parsed > static_cast<unsigned long long>(std::numeric_limits<u32>::max())) {
        return defaultVal;
    }
    return static_cast<u32>(parsed);
}

bool IsSendRecvXorSupportedOnCurrentDevice()
{
    DevType deviceType = DevType::DEV_TYPE_COUNT;
    const HcclResult ret = hrtGetDeviceType(deviceType);
    if (ret != HCCL_SUCCESS) {
        HCCL_WARNING("[SendRecvXor] get device type failed, ret[0x%016llx], fallback to disable xor",
            HCCL_ERROR_CODE(ret));
        return false;
    }
    return (deviceType == DevType::DEV_TYPE_910_93);
}
} // namespace

bool IsSendRecvXorEnabled()
{
    return ParseEnvBool(HCCL_SEND_RECV_XOR_ENABLE_ENV, false);
}

u32 GetSendRecvXorSegBytesCfg()
{
    return ParseEnvU32(HCCL_SEND_RECV_XOR_SEG_ENV, SEND_RECV_XOR_DEFAULT_SEG_BYTES);
}

u32 NormalizeSendRecvXorSegBytes(u32 segBytesCfg, u64 dataTypeSize)
{
    u64 seg = static_cast<u64>(std::max(segBytesCfg, SEND_RECV_XOR_MIN_SEG_BYTES));
    if (dataTypeSize == 0) {
        return static_cast<u32>(seg);
    }

    seg = (seg / dataTypeSize) * dataTypeSize;
    if (seg == 0) {
        seg = dataTypeSize;
    }
    if (seg > static_cast<u64>(std::numeric_limits<u32>::max())) {
        seg = static_cast<u64>(std::numeric_limits<u32>::max());
    }
    return static_cast<u32>(seg);
}

u32 BuildSendRecvXorMsgId(const std::string &tag, u64 totalBytes, u32 localRank, u32 remoteRank)
{
    u32 hash = FNV1A_32_OFFSET_BASIS;
    const u32 rankLo = std::min(localRank, remoteRank);
    const u32 rankHi = std::max(localRank, remoteRank);

    hash = Fnv1a32Append(hash, tag.data(), static_cast<u64>(tag.size()));
    hash = Fnv1a32Append(hash, &totalBytes, sizeof(totalBytes));
    hash = Fnv1a32Append(hash, &rankLo, sizeof(rankLo));
    hash = Fnv1a32Append(hash, &rankHi, sizeof(rankHi));

    return (hash == 0U) ? 1U : hash;
}

HcclResult InitSendRecvXorParam(OpParam &param, const std::string &tag, u64 totalBytes, u32 localRank, u32 remoteRank)
{
    const bool envEnable = IsSendRecvXorEnabled();
    param.enableXorCheck = false;
    param.xorSegBytes = 0;
    param.xorMsgId = 0;

    if (!envEnable) {
        return HCCL_SUCCESS;
    }

    CHK_PRT_RET(!IsSendRecvXorSupportedOnCurrentDevice(),
        HCCL_WARNING("[InitSendRecvXorParam] xor check only supports 910C(DEV_TYPE_910_93), disable for tag[%s]",
            tag.c_str()),
        HCCL_SUCCESS);

    CHK_PRT_RET(param.DataDes.dataType >= HCCL_DATA_TYPE_RESERVED,
        HCCL_ERROR("[InitSendRecvXorParam] invalid datatype[%u]", param.DataDes.dataType),
        HCCL_E_PARA);

    const u64 dataTypeSize = static_cast<u64>(SIZE_TABLE[param.DataDes.dataType]);
    CHK_PRT_RET(dataTypeSize == 0,
        HCCL_ERROR("[InitSendRecvXorParam] datatype size is 0"),
        HCCL_E_INTERNAL);

    const u32 segCfg = GetSendRecvXorSegBytesCfg();
    param.enableXorCheck = true;
    param.xorSegBytes = NormalizeSendRecvXorSegBytes(segCfg, dataTypeSize);
    param.xorMsgId = BuildSendRecvXorMsgId(tag, totalBytes, localRank, remoteRank);

    HCCL_INFO("[InitSendRecvXorParam] enable[%u], segBytesCfg[%u], segBytes[%u], msgId[%u], local[%u], remote[%u]",
        static_cast<u32>(param.enableXorCheck), segCfg, param.xorSegBytes, param.xorMsgId, localRank, remoteRank);
    return HCCL_SUCCESS;
}

u64 GetSendRecvXorTrailerBytes()
{
    return static_cast<u64>(sizeof(SendRecvXorTrailer));
}

u64 GetSendRecvPacketBytes(u64 payloadBytes)
{
    return payloadBytes + GetSendRecvXorTrailerBytes();
}

HcclResult CalcMaxPayloadBytesForPacket(u64 packetCapBytes, u64 dataTypeSize, u64 &maxPayloadBytes)
{
    CHK_PRT_RET(dataTypeSize == 0,
        HCCL_ERROR("[CalcMaxPayloadBytesForPacket] dataTypeSize is 0"),
        HCCL_E_PARA);

    const u64 trailerBytes = GetSendRecvXorTrailerBytes();
    CHK_PRT_RET(packetCapBytes <= trailerBytes,
        HCCL_ERROR("[CalcMaxPayloadBytesForPacket] packetCapBytes[%llu] <= trailerBytes[%llu]",
            static_cast<unsigned long long>(packetCapBytes),
            static_cast<unsigned long long>(trailerBytes)),
        HCCL_E_MEMORY);

    u64 payloadCap = packetCapBytes - trailerBytes;
    payloadCap = (payloadCap / dataTypeSize) * dataTypeSize;

    CHK_PRT_RET(payloadCap == 0,
        HCCL_ERROR("[CalcMaxPayloadBytesForPacket] payloadCap becomes 0 after alignment"),
        HCCL_E_MEMORY);

    maxPayloadBytes = payloadCap;
    return HCCL_SUCCESS;
}

u64 GetSendRecvXorWorkspaceBytes()
{
    return static_cast<u64>(SEND_RECV_XOR_MAX_BLOCKS) * sizeof(u64);
}

HcclResult BuildXorTrailerToDeviceBuffer(
    const HcclDispatcher dispatcher,
    Stream &stream,
    const DeviceMem &payloadSrc,
    const DeviceMem &trailerDst,
    const DeviceMem &workspace,
    u32 msgId,
    u32 segId,
    bool isLastSeg)
{
    CHK_PRT_RET(!payloadSrc,
        HCCL_ERROR("[BuildXorTrailerToDeviceBuffer] payloadSrc is null"),
        HCCL_E_PARA);
    CHK_PRT_RET(!trailerDst,
        HCCL_ERROR("[BuildXorTrailerToDeviceBuffer] trailerDst is null"),
        HCCL_E_PARA);
    CHK_PRT_RET(trailerDst.size() < GetSendRecvXorTrailerBytes(),
        HCCL_ERROR("[BuildXorTrailerToDeviceBuffer] trailer size[%llu] is invalid",
            static_cast<unsigned long long>(trailerDst.size())),
        HCCL_E_PARA);
    CHK_PRT_RET(!workspace || workspace.size() < GetSendRecvXorWorkspaceBytes(),
        HCCL_ERROR("[BuildXorTrailerToDeviceBuffer] workspace size[%llu] < need[%llu]",
            static_cast<unsigned long long>(workspace.size()),
            static_cast<unsigned long long>(GetSendRecvXorWorkspaceBytes())),
        HCCL_E_MEMORY);

    CHK_RET(DeviceBuildSendRecvXorTrailerAsync(
        dispatcher, stream, payloadSrc, trailerDst, workspace, payloadSrc.size(), msgId, segId, isLastSeg));
    return HCCL_SUCCESS;
}

HcclResult VerifyXorTrailerFromDeviceBuffer(
    const HcclDispatcher dispatcher,
    Stream &stream,
    const DeviceMem &payloadSrc,
    const DeviceMem &trailerSrc,
    const DeviceMem &workspace,
    u32 expectMsgId,
    u32 expectSegId,
    bool expectLastSeg,
    const std::string &tag)
{
    CHK_PRT_RET(!payloadSrc,
        HCCL_ERROR("[VerifyXorTrailerFromDeviceBuffer][%s] payloadSrc is null", tag.c_str()),
        HCCL_E_PARA);
    CHK_PRT_RET(!trailerSrc,
        HCCL_ERROR("[VerifyXorTrailerFromDeviceBuffer][%s] trailerSrc is null", tag.c_str()),
        HCCL_E_PARA);
    CHK_PRT_RET(trailerSrc.size() < GetSendRecvXorTrailerBytes(),
        HCCL_ERROR("[VerifyXorTrailerFromDeviceBuffer][%s] trailer size[%llu] is invalid",
            tag.c_str(),
            static_cast<unsigned long long>(trailerSrc.size())),
        HCCL_E_PARA);
    CHK_PRT_RET(!workspace || workspace.size() < GetSendRecvXorWorkspaceBytes(),
        HCCL_ERROR("[VerifyXorTrailerFromDeviceBuffer][%s] workspace size[%llu] < need[%llu]",
            tag.c_str(),
            static_cast<unsigned long long>(workspace.size()),
            static_cast<unsigned long long>(GetSendRecvXorWorkspaceBytes())),
        HCCL_E_MEMORY);

    CHK_RET(DeviceVerifySendRecvXorTrailerAsync(
        dispatcher,
        stream,
        payloadSrc,
        trailerSrc,
        workspace,
        payloadSrc.size(),
        expectMsgId,
        expectSegId,
        expectLastSeg));
    return HCCL_SUCCESS;
}

} // namespace hccl
