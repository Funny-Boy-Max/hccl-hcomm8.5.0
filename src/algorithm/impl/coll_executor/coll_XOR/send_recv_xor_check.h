#ifndef SEND_RECV_XOR_CHECK_H
#define SEND_RECV_XOR_CHECK_H

#include <string>

#include "coll_alg_param.h"
#include "dispatcher.h"
#include "mem_device_pub.h"
#include "stream_pub.h"

namespace hccl {
constexpr char HCCL_SEND_RECV_XOR_ENABLE_ENV[] = "HCCL_SEND_RECV_XOR_CHECK";
constexpr char HCCL_SEND_RECV_XOR_SEG_ENV[] = "HCCL_SEND_RECV_XOR_SEG_BYTES";

constexpr u32 SEND_RECV_XOR_MAGIC = 0x58524356;
constexpr u16 SEND_RECV_XOR_VER = 1;
constexpr u16 SEND_RECV_XOR_FLAG_LAST = 0x1;

constexpr u32 SEND_RECV_XOR_DEFAULT_SEG_BYTES = 4 * 1024 * 1024;
constexpr u32 SEND_RECV_XOR_MIN_SEG_BYTES = 64 * 1024;
constexpr u32 SEND_RECV_XOR_MAX_BLOCKS = 32;

#pragma pack(push, 1)
struct SendRecvXorTrailer {
    u32 magic;
    u16 version;
    u16 flags;
    u32 msgId;
    u32 segId;
    u64 payloadBytes;
    u64 xor64;
};
#pragma pack(pop)

static_assert(sizeof(SendRecvXorTrailer) == 32, "SendRecvXorTrailer size must be 32 bytes");

bool IsSendRecvXorEnabled();
u32 GetSendRecvXorSegBytesCfg();
u32 NormalizeSendRecvXorSegBytes(u32 segBytesCfg, u64 dataTypeSize);
u32 BuildSendRecvXorMsgId(const std::string &tag, u64 totalBytes, u32 localRank, u32 remoteRank);

HcclResult InitSendRecvXorParam(
    OpParam &param,
    const std::string &tag,
    u64 totalBytes,
    u32 localRank,
    u32 remoteRank);

u64 GetSendRecvXorTrailerBytes();
u64 GetSendRecvPacketBytes(u64 payloadBytes);
HcclResult CalcMaxPayloadBytesForPacket(u64 packetCapBytes, u64 dataTypeSize, u64 &maxPayloadBytes);
u64 GetSendRecvXorWorkspaceBytes();

HcclResult BuildXorTrailerToDeviceBuffer(
    const HcclDispatcher dispatcher,
    Stream &stream,
    const DeviceMem &payloadSrc,
    const DeviceMem &trailerDst,
    const DeviceMem &workspace,
    u32 msgId,
    u32 segId,
    bool isLastSeg);

HcclResult VerifyXorTrailerFromDeviceBuffer(
    const HcclDispatcher dispatcher,
    Stream &stream,
    const DeviceMem &payloadSrc,
    const DeviceMem &trailerSrc,
    const DeviceMem &workspace,
    u32 expectMsgId,
    u32 expectSegId,
    bool expectLastSeg,
    const std::string &tag);
} // namespace hccl
#endif
