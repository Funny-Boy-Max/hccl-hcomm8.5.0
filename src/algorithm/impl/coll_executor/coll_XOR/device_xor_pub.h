#pragma once

#include "dispatcher.h"
#include "mem_device_pub.h"
#include "stream_pub.h"

namespace hccl {

HcclResult DeviceBuildSendRecvXorTrailerAsync(
    HcclDispatcher dispatcher,
    Stream &stream,
    const DeviceMem &payloadDev,
    const DeviceMem &trailerDev,
    const DeviceMem &workspaceDev,
    u64 payloadBytes,
    u32 msgId,
    u32 segId,
    bool isLastSeg);

HcclResult DeviceVerifySendRecvXorTrailerAsync(
    HcclDispatcher dispatcher,
    Stream &stream,
    const DeviceMem &payloadDev,
    const DeviceMem &trailerDev,
    const DeviceMem &workspaceDev,
    u64 payloadBytes,
    u32 expectMsgId,
    u32 expectSegId,
    bool expectLastSeg);

} // namespace hccl
