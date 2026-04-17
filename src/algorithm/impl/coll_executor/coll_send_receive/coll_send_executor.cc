/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coll_send_executor.h"

#include <algorithm>

#include "local_notify.h"
#include "../coll_XOR/send_recv_xor_check.h"

namespace hccl {

CollSendExecutor::CollSendExecutor(const HcclDispatcher dispatcher,
                                   std::unique_ptr<TopoMatcher> &topoMatcher)
    : CollNativeExecutorBase(dispatcher, topoMatcher)
{
    DMAReduceFlag_ = workflowMode_ == HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE;
}

HcclResult CollSendExecutor::Orchestrate(OpParam& param, AlgResourceResponse& algRes)
{
    HcclUs startut = TIME_NOW();
    tag_ = param.tag;
    algResResp_ = &algRes;

    HcclResult ret = HCCL_SUCCESS;
    if (workflowMode_ != HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE) {
        DeviceMem inputMem = algRes.paramInputMem;
        ret = RunTemplate(param, inputMem);
    } else {
        ret = RunLoop(param, algRes);
    }

    CHK_PRT_RET(ret != HCCL_SUCCESS,
        HCCL_ERROR("[CollSendExecutor][Orchestrate]errNo[0x%016llx]send excutor kernel run failed",
            HCCL_ERROR_CODE(ret)), ret);

    HCCL_INFO("tag[%s] Send Excutor orchestrate success, take time [%lld]us.",
        param.tag.c_str(), DURATION_US(TIME_NOW() - startut));
    return HCCL_SUCCESS;
}

HcclResult CollSendExecutor::GetAdjInfo(AlgResourceResponse& algRes, AdjInfo& adjInfo)
{
    algResResp_ = &algRes;

    SubCommInfo level1CommInfo = GetSubCommInfo(COMM_COMBINE, 0);
    if (level1CommInfo.links.size() == 0) {
        HCCL_ERROR("[CollSendExecutor]links size is 0");
    }
    u32 localRank = level1CommInfo.localRank;
    u32 localRankSize = level1CommInfo.localRankSize;

    if (localRankSize == 1) {
        return HCCL_SUCCESS;
    }
    u32 ringNextRank = (localRank + 1) % localRankSize;

    adjInfo.dstRankNum = 1;
    NslbDpAdjInfo adjInfoStep = {0};
    adjInfoStep.dstLocalRankId = ringNextRank;
    adjInfoStep.phaseId = 1;
    adjInfoStep.rev = 0;
    adjInfo.nsAdjInfo.push_back(adjInfoStep);

    HCCL_INFO("[nslbdp]GetAdjInfo localRank[%u], phaseId[%u].", localRank, ringNextRank);
    return HCCL_SUCCESS;
}

HcclResult CollSendExecutor::CalcTransportMemType(TransportMemType &inputType, TransportMemType &outputType)
{
    if (workflowMode_ == HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE) {
        inputType = TransportMemType::CCL_INPUT;
        outputType = TransportMemType::CCL_INPUT;
    } else {
        inputType = TransportMemType::PARAM_INPUT;
        outputType = TransportMemType::PARAM_OUTPUT;
    }
    HCCL_INFO("[CollSendExecutor][CalcTransportMemType] tag[%s] inputType[%d], outputType[%d]",
        tag_.c_str(), inputType, outputType);
    return HCCL_SUCCESS;
}

HcclResult CollSendExecutor::CalcP2PCommInfo(TransportMemType inputType,
    TransportMemType outputType, std::vector<LevelNSubCommTransport>& opTransport, u32 dstRank)
{
    HCCL_INFO("[CollSendExecutor][CalcLevel0CommInfo]tag[%s] start", tag_.c_str());
    CommParaInfo commP2P(COMM_COMBINE, CommType::COMM_TAG_P2P);
    commP2P.peerUserRank = dstRank;
    CHK_RET(CalcCommPlaneInfo(tag_, commP2P, opTransport[COMM_COMBINE], inputType, outputType));
    HCCL_INFO("[CollSendExecutor][CalcLevel0CommInfo]tag[%s] Calc P2PComm finish", tag_.c_str());
    return HCCL_SUCCESS;
}

HcclResult CollSendExecutor::CalcCommInfo(std::vector<LevelNSubCommTransport>& opTransport, u32 dstRank)
{
    TransportMemType inputType = TransportMemType::RESERVED;
    TransportMemType outputType = TransportMemType::RESERVED;
    CalcTransportMemType(inputType, outputType);
    CHK_RET(CalcP2PCommInfo(inputType, outputType, opTransport, dstRank));
    return HCCL_SUCCESS;
}

HcclResult CollSendExecutor::CalcResRequest(const OpParam& param, AlgResourceRequest& resourceRequest)
{
    ParseParam(param);

    u64 scratchMemSize = 0U;
    u32 streamNum = 0U;
    u32 notifyNum = 0U;
    u64 aivBufferRequest = 0U;

    const bool enableXor = (workflowMode_ == HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE) && IsSendRecvXorEnabled();
    if (enableXor) {
        streamNum = 1;
        notifyNum = 2;
        scratchMemSize = GetSendRecvXorWorkspaceBytes();
    }

    std::vector<LevelNSubCommTransport> opTransport {
        std::vector<LevelNSubCommTransport>(static_cast<u32>(COMM_LEVEL_RESERVED))
    };

    CHK_RET(CalcCommInfo(opTransport, param.dstRank));

    CHK_RET(BuildResourceRequest(scratchMemSize, streamNum, notifyNum, aivBufferRequest, opTransport, resourceRequest));
    HCCL_INFO("streamNum[%u], notifyNum[%u], sctrachMemSize[%llu], aivBufferRequest[%llu]",
        resourceRequest.streamNum, resourceRequest.notifyNum, resourceRequest.scratchMemSize,
        resourceRequest.aivBufferRequest);
    PrintTransportRequest(resourceRequest);
    return HCCL_SUCCESS;
}

HcclResult CollSendExecutor::RunLoop(OpParam &param, AlgResourceResponse &algRes)
{
    const u64 commInputSize = algRes.cclInputMem.size();
    const u32 unitSize = SIZE_TABLE[param.DataDes.dataType];
    CHK_PRT_RET(unitSize == 0, HCCL_ERROR("[CollSendExecutor][RunLoop] unitSize is zero"), HCCL_E_PARA);

    auto meta = HcclOpMetaInfo::GetOneForSend();
    u8 *inputBasePtr = static_cast<u8 *>(param.inputPtr);
    CHK_PTR_NULL(inputBasePtr);

    SubCommInfo commInfo = GetSubCommInfo(COMM_COMBINE, 0);
    CHK_PRT_RET(commInfo.links.size() == 0, HCCL_ERROR("[CollSendExecutor][RunLoop] links size is 0"), HCCL_E_INTERNAL);

    const u64 totalBytes = param.DataDes.count * static_cast<u64>(unitSize);
    CHK_RET(InitSendRecvXorParam(param, param.tag, totalBytes, commInfo.localRank, param.dstRank));

    const bool useXorSubstream = param.enableXorCheck && (algResResp_->slaveStreams.size() >= 1) &&
        (algResResp_->notifiesMain.size() >= 1) && (algResResp_->notifiesAux.size() >= 1);
    Stream xorStream = useXorSubstream ? algResResp_->slaveStreams[0] : param.stream;

    u64 maxPayloadBytes = commInputSize;
    DeviceMem xorWorkspace;
    if (param.enableXorCheck) {
        CHK_RET(CalcMaxPayloadBytesForPacket(commInputSize, unitSize, maxPayloadBytes));
        if (param.xorSegBytes != 0) {
            maxPayloadBytes = std::min(maxPayloadBytes, static_cast<u64>(param.xorSegBytes));
        }

        const u64 needWorkspace = GetSendRecvXorWorkspaceBytes();
        CHK_PRT_RET(!algRes.scratchMem || algRes.scratchMem.size() < needWorkspace,
            HCCL_ERROR("[CollSendExecutor][RunLoop] xor workspace too small, need[%llu], got[%llu]",
                static_cast<unsigned long long>(needWorkspace),
                static_cast<unsigned long long>(algRes.scratchMem.size())),
            HCCL_E_MEMORY);
        xorWorkspace = DeviceMem::create(algRes.scratchMem.ptr(), needWorkspace);
    }

    u64 inputOffset = 0;
    u64 countLeft = param.DataDes.count;
    u32 segId = 0;

    while (countLeft > 0) {
        u8 *curInputPtr = inputBasePtr + inputOffset;
        u64 curCount = 0;
        u64 curSize = 0;

        if (param.enableXorCheck) {
            const u64 maxCountBySeg = maxPayloadBytes / unitSize;
            curCount = (countLeft > maxCountBySeg) ? maxCountBySeg : countLeft;
            CHK_PRT_RET(curCount == 0, HCCL_ERROR("[CollSendExecutor][RunLoop] xor curCount is zero"), HCCL_E_PARA);
            curSize = curCount * unitSize;

            const u64 trailerBytes = GetSendRecvXorTrailerBytes();
            const u64 packetBytes = GetSendRecvPacketBytes(curSize);
            CHK_PRT_RET(packetBytes > commInputSize,
                HCCL_ERROR("[CollSendExecutor][RunLoop] packetBytes[%llu] > commInputSize[%llu]",
                    static_cast<unsigned long long>(packetBytes),
                    static_cast<unsigned long long>(commInputSize)),
                HCCL_E_MEMORY);

            CHK_RET(InitTask(dispatcher_, param.stream, meta.isEnableCache, meta.GetCacheKey()));
            if (useXorSubstream) {
                CHK_RET(InitTask(dispatcher_, xorStream, meta.isEnableCache, meta.GetCacheKey()));
            }

            u8 *packetPtr = static_cast<u8 *>(algRes.cclInputMem.ptr());
            DeviceMem payloadSrcMem = DeviceMem::create(curInputPtr, curSize);
            DeviceMem packetPayloadMem = DeviceMem::create(packetPtr, curSize);
            DeviceMem trailerMem = DeviceMem::create(packetPtr + curSize, trailerBytes);
            DeviceMem packetMem = DeviceMem::create(packetPtr, packetBytes);

            if (useXorSubstream) {
                CHK_RET(LocalNotify::Post(param.stream, dispatcher_, algResResp_->notifiesAux[0], PROF_STAGE_0));
                CHK_RET(LocalNotify::Wait(xorStream, dispatcher_, algResResp_->notifiesAux[0], PROF_STAGE_0));
            }

            const bool isLastSeg = (curCount == countLeft);
            CHK_RET(BuildXorTrailerToDeviceBuffer(
                dispatcher_, xorStream, payloadSrcMem, trailerMem, xorWorkspace, param.xorMsgId, segId, isLastSeg));

            if (useXorSubstream) {
                CHK_RET(LocalNotify::Post(xorStream, dispatcher_, algResResp_->notifiesMain[0], PROF_STAGE_0));
            }

            CHK_RET(HcclD2DMemcpyAsync(dispatcher_, packetPayloadMem, payloadSrcMem, param.stream));

            if (useXorSubstream) {
                CHK_RET(LocalNotify::Wait(param.stream, dispatcher_, algResResp_->notifiesMain[0], PROF_STAGE_0));
            }

            HcclResult ret = RunTemplate(param, packetMem);
            CHK_PRT_RET(ret != HCCL_SUCCESS,
                HCCL_ERROR("errNo[0x%016llx] Send(XOR): send error, tag[%s], ptr[%p], count[%llu], dataType[%d]",
                    HCCL_ERROR_CODE(ret), param.tag.c_str(), curInputPtr, curCount, param.DataDes.dataType),
                ret);

            CHK_RET(LaunchTaskExtend(dispatcher_, param.stream, algResResp_->slaveStreams));
            ++segId;
        } else {
            curCount = ((countLeft * unitSize) > commInputSize) ? (commInputSize / unitSize) : countLeft;
            CHK_PRT_RET(curCount == 0, HCCL_ERROR("In OP_BASE curCount is zero"), HCCL_E_PARA);
            curSize = curCount * unitSize;

            CHK_RET(InitTask(dispatcher_, param.stream, meta.isEnableCache, meta.GetCacheKey()));
            DeviceMem inCommMem(algRes.cclInputMem.ptr(), curSize);
            DeviceMem inMem(curInputPtr, curSize);
            CHK_RET(HcclD2DMemcpyAsync(dispatcher_, inCommMem, inMem, param.stream));

            HcclResult ret = RunTemplate(param, inCommMem);
            CHK_PRT_RET(ret != HCCL_SUCCESS,
                HCCL_ERROR("errNo[0x%016llx] SendOutPlace: send error, tag[%s], ptr[%p], count[%llu], dataType[%d]",
                    HCCL_ERROR_CODE(ret), param.tag.c_str(), curInputPtr, curCount, param.DataDes.dataType),
                ret);

            CHK_RET(LaunchTaskExtend(dispatcher_, param.stream, algResResp_->slaveStreams));
        }

        countLeft -= curCount;
        inputOffset += curSize;
    }

    return HCCL_SUCCESS;
}

HcclResult CollSendExecutor::RunTemplate(const OpParam &param, DeviceMem &inputMem)
{
    SubCommInfo commInfo = GetSubCommInfo(COMM_COMBINE, 0);
    if (commInfo.links.size() == 0) {
        HCCL_ERROR("[CollSendExecutor]links size is 0");
    }
    LINK transportLink = commInfo.links[0];

    SendReceive sendExecutor(dispatcher_, transportLink);
    CHK_RET(sendExecutor.SendPrepare(inputMem, param.dstRank, param.stream));
    CHK_RET(sendExecutor.RegisterProfiler(0, PROF_STAGE_0, HCCL_EXEC_STEP_NOT_SET, param.stream));
    CHK_RET(sendExecutor.SendRunAsync());

    return HCCL_SUCCESS;
}

REGISTER_EXEC("SendExecutor", Send, CollSendExecutor);

} // namespace hccl
