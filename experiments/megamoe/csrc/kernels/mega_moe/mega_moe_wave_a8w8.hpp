/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026

/*!
 * \file mega_moe_wave_a8w8.h
 * \brief MegaMoe A8W8 wave 流水实现
 */

#ifndef MEGA_MOE_WAVE_A8W8_H
#define MEGA_MOE_WAVE_A8W8_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "shmem.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "kernel_operator_list_tensor_intf.h"
#include "common/mega_moe_types.hpp"
#include "common/mega_moe_workspace.hpp"
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#include "common/mega_moe_utils.hpp"
#include "common/mega_moe_exception_dump_policy.hpp"
#include "epilogue/block_epilogue_activation_mx_quant.hpp"
#include "stage/mega_moe_token_quant.hpp"
#include "stage/mega_moe_send_mask.hpp"
#include "stage/mega_moe_workspace_reset.hpp"
#include "stage/mega_moe_shared_expert_input.hpp"
#include "stage/mega_moe_shared_bf16.hpp"
#include "stage/mega_moe_token_dispatch.hpp"
#include "timer/ascend_timer_device.hpp"
#include "stage/mega_moe_gmm1_activation.hpp"
#include "stage/mega_moe_gmm2_combine.hpp"
#include "stage/mega_moe_unpermute.hpp"
#include "stage/mega_moe_w8a8_unpermute_forward.hpp"
#include "mc2_common/quantize_functions.hpp"

namespace MegaMoeImpl {

using namespace AscendC;

// 预留：XType OutputType TopkWeightsType Weight1Type
#define TemplateMegaMoeA8W8WaveTypeClass                                                                    \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t CombineQuantMode, bool TopkWeightsPrefetch, bool IsGmm1Interleaved
#define TemplateMegaMoeA8W8WaveTypeFunc \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode, TopkWeightsPrefetch, IsGmm1Interleaved

template <TemplateMegaMoeA8W8WaveTypeClass>
class MegaMoeA8W8Wave {
public:
    template <int32_t QM>
    struct QuantTraits {
        using OutType = fp8_e4m3fn_t;
    };
    template <>
    struct QuantTraits<E5M2_QUANT> {
        using OutType = fp8_e5m2_t;
    };
    template <>
    struct QuantTraits<E2M1_QUANT> {
        using OutType = fp4x2_e2m1_t;
    };
    using QuantOutType = typename QuantTraits<QuantMode>::OutType;
    using QuantScaleOutType = typename std::conditional<(QuantMode >= E5M2_QUANT), fp8_e8m0_t, float>::type;
    using ActivationType = QuantOutType;
    __aicore__ inline MegaMoeA8W8Wave(){};
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1,
                                GM_ADDR weight2, GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2,
                                GM_ADDR scales, GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
                                GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
                                GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, MegaMoeTilingData* tilingData,
                                GM_ADDR tilingGM);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessWithSharedExpert(const SharedBF16Args& shared)
    {
        tokenUnpermuteConfig_.sharedOutput = shared.output;
        if (!shared.f) {
            Process();
            return;
        }
        shared_ = &shared;
        tokenUnpermuteConfig_.sharedDownRows = shared.mxW2.data ? 256U : kBf16SharedDownRows;
        tokenUnpermuteConfig_.sharedDownReady = reinterpret_cast<__gm__ int32_t*>(SharedFlag(SharedWaveFlag::Count));
        sendMaskConfig_ = CreateSendMaskConfig(params_, aivCoreIdx_ / 2);
        if constexpr (g_coreType == AIC) {
            Catlass::Arch::Resource<Catlass::Arch::Ascend950> resource;
            sharedResource_ = &resource;
            Process();
            MegaMoeSharedBF16::Fence();
        } else {
            // Shared MX quantization obtains its DMA/vector events from the active AIV pipe.
            TPipe pipe;
            Process();
            MegaMoeSharedBF16::Fence();
        }
    }
    __aicore__ inline void SetTrainingTimer(MegaMoeTrainTimerDevice* timer)
    {
        trainingTimer_ = timer;
        replica_.timer = timer;
    }
    __aicore__ inline void BindReplica(const MegaMoeBalance::ReplicaDescriptor& descriptor)
    {
        replica_.Bind(descriptor);
        replica_.weightSlotBase = descriptor[MegaMoeBalance::kForwardWeightSlotBase];
    }
    __aicore__ inline void BindForwardStaging(GM_ADDR staging)
    {
        if (staging) {
            const auto* t = params_.tilingData;
            params_.workspaceInfo.trainingRank = rankId_;
            const uint64_t flags = ((uint64_t(t->maxOutputSize) + 255) / 256 + moeExpertPerRank_) * 64;
            params_.workspaceInfo.combineRowsReady = staging;
            params_.workspaceInfo.dispatchStaging =
                (t->udmaStages & MegaMoeTransport::ForwardDispatch) ? staging + flags : nullptr;
        }
    }
    __aicore__ inline void BindTrainingState(GM_ADDR dispatch, GM_ADDR scales, GM_ADDR routes, GM_ADDR gateUp,
                                             GM_ADDR staging)
    {
        BindForwardStaging(staging);
        params_.workspaceInfo.savedDispatchBf16Ptr = scales ? nullptr : dispatch;
        params_.workspaceInfo.savedDispatchFp8Ptr = scales ? dispatch : nullptr;
        params_.workspaceInfo.savedDispatchScalePtr = scales;
        params_.workspaceInfo.savedRoutesPtr = routes;
        params_.workspaceInfo.savedGateUpPtr = gateUp;
        params_.workspaceInfo.savedPlaneRows = (uint64_t(params_.tilingData->maxOutputSize) + 31) / 32 * 32;
        params_.workspaceInfo.savedClampLimit =
            params_.tilingData->saveClipMasks ? params_.tilingData->clampLimit : -1.0f;
    }

private:
    MegaMoeBalance::MxReplica replica_;
    uint32_t nextW1Row_ = 0;
    const SharedBF16Args* shared_ = nullptr;
    Catlass::Arch::Resource<Catlass::Arch::Ascend950>* sharedResource_ = nullptr;
    __aicore__ inline GM_ADDR SharedFlag(SharedWaveFlag flag)
    {
        return reinterpret_cast<GM_ADDR>(shared_->waveFlags) +
               uint64_t(flag) * GetBlockNum() * INT_CACHELINE * sizeof(int32_t);
    }
    __aicore__ inline void SetSharedFlag(SharedWaveFlag flag, uint32_t worker, int32_t value)
    {
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(SharedFlag(flag)) + worker * INT_CACHELINE, value);
    }
    MegaMoeTrainTimerDevice* trainingTimer_ = nullptr;
    using SendMaskBufferConfig = MegaMoeSendMaskBufferConfig;
    using DispatchBufferConfig = MegaMoeDispatchBufferConfig;
    using CombineBufferConfig = WaveCombineBufferConfig;
    using UnpermuteBufferConfig = MegaMoeUnpermuteBufferConfig;
    __aicore__ inline void InitInputPrepareConfigs();
    __aicore__ inline void InitGmmConfigs(int32_t dispatchFlagSlotsPerExpert);
    __aicore__ inline void InitTokenUnpermuteConfig();

    __aicore__ inline void DispatchBuffInit();
    __aicore__ inline void SendAndQuantBuffInit();
    __aicore__ inline CombineBufferConfig InitCombineBuffers();
    __aicore__ inline void ProcessSharedExpertGmm1();
    __aicore__ inline void ProcessMoeExpertStages();
    __aicore__ inline void ProcessSharedExpertGmm2();
    __aicore__ inline void ProcessGmmPipeline();
    __aicore__ inline bool IsSameExpertTokenPosition(const ExpertTokenPosition& currentPosition,
                                                     const ExpertTokenPosition& targetPosition) const;
    __aicore__ inline void BindWaveScratch(uint32_t wave, uint32_t firstRow);
    __aicore__ inline ExpertTokenRange PlanWave(ExpertTokenPosition begin);
    __aicore__ inline void DispatchAndSendReadyRows();
    __aicore__ inline bool UsesStagedUdmaReplicaPull() const;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    __aicore__ inline uint32_t ForwardReplicaWeightWorkers() const;
    __aicore__ inline void SubmitForwardReplicaGet(uint32_t matrix, uint32_t begin, uint32_t end, uint32_t workers,
                                                   ForwardCombinePendingPeers& peers);
    __aicore__ inline void PublishForwardReplicaGet(uint32_t w1Rows, uint32_t w2Rows, uint32_t workers);
#endif
    __aicore__ inline void ReplicaWindows(GM_ADDR* windows) const;
    __aicore__ inline uint32_t ReplicaCopyBytes() const;
    __aicore__ inline bool TryPublishForwardReplicaReady(uint32_t matrix, uint32_t rows);
    __aicore__ inline void PullForwardReplica(uint32_t matrix, uint32_t firstRow = 0,
                                              uint32_t limitRow = UINT32_MAX);
    __aicore__ inline void PullWaveReplicaW1(const ExpertTokenRange& range, uint32_t wave,
                                            bool chunkedDispatch = false);
    __aicore__ inline ExpertTokenPosition DispatchNextWave(ExpertTokenPosition& dispatchPosition, uint32_t wave);
    __aicore__ inline ExpertTokenPosition ProcessGmm1Wave(ExpertTokenPosition& gmm1Position,
                                                          ExpertLoopState& gmm1ExpertState, GMMAddrInfo& gmm1AddrInfo,
                                                          GmmRuntimeState& runtimeState,
                                                          void* persistentBlockMmadContext = nullptr);
    __aicore__ inline void AdvanceStartBlockIdxForSkippedGmm1(const ExpertTokenPosition& waveBeginPosition,
                                                              const ExpertTokenPosition& waveEndPosition);
    __aicore__ inline void ProcessGmm2Wave(ExpertTokenPosition& gmm2Position,
                                           const ExpertTokenPosition& waveEndPosition, ExpertLoopState& gmm2ExpertState,
                                           GMMAddrInfo& gmm2AddrInfo, GmmRuntimeState& runtimeState,
                                           int32_t& gmm2TileSequence, uint32_t allCoreCombineExpertIndex,
                                           ExpertLoopState& allCoreCombineExpertState,
                                           void* persistentBlockMmadContext = nullptr);
    __aicore__ inline void ProcessCombineExperts(uint32_t expertBegin, uint32_t expertEnd,
                                                 ExpertLoopState& combineState, GMMAddrInfo& combineAddrInfo,
                                                 const CombineBufferConfig& bufferConfig,
                                                 uint32_t allCoreCombineExpertIndex,
                                                 const ExpertLoopState& allCoreCombineExpertState);
    __aicore__ inline UnpermuteBufferConfig InitTokenUnpermuteBuffers();

    __gm__ Mc2MoeContext* mc2Context_{nullptr};
    Params params_{};
    ExpertWeightTensorListAddrs moeWeightTensorListAddrs_{};
    __aicore__ inline ExpertWeightTensorListAddrs WeightsForSlot(uint32_t slot) const
    {
        const auto& home = params_.tilingData->homeMX;
        if (!home[0] || slot >= moeExpertPerRank_ / 2) return moeWeightTensorListAddrs_;
        return {reinterpret_cast<GM_ADDR>(home[0]), reinterpret_cast<GM_ADDR>(home[1]),
                reinterpret_cast<GM_ADDR>(home[2]), reinterpret_cast<GM_ADDR>(home[3])};
    }
    ExpertWeightTensorListAddrs sharedWeightTensorListAddrs_{};
    MoeStageCommonConfig commonConfig_{};
    GmmExecutionConfig gmmExecutionConfig_{};
    BlockWorkspaceContext countWorkspace_{};
    MoeSyncWorkspaceLayout syncWorkspaceLayout_{};
    // 单次 reset 批量元素数（与 syncWorkspaceLayout_ 描述的清零区域配套）。
    int32_t resetBatchElementCount_ = 0;
    // 输入准备各 stage（quant/mask/reset/shared-prepare/unpermute）共用的逐 AIV 任务分工。
    AivJobContext aivJob_{};
    SendMaskConfig sendMaskConfig_;
    QuantProcessConfig quantProcessConfig_;
    TokenDispatchConfig tokenDispatchConfig_;
    // Wave Combine 的逻辑任务分工（block 粒度，AIV1 门控在函数内）。
    AivJobContext waveCombineJob_{};
    TokenUnpermuteConfig tokenUnpermuteConfig_;

    uint32_t k_ = 0;
    uint32_t rankId_ = 0;
    uint32_t worldSize_ = 0;
    uint32_t gmm1TilesPerMGroup_ = 1U;
    uint32_t gmm2TilesPerMGroup_ = 1U;
    uint32_t mGroupsPerWave_ = 1U;
    uint16_t gmm1PingPongIdx_ = 0;
    uint32_t startBlockIdx_ = 0;
    uint32_t blockNum_ = GetBlockNum();
    uint32_t blockAivNum_ = GetBlockNum() * 2;
    uint32_t blockIdx_ = GetBlockIdx() / GetTaskRation();
    uint32_t aivCoreIdx_ = GetBlockIdx();
    uint16_t gmm2PingPongIdx_ = 0;
    // 共享专家相关成员
    uint32_t sharedExpertNum_ = 0;
    uint32_t moeExpertPerRank_ = 0;

    static constexpr bool GMM1_INTERLEAVED = IsGmm1Interleaved;

    /*
     * AIV1 上 Dispatch 与 Combine 分阶段复用 UB，进入 Combine 前 Dispatch 的动态 ring 已经排空：
     *   [0, 64 KiB)       Dispatch 的 cumsum 等全流程常驻状态；MoE 流水结束后复用其中最多 36 KiB，
     *                     从 GM 恢复并压紧最多 1024 个专家的 token count；
     *   [64, 160 KiB)     非量化 Combine 的 6 个 BF16 row buffer（H 最大 8 KiB）；
     *                     量化 Combine 使用 2 个 [BF16 row | FP8 data + scale] 槽及共享量化 scratch；
     *   [160, 184 KiB)    空闲；
     *   [184, 187.5 KiB)  GMM2-ready 序号的 GM 搬入与逐 AIC lane 检查区；
     *   [187.5, 200 KiB)  空闲；
     *   [200, 248 KiB)    Combine 共用的 meta-info，共 1536 token * 8 int32；
     *   [248, 256 KiB)    硬件保留，不使用。
     */
    LocalTensor<int32_t> resetTensor_;
    QuantProcessScratch<ActivationType> quantProcessScratch_;
    SharedExpertPrepareScratch<ActivationType> sharedExpertPrepareScratch_;
    SendMaskScratch sendMaskScratch_;
    TokenDispatchScratch<ActivationType> tokenDispatchScratch_;
    WaveCombineScratch waveCombineScratch_;
    TokenUnpermuteScratch tokenUnpermuteScratch_;

    static constexpr uint32_t GMM1_TILE_M = L1_TILE_M_256;
    static constexpr uint32_t EPILOGUE_TILE_M = TopkWeightsPrefetch ? L1_TILE_M_128 : L1_TILE_M_256;

    using BlockEpilogue = BlockEpilogueActivationMxQuant<ActivationType, bfloat16_t, EPILOGUE_TILE_M, L1_TILE_N,
                                                         TopkWeightsPrefetch, GMM1_INTERLEAVED>;
    using SharedBlockEpilogue =
        BlockEpilogueActivationMxQuant<ActivationType, bfloat16_t, L1_TILE_M_256, L1_TILE_N, false, GMM1_INTERLEAVED>;
    BlockEpilogue epilogueOp_;
    SharedBlockEpilogue sharedEpilogueOp_;
    MegaMoeImpl::ExceptionDumpEngine exceptionDump_;
    __gm__ MegaMoeImpl::GmmLoopCount* gmmLoopCount_{nullptr};
};

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::InitInputPrepareConfigs()
{
    aivJob_ = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_};
    quantProcessConfig_ = CreateQuantProcessConfig<ActivationType, QuantScaleOutType, TopkWeightsPrefetch,
                                                   PackedElementTraits<ActivationType>::ELEMENTS_PER_BYTE>(k_, params_);
    sendMaskConfig_ = CreateSendMaskConfig(params_, aivCoreIdx_);
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::InitGmmConfigs(
    int32_t dispatchFlagSlotsPerExpert)
{
    gmmExecutionConfig_ = {.blockJob = {.jobIndex = blockIdx_, .totalJobs = blockNum_},
                           .groupedMatmulMode = params_.tilingData->groupedMatmulMode,
                           .isPerExpertWeightTensor = params_.tilingData->isPerExpertWeightTensor,
                           .rowMajorWeight = params_.tilingData->w8a8RowMajorWeight != 0};
    countWorkspace_ = {.blockIdx = blockIdx_, .blockNum = params_.tilingData->aicNum};
    syncWorkspaceLayout_ = {.dispatchFlagSlotCountPerExpert = dispatchFlagSlotsPerExpert,
                            .activationFlagSlotCountPerExpert = dispatchFlagSlotsPerExpert,
                            .gmm1TileStatusCountPerExpert = params_.tilingData->maxTilesPerExpert};
    waveCombineJob_ = {.jobIndex = blockIdx_, .totalJobs = blockNum_};
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::InitTokenUnpermuteConfig()
{
    uint32_t quantTokenSizeBytes = 0U;
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT && g_coreType == AIV) {
        quantTokenSizeBytes = CreateQuantTokenBufferConfig(k_).quantTokenSizeBytes;
    }
    tokenUnpermuteConfig_ = {.job = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_},
                             .quantTokenSizeBytes = quantTokenSizeBytes,
                             .fullTokenChunkJobCount = params_.tilingData->unpermuteFullTokenChunkCoreCount,
                             .fullTokenChunkConfig = params_.tilingData->unpermuteConfigForFullTokenChunk,
                             .tailTokenChunkConfig = params_.tilingData->unpermuteConfigForTailTokenChunk};
}

// ========================
// Init：初始化成员并计算地址偏移
// ========================
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::Init(
    GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
    GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR scales, GM_ADDR sharedWeight1,
    GM_ADDR sharedWeight2, GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
    GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, MegaMoeTilingData* tilingData, GM_ADDR tilingGM)
{
    k_ = tilingData->h;
    worldSize_ = tilingData->epWorldSize;
    moeExpertPerRank_ = tilingData->moeExpertPerRank;
    sharedExpertNum_ = tilingData->sharedExpertNum;
    uint32_t gmm1SchedulerWidth = GMM1_INTERLEAVED ? tilingData->hiddenDim : tilingData->hiddenDim / ACTIVATION_N_HALF;
    gmm1TilesPerMGroup_ = Ops::Base::CeilDiv(gmm1SchedulerWidth, static_cast<uint32_t>(L1_TILE_N));
    gmm2TilesPerMGroup_ = Ops::Base::CeilDiv(k_, static_cast<uint32_t>(L1_TILE_N));
    mGroupsPerWave_ = tilingData->mGroupsPerWave == 0U ? 1U : tilingData->mGroupsPerWave;
    mc2Context_ = reinterpret_cast<__gm__ Mc2MoeContext*>(context);
    rankId_ = mc2Context_->epRankId;
    GM_ADDR dumpBase = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[rankId_]);
    for (int i = 0; i < worldSize_; i++) {
        g_winRankAddr_[i] = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[i]) + EXCEPTION_DUMP_REGION_SIZE;
    }
    params_.aGmAddr = x;
    params_.inputScaleGmAddr = scales;
    params_.expertIdxGmAddr = topkIds;
    moeWeightTensorListAddrs_ = {
        .weight1 = weight1, .weightScales1 = weightScales1, .weight2 = weight2, .weightScales2 = weightScales2};
    if (sharedExpertNum_ > 0U) {
        sharedWeightTensorListAddrs_ = {.weight1 = sharedWeight1,
                                        .weightScales1 = sharedWeightScales1,
                                        .weight2 = sharedWeight2,
                                        .weightScales2 = sharedWeightScales2};
    }
    params_.y2GmAddr = yOut;
    params_.expertTokenNumsOutGmAddr = expertTokenNumsOut;
    params_.probsGmAddr = topkWeights;
    params_.workspaceInfo = WorkspaceInfo(workspaceGM, tilingData);
    params_.peermemInfo = PeermemInfo(g_winRankAddr_[rankId_], tilingData, 1U);
    params_.tilingData = tilingData;
    epilogueOp_.Init({.yGmAddr = params_.workspaceInfo.activationQuantDataPtr,
                      .yScaleGmAddr = params_.workspaceInfo.activationQuantScalePtr,
                      .clampLimit = tilingData->clampLimit,
                      .actMode = tilingData->actMode,
                      .actSubMode = tilingData->actSubMode,
                      .activationAlpha = tilingData->activationAlpha,
                      .activationBeta = tilingData->activationBeta});
    commonConfig_ = {.rankId = rankId_,
                     .worldSize = worldSize_,
                     .moeExpertPerRank = moeExpertPerRank_,
                     .sharedExpertNum = sharedExpertNum_,
                     .tokenNum = tilingData->bs,
                     .topK = tilingData->topK,
                     .tokenHiddenDim = k_,
                     .gmm1OutputDim = tilingData->hiddenDim};
    const int64_t maxOutput = static_cast<int64_t>(tilingData->maxOutputSize);
    const int64_t tileM = static_cast<int64_t>(GMM1_TILE_M);
    int32_t dispatchFlagSlotsPerExpert = static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, tileM)) * INT_CACHELINE;
    InitInputPrepareConfigs();
    tokenDispatchConfig_ = CreateTokenDispatchConfig(params_, quantProcessConfig_);
    InitGmmConfigs(dispatchFlagSlotsPerExpert);
    InitTokenUnpermuteConfig();

#if !defined(ASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP)
    gmmLoopCount_ =
        MegaMoeImpl::RegisterMegaMoeExceptionDump(exceptionDump_, dumpBase, tilingGM, tilingData, params_.peermemInfo,
                                                  reinterpret_cast<GM_ADDR>(&mc2Context_->epRankId));
#else
    (void)dumpBase;
    (void)tilingGM;
    gmmLoopCount_ = nullptr;
#endif
}

// =================================================================================================
// DispatchBuffInit：申请公共 SendCount 和 Token Dispatch 函数使用的 buffer。
// =================================================================================================
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::DispatchBuffInit()
{
    DispatchBufferConfig bufferConfig{};
    if constexpr (g_coreType == AIC) {
        return;
    }

    tokenDispatchScratch_.revTokenElemCnt = k_;  // A8W8 输出 token 的元素数
    tokenDispatchScratch_.revScaleElemCnt =
        Ops::Base::CeilDiv(static_cast<int64_t>(k_), static_cast<int64_t>(MXFP_DIVISOR_SIZE)) *
        MXFP_MULTI_BASE_SIZE;  // 输出 token-scale 元素数，紧密排列

    // 与 route batch 无关的固定占用
    uint32_t cumsumInfoTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(worldSize_ * moeExpertPerRank_ * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));
    // compact route 已消除 mask 扫描，只需一份接收 index batch。
    bufferConfig = params_.tilingData->dispatchBufferConfig;
    int32_t routeItemsPerBatch = bufferConfig.routeItemsPerBatch;

    // 按既定顺序落地址。Tensor 保存所有 [expert][source rank] count 的前缀和。
    // Tensor 大小：worldSize_ * moeExpertPerRank_ * sizeof(int32_t)，向上对齐至 32 字节；
    uint32_t cumsumInfoTensorAddr = 0U;
    tokenDispatchScratch_.cumsumInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, cumsumInfoTensorAddr, cumsumInfoTensorSize / sizeof(int32_t));
    // Tensor 用途：接收 compact topkIndex 的当前 batch。
    uint32_t validTopkIndexTensorAddr = cumsumInfoTensorAddr + cumsumInfoTensorSize;
    uint32_t validTopkIndexTensorSize = Ops::Base::CeilAlign(static_cast<int64_t>(routeItemsPerBatch * sizeof(int32_t)),
                                                             static_cast<int64_t>(ALIGN_32));
    tokenDispatchScratch_.validTopkIndexTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, validTopkIndexTensorAddr, validTopkIndexTensorSize / sizeof(int32_t));
    // 路由批次 Tensor 后依次放置 copyTmp 环形缓冲区和 32B metaInfo 环形缓冲区。
    // Tensor 用途：DispatchExpertTokens 中的动态 dispatch 环形缓冲区，配合
    // EVENT_ID0..EVENT_ID(bufferCount-1) 形成软流水；
    // Host 与 Device 使用相同的 slotBytes；BF16 槽还包含专家端 H 向量化的工作区。
#ifdef DEEPEP_MEGAMOE_UDMA
    // Reserve the tail of the route-index allocation for same-peer UDMA batches.
    // Keep the payload slots at their original addresses and reserve whole index pages.
    constexpr uint32_t indexPageItems = 256;
    constexpr uint32_t wqeBytes = 64;
    constexpr uint32_t wqeRegionBytes = 512;
    static_assert(MAX_DISPATCH_BUFFER_COUNT * wqeBytes + wqeBytes - 1 <= wqeRegionBytes);
    const auto stages = params_.tilingData->udmaStages;
    const bool tuneCombine = MegaMoeTransport::UseW8A8SmallHiddenTuning(stages) &&
                             (stages & MegaMoeTransport::ForwardCombine);
    if ((params_.workspaceInfo.dispatchStaging || tuneCombine) && routeItemsPerBatch >= 2 * indexPageItems) {
        tokenDispatchConfig_.bufferConfig.routeItemsPerBatch -= indexPageItems;
        const uint32_t tail = validTopkIndexTensorAddr + validTopkIndexTensorSize - wqeRegionBytes;
        const uint32_t wqeAddr = (tail + wqeBytes - 1) / wqeBytes * wqeBytes;
        LocalTensor<uint8_t> wqe(TPosition::VECCALC, wqeAddr, MAX_DISPATCH_BUFFER_COUNT * wqeBytes);
        auto* wqeScratch = reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr());
        if (params_.workspaceInfo.dispatchStaging) tokenDispatchScratch_.wqeScratch = wqeScratch;
        if (tuneCombine && wqeAddr + 4U * wqeBytes <= WAVE_COMBINE_UB_BASE) {
            waveCombineScratch_.wqeScratch = wqeScratch;
        }
    }
#endif
    tokenDispatchScratch_.copyTmpBaseAddr = validTopkIndexTensorAddr + validTopkIndexTensorSize;
    uint32_t copyTmpTotalSize = static_cast<uint32_t>(bufferConfig.bufferCount) * tokenDispatchConfig_.slotBytes;
    uint32_t expertTokenNumsOutTensorAddr = tokenDispatchScratch_.copyTmpBaseAddr + copyTmpTotalSize;
    uint32_t expertTokenNumsOutTensorSize = Ops::Base::CeilAlign(
        static_cast<uint64_t>(moeExpertPerRank_ * sizeof(int32_t)), static_cast<uint64_t>(ALIGN_32));
    tokenDispatchScratch_.expertTokenNumsOutTensor = LocalTensor<int32_t>(
        TPosition::VECCALC, expertTokenNumsOutTensorAddr, expertTokenNumsOutTensorSize / sizeof(int32_t));
    // Tensor 用途：CopyTokensAndMetaForDispatch 中的 metaInfo 环形缓冲区，逐 token 即时写入 GM；
    // Tensor 大小：bufferCount * 32B，与 copyTmp 槽位和事件编号一一对应。
    uint32_t metaInfoTensorAddr = expertTokenNumsOutTensorAddr + expertTokenNumsOutTensorSize;
    uint32_t metaInfoReserveSize =
        static_cast<uint32_t>(bufferConfig.bufferCount) * static_cast<uint32_t>(INT32_PER_256B) * sizeof(int32_t);
    tokenDispatchScratch_.metaInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, metaInfoTensorAddr, metaInfoReserveSize / sizeof(int32_t));
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline typename MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::CombineBufferConfig
MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::InitCombineBuffers()
{
    return InitWaveCombineBuffers<CombineQuantMode, false, WAVE_COMBINE_STEADY_ROW_BUFFER_COUNT>(commonConfig_,
                                                                                                 waveCombineScratch_);
}

// ======================================================================================
// SendAndQuantBuffInit：申请公共 mask、workspace reset 和 token quant 函数使用的 buffer。
// ======================================================================================
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::SendAndQuantBuffInit()
{
    SendMaskBufferConfig bufferConfig{};
    if constexpr (g_coreType == AIC) {
        return;
    }

    // 与 route batch 无关的固定占用
    uint64_t totalFlagInt32 = static_cast<uint64_t>(params_.workspaceInfo.flagResetElementCount);
    uint32_t resetElementCountPerCore = Ops::Base::CeilDiv(totalFlagInt32, static_cast<uint64_t>(blockAivNum_));
    int32_t resetBatchElementCount = resetElementCountPerCore < static_cast<uint32_t>(DISPATCH_RESET_BATCH)
                                         ? static_cast<int32_t>(resetElementCountPerCore)
                                         : DISPATCH_RESET_BATCH;
    uint32_t resetTensorSize =
        Ops::Base::CeilAlign(static_cast<uint64_t>(resetBatchElementCount), static_cast<uint64_t>(INT32_PER_256B)) *
        sizeof(int32_t);

    uint32_t mxTempTensorSize = 2 * 1024;
    // 单个 xOutTensor 槽位与 dispatch 的 token-scale-weight 通信记录使用相同布局。
    uint32_t xOutTensorSize = quantProcessConfig_.quantTokenScaleAlignBytes;
    uint32_t xInAlignSize = Ops::Base::CeilAlign(k_, static_cast<uint32_t>(ALIGN_128)) * sizeof(bfloat16_t);
    const uint32_t routeCores = shared_ ? blockAivNum_ / 2 : blockAivNum_;
    uint32_t expertPerCoreMax = CalcSendMaskExpertCapacity(params_.tilingData, routeCores);
    uint32_t sendCntAccSize =
        Ops::Base::CeilAlign(static_cast<int64_t>(expertPerCoreMax * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));

    // 必须与 host SetAdaptiveBufferConfigs 的 quotient/remainder 分核保持一致。
    const uint32_t routeCore = shared_ ? aivCoreIdx_ / 2 : aivCoreIdx_;
    bufferConfig = routeCore < params_.tilingData->sendMaskCoreCountWithExtraExpert
                       ? params_.tilingData->sendMaskConfigForCoreWithExtraExpert
                       : params_.tilingData->sendMaskConfigForCoreWithoutExtraExpert;
    int32_t routeItemsPerBatch = bufferConfig.routeItemsPerBatch;

    // 按既定顺序落地址。routeItemsPerBatch 按 256 个 item 对齐，因此两个 int32 tensor 均天然满足 256B 对齐。
    uint32_t topkIdsTensorAddr = 0;
    uint32_t topkIdsTensorSize = static_cast<uint32_t>(routeItemsPerBatch) * static_cast<uint32_t>(sizeof(int32_t));
    sendMaskScratch_.topkIdsTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, topkIdsTensorAddr, topkIdsTensorSize / sizeof(int32_t));

    uint32_t topkIndexTensorAddr = topkIdsTensorAddr + topkIdsTensorSize;
    sendMaskScratch_.topkIndexTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, topkIndexTensorAddr, topkIdsTensorSize / sizeof(int32_t));

    uint32_t resetAddrActual = topkIndexTensorAddr + topkIdsTensorSize;
    resetTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, resetAddrActual, resetTensorSize / sizeof(int32_t));
    Duplicate<int32_t>(resetTensor_, 0, (resetTensorSize / sizeof(int32_t)));

    uint32_t mxTempTensorAddr = resetAddrActual + resetTensorSize;
    quantProcessScratch_.mxTempTensor =
        LocalTensor<uint16_t>(TPosition::VECCALC, mxTempTensorAddr, mxTempTensorSize / sizeof(uint16_t));

    uint32_t xOutTensorAddr1 = mxTempTensorAddr + mxTempTensorSize;
    quantProcessScratch_.xOutTensor0 =
        LocalTensor<ActivationType>(TPosition::VECCALC, xOutTensorAddr1, xOutTensorSize / sizeof(ActivationType));
    uint32_t xOutTensorAddr2 = xOutTensorAddr1 + xOutTensorSize;
    quantProcessScratch_.xOutTensor1 =
        LocalTensor<ActivationType>(TPosition::VECCALC, xOutTensorAddr2, xOutTensorSize / sizeof(ActivationType));

    uint32_t xInAlignAddr1 = xOutTensorAddr2 + xOutTensorSize;
    quantProcessScratch_.xInTensor0 =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, xInAlignAddr1, xInAlignSize / sizeof(bfloat16_t));
    uint32_t xInAlignAddr2 = xInAlignAddr1 + xInAlignSize;
    quantProcessScratch_.xInTensor1 =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, xInAlignAddr2, xInAlignSize / sizeof(bfloat16_t));

    uint32_t routeRingAddr = xInAlignAddr2 + xInAlignSize;
    /*
     * h%64==32（scale 组数为奇数）时，量化链路存在三处"计算不覆盖、却进入定长通信记录或参与
     * 计算"的跨 launch UB 残留：xIn 尾部（进 ComputeMaxExp 尾块 mask 内 lane）、xOut 记录的
     * scale 偶数补齐槽（ComputeScale 掩码写不到）、mxTemp 的 halfScale 补偶槽（被
     * ComputeFp8Data 尾块 E2B 广播进乘法，0×NaN 仍为 NaN）。残留呈 NaN/大指数位型时整行
     * GMM 输出被污染为 NaN，最终 combine 输出成块清零（首轮 UB 干净故仅多轮调用时显形）。
     * 此处对 [mxTempTensorAddr, routeRingAddr) 连续 span（mxTemp/xOut0/xOut1/xIn0/xIn1 五段
     * 量化 scratch）一次性清零：span 边界取 routeRingAddr、与本函数的地址推进公式同源，
     * 中间插入新 buffer 时范围自动跟随；有效区随后每 token 均被完整覆写，残留位恒为良性 0。
     * h%64==0 时不存在上述缝隙，本清零不改变任何可观测行为。
     */
    LocalTensor<int16_t> quantScratchSpan(TPosition::VECCALC, mxTempTensorAddr,
                                          (routeRingAddr - mxTempTensorAddr) / sizeof(int16_t));
    Duplicate<int16_t>(quantScratchSpan, 0, static_cast<int32_t>((routeRingAddr - mxTempTensorAddr) / sizeof(int16_t)));
    SyncFuncStatic<AscendC::HardEvent::V_MTE2, SYNC_EVENT_ID2>();
    uint32_t routeRingBytes = static_cast<uint32_t>(bufferConfig.bufferCount) * bufferConfig.bufferBytes;
    sendMaskScratch_.routeRingTensor = LocalTensor<uint8_t>(TPosition::VECCALC, routeRingAddr, routeRingBytes);
    uint32_t sendCntAccAddr = routeRingAddr + routeRingBytes;
    sendMaskScratch_.sendCntAccTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, sendCntAccAddr, sendCntAccSize / sizeof(int32_t));
    if (sharedExpertNum_ > 0U) {
        sharedExpertPrepareScratch_.copyBuffer0 = quantProcessScratch_.xOutTensor0;
        sharedExpertPrepareScratch_.copyBuffer1 = quantProcessScratch_.xOutTensor1;
    }
    resetBatchElementCount_ = resetBatchElementCount;
}

// ===============================================================
// 可选共享专家流程：依次执行共享专家 GMM1 与 SwiGLU，并在结束后重置 GMM 调度状态。
// ===============================================================
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessSharedExpertGmm1()
{
    if (gmmExecutionConfig_.blockJob.totalJobs == 0U ||
        gmmExecutionConfig_.blockJob.jobIndex >= gmmExecutionConfig_.blockJob.totalJobs) {
        return;
    }
    typename SharedBlockEpilogue::Params epilogueParams{
        .yGmAddr = params_.workspaceInfo.sharedExpertActivationDataPtr,
        .yScaleGmAddr = params_.workspaceInfo.sharedExpertActivationScalePtr,
        .clampLimit = params_.tilingData->clampLimit,
        .actMode = params_.tilingData->actMode,
        .actSubMode = params_.tilingData->actSubMode,
        .activationAlpha = params_.tilingData->activationAlpha,
        .activationBeta = params_.tilingData->activationBeta};
    sharedEpilogueOp_.Init(epilogueParams);

    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    GMMAddrInfo gmmAddrInfo{};
    int32_t vecSetSyncCom = 0;
    GmmRuntimeState runtimeState{startBlockIdx_, vecSetSyncCom, gmm1PingPongIdx_};
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationType, QuantScaleOutType, false>(
            commonConfig_, gmmExecutionConfig_, params_.workspaceInfo, sharedWeightTensorListAddrs_, sharedEpilogueOp_,
            gmmAddrInfo, sharedExpertIdx);
        RunSharedExpertGmm1ActivationStage<QuantOutType, Weight1Type, ActivationType, QuantScaleOutType, false,
                                           GMM1_TILE_M, GMM1_INTERLEAVED, true>(
            commonConfig_, gmmExecutionConfig_, params_, sharedEpilogueOp_, gmmAddrInfo, problemShape, runtimeState,
            sharedExpertIdx, nullptr, nullptr, true);
    }
    EndSync<GMM1_INTERLEAVED>(runtimeState.vecSetSyncCom, runtimeState.pingpongIdx);
    gmm1PingPongIdx_ = 0;
    startBlockIdx_ = 0;  // 共享专家 GMM1 修改了 startBlockIdx_，重置后供 MoE 专家 GMM1 使用
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessSharedExpertGmm2()
{
    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    int32_t vecSetSyncCom = 0;
    GmmRuntimeState runtimeState{startBlockIdx_, vecSetSyncCom, gmm2PingPongIdx_};
    GMMAddrInfo gmmAddrInfo{};
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm2GlobalBuffer<ActivationType, Weight1Type, QuantScaleOutType, GMM1_TILE_M>(
            commonConfig_, gmmExecutionConfig_, params_.workspaceInfo, sharedWeightTensorListAddrs_, gmmAddrInfo,
            sharedExpertIdx);
        RunGmm2ByMode<COMBINE_NO_QUANT, QuantOutType, ActivationType, Weight1Type, QuantScaleOutType, false, false,
                      GMM1_TILE_M, TopkWeightsPrefetch, true, GMM1_INTERLEAVED, true>(
            gmmExecutionConfig_, gmmAddrInfo, problemShape, runtimeState, nullptr, true);
    }
}

// ===============================================================
// Wave 模板主流程。
// ===============================================================
// 在 wave 模板内构造 Unpermute 使用的 UB 视图，并返回当前 AIV 对应的 buffer 配置。
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline typename MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::UnpermuteBufferConfig
MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::InitTokenUnpermuteBuffers()
{
    return CreateTokenUnpermuteBuffers<TopkWeightsType, CombineQuantMode>(
        tokenUnpermuteConfig_, commonConfig_.tokenHiddenDim, tokenUnpermuteScratch_);
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline bool MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::IsSameExpertTokenPosition(
    const ExpertTokenPosition& currentPosition, const ExpertTokenPosition& targetPosition) const
{
    return currentPosition.expertIdx == targetPosition.expertIdx &&
           currentPosition.tokenIndexInExpert == targetPosition.tokenIndexInExpert;
}

// 规划并 Dispatch 紧接着的一个完整 WAVE，返回更新后的全局专家位置。
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::BindWaveScratch(uint32_t wave,
                                                                                         uint32_t firstRow)
{
    if (params_.tilingData->scratchWaveSlots != 0U) {
        uint64_t physical = WaveScratchRow(wave, firstRow, firstRow, mGroupsPerWave_ * GMM1_TILE_M);
        params_.workspaceInfo.waveRowDelta = static_cast<int64_t>(physical) - firstRow;
    }
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline ExpertTokenRange MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::PlanWave(ExpertTokenPosition begin)
{
    ExpertTokenRange dispatchRange{begin, begin};
    ExpertTokenPosition plannedDispatchPosition = begin;
    uint32_t dispatchWaveMGroupCount = 0U;
    while (plannedDispatchPosition.expertIdx < moeExpertPerRank_ && dispatchWaveMGroupCount < mGroupsPerWave_) {
        ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
            params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, moeExpertPerRank_, mGroupsPerWave_,
            dispatchWaveMGroupCount, plannedDispatchPosition);
        plannedDispatchPosition = nextDispatchRange.end;
        dispatchRange.end = nextDispatchRange.end;
    }
    return dispatchRange;
}

// AIV1 supplies upcoming GMM1 rows and returns completed GMM2 rows. Blocking on
// another Cube's last N tile while its future GMM1 input is outstanding creates
// a cycle. Only drain synchronously at slot reuse or after the final Dispatch.
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::DispatchAndSendReadyRows()
{
    const auto slots = params_.tilingData->scratchWaveSlots;
    const auto buffers = InitWaveCombineBuffers<COMBINE_NO_QUANT, false, 2U>(commonConfig_, waveCombineScratch_);
    auto* counters = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.combineRowsReady);
    ExpertTokenPosition produced{}, sent{};
    ExpertTokenRange pending{};
    uint32_t producedWaves = 0, sentWaves = 0;
    bool haveRange = false;
    ForwardCombinePendingPeers dirtyUrmaPeers{};
    const bool useAsyncUrma = (params_.tilingData->udmaStages & MegaMoeTransport::ForwardCombine) &&
                              ForwardCombinePendingPeers::CanDefer(commonConfig_.worldSize);
#ifdef DEEPEP_MEGAMOE_UDMA
    const bool wideUrmaPeers = commonConfig_.worldSize > ForwardCombinePendingPeers::kWordBits;
#endif
    auto flushUrmaCombine = [&]() __aicore__ {
#ifdef DEEPEP_MEGAMOE_UDMA
        if (wideUrmaPeers ? dirtyUrmaPeers.Empty<true>() : dirtyUrmaPeers.Empty<false>()) return;
        const uint32_t qp = ForwardUdmaQueueForOwner(params_, blockIdx_);
        if (wideUrmaPeers) MegaMoeUrma::DrainForwardPeers<true>(dirtyUrmaPeers, qp);
        else MegaMoeUrma::DrainForwardPeers<false>(dirtyUrmaPeers, qp);
#endif
    };
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    const uint32_t weightWorkers = ForwardReplicaWeightWorkers();
    const bool submitWeights = blockIdx_ < weightWorkers;
    ForwardCombinePendingPeers replicaPeers{};
    uint32_t w1Rows = 0, w2Rows = 0;
    const auto retireReplica = [&]() __aicore__ {
        if (wideUrmaPeers ? replicaPeers.Empty<true>() : replicaPeers.Empty<false>()) return;
        const uint32_t weightQp = blockNum_ + blockIdx_;
        const auto retireWord = [&](uint32_t word) __aicore__ {
            uint64_t mask = replicaPeers.words[word];
            while (mask != 0ULL) {
                const uint32_t peer = word * ForwardCombinePendingPeers::kWordBits +
                                      static_cast<uint32_t>(__builtin_ctzll(mask));
                aclshmemx_udma_qp_quiet(static_cast<int>(peer), weightQp);
                mask &= mask - 1ULL;
            }
            replicaPeers.words[word] = 0ULL;
        };
        MegaMoeTrainTimerPassiveScope timer(trainingTimer_, MegaMoeTrainTimer::AIV_OWNER_W1_PUSH,
                                            0, 0, 1, weightQp, 0, 0, 0, 0, 0x4712U);
        retireWord(0U);
        if (wideUrmaPeers) retireWord(1U);
        PublishForwardReplicaGet(w1Rows, w2Rows, weightWorkers);
    };
    const auto submitReplica = [&](bool lastHomeWave) __aicore__ {
        const uint32_t f = params_.tilingData->hiddenDim / 2;
        const uint32_t w1End = lastHomeWave ? f : Min(f, w1Rows + 256U);
        const uint32_t w2End = lastHomeWave ? k_ : w1Rows == f ? Min(k_, w2Rows + 512U) : w2Rows;
        SubmitForwardReplicaGet(0U, w1Rows, w1End, weightWorkers, replicaPeers);
        SubmitForwardReplicaGet(1U, w2Rows, w2End, weightWorkers, replicaPeers);
        w1Rows = w1End;
        w2Rows = w2End;
    };
#endif
    const auto send = [&](bool blocking) __aicore__ {
        if (!haveRange) {
            pending = PlanWave(sent);
            haveRange = true;
        }
        if (trainingTimer_) trainingTimer_->SetWave(sentWaves);
        uint32_t groups = 0;
        while (!IsSameExpertTokenPosition(sent, pending.end)) {
            const uint32_t e = sent.expertIdx;
            const uint32_t rows = GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                   countWorkspace_, moeExpertPerRank_, e);
            if (sent.tokenIndexInExpert >= rows) {
                ++sent.expertIdx;
                sent.tokenIndexInExpert = 0;
                continue;
            }
            const auto count = Min(rows - sent.tokenIndexInExpert, uint32_t(L1_TILE_M_256));
            auto* flag = counters + (sent.globalTokenIndex / L1_TILE_M_256 + e) * INT_CACHELINE;
            const bool isFinalWaveMte =
                (pending.end.expertIdx >= moeExpertPerRank_) &&
                !(params_.tilingData->udmaStages & MegaMoeTransport::ForwardCombine);
            const auto owned = isFinalWaveMte
                ? GetRotatedBalancedTokenRange(count, aivCoreIdx_, blockAivNum_, sent.globalTokenIndex)
                : GetRotatedBalancedTokenRange(count, blockIdx_, blockNum_, sent.globalTokenIndex);
            if (owned.count) {
                if (!blocking && ReadGmByPassDCache(flag) < int32_t(gmm2TilesPerMGroup_)) return false;
                WaitUntilGmFlagAtLeast(flag, gmm2TilesPerMGroup_);
                MegaMoeTrainTimerPassiveScope timer(trainingTimer_, MegaMoeTrainTimer::AIV_COMBINE, e,
                                                    sent.tokenIndexInExpert + owned.start, owned.count);
                // Routing metadata stays at the logical address under slot reuse.
                const uint64_t physical = slots ? uint64_t(sentWaves % slots) * mGroupsPerWave_ * GMM1_TILE_M +
                                                      sent.globalTokenIndex - pending.begin.globalTokenIndex
                                                : sent.globalTokenIndex;
                uint32_t seq = 0;
                for (uint32_t done = 0; done < owned.count;) {
                    const auto n = Min(owned.count - done, uint32_t(WAVE_COMBINE_META_INFO_TOKEN_CAPACITY));
                    const uint32_t first = owned.start + done;
                    PreloadWaveCombineMetaInfo(params_, waveCombineScratch_, sent.globalTokenIndex + first, n, 0U);
                    auto* data = params_.workspaceInfo.gmm2MmadResPtr + physical * k_ * sizeof(bfloat16_t);
                    CombineWaveTokenRange<COMBINE_NO_QUANT>(commonConfig_, buffers, waveCombineScratch_, params_, data,
                                                            first, n, 0U, seq,
                                                            useAsyncUrma ? &dirtyUrmaPeers : nullptr);
                    DrainCombineRowBuffers(seq, buffers.rowBufferCount);
                    done += n;
                }
            }
            sent.tokenIndexInExpert += count;
            sent.globalTokenIndex += count;
            if (sent.tokenIndexInExpert == rows) {
                ++sent.expertIdx;
                sent.tokenIndexInExpert = 0;
            }
            if (!blocking && ++groups == kW8A8CombineGroupsPerTurn && !IsSameExpertTokenPosition(sent, pending.end)) {
                return false;
            }
        }
        flushUrmaCombine();
        if (slots) {
            auto* released = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.scratchReleased);
            AtomicAdd(released + (sentWaves % slots) * INT_CACHELINE, int32_t(1));
        }
        ++sentWaves;
        haveRange = false;
        return true;
    };
    const uint32_t keepAhead = (slots == 0U || slots >= 3U) ? 2U : 1U;
    while (produced.expertIdx < moeExpertPerRank_) {
        if (slots && producedWaves - sentWaves >= slots) send(true);
        if (slots && producedWaves >= slots) {
            auto* released = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.scratchReleased);
            const auto expected = (producedWaves / slots) * gmmExecutionConfig_.blockJob.totalJobs;
            WaitUntilGmFlagAtLeast(released + (producedWaves % slots) * INT_CACHELINE, int32_t(expected));
        }
        const auto range = PlanWave(produced);
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        // A short Home prefix can reach a replica before all stripes were
        // issued. Enqueue the tail before Dispatch and fence after Dispatch.
        const bool reachesReplica = submitWeights &&
            range.end.expertIdx >= static_cast<uint32_t>(replica_.desc[MegaMoeBalance::kHomeExperts]);
        if (reachesReplica) {
            if (trainingTimer_) trainingTimer_->SetWave(producedWaves);
            submitReplica(true);
        }
#endif
        BindWaveScratch(producedWaves, produced.globalTokenIndex);
        // Retain the full-Wave peer and owner mapping while advancing each
        // owner's part in bounded turns. Shorter Dispatch turns balance the
        // two-group Combine limit without moving more work to the drain.
        uint32_t dispatchRows = 16;
#ifdef DEEPEP_MEGAMOE_UDMA
        // A 16-row turn would prevent a steady segment from filling the transport window.
        if (MegaMoeTransport::UseSmallRecordDispatchWindow(*params_.tilingData)) {
            dispatchRows = MegaMoeTransport::kDispatchSmallRecordRows;
        }
#endif
        const uint32_t stepRows = (sentWaves == producedWaves) ? UINT32_MAX : dispatchRows;
        bool more;
        for (uint32_t offset = 0;; offset += stepRows) {
            if (trainingTimer_) trainingTimer_->SetWave(producedWaves);
            {
                MegaMoeTrainTimerPassiveScope dispatchTimer(
                    trainingTimer_, MegaMoeTrainTimer::AIV_DISPATCH, range.begin.expertIdx,
                    range.begin.tokenIndexInExpert, range.end.globalTokenIndex - range.begin.globalTokenIndex);
                more = DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch,
                                          CombineQuantMode == COMBINE_NO_QUANT>(
                    tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
                    g_winRankAddr_, tokenDispatchScratch_, range, offset, stepRows);
            }
            if (!more) break;
            if (sentWaves < producedWaves) send(false);
        }
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (weightWorkers) {
            if (submitWeights) {
                if (trainingTimer_) trainingTimer_->SetWave(producedWaves);
                if (reachesReplica) {
                    retireReplica();
                } else if (producedWaves >= 2U) {
                    submitReplica(false);
                }
            }
        } else
#endif
        // The last dispatch turn has retired its transfers before W1 reuses the UB.
        PullWaveReplicaW1(range, producedWaves, true);
        produced = range.end;
        ++producedWaves;
        if (sentWaves < producedWaves) send(false);
    }
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    if (submitWeights) retireReplica();
#endif
    while (sentWaves < producedWaves) send(true);
    flushUrmaCombine();
    if (trainingTimer_) trainingTimer_->SetWave(MegaMoeTrainTimerSchema::NO_WAVE);
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline bool MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::UsesStagedUdmaReplicaPull() const
{
    const auto* tiling = params_.tilingData;
    return TopkWeightsPrefetch && CombineQuantMode == COMBINE_NO_QUANT &&
           tiling->udmaStages == MegaMoeTransport::kW8A8Default &&
           k_ % 256U == 0 && tiling->hiddenDim % 512U == 0 &&
           tiling->homeMX[0] && !tiling->bf16Dispatch && shared_ && shared_->mxW2.data &&
           params_.workspaceInfo.combineRowsReady && params_.workspaceInfo.savedRoutesPtr &&
           replica_.desc && replica_.desc[MegaMoeBalance::kStagedUdmaPull] && !replica_.OwnerPush();
}

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline uint32_t MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ForwardReplicaWeightWorkers() const
{
    if (!TopkWeightsPrefetch || CombineQuantMode != COMBINE_NO_QUANT ||
        !(params_.tilingData->udmaStages & MegaMoeTransport::ForwardDispatch) ||
        !params_.workspaceInfo.combineRowsReady || !tokenDispatchScratch_.wqeScratch ||
        !replica_.desc || replica_.OwnerPush() || replica_.desc[MegaMoeBalance::kReplicaCache] ||
        !ForwardCombinePendingPeers::CanDefer(worldSize_) || k_ % 256U != 0 ||
        params_.tilingData->hiddenDim % 512U != 0) {
        return 0;
    }

    // Token and weight banks are disjoint even if SHMEM shares a Jetty
    // across several peers. Bound outstanding work across all replica slots.
    // A read aggregate uses one 64-byte SQ block per plane segment.
    const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
    if (totalQps <= blockNum_) return 0;
    const uint32_t slots = replica_.desc[MegaMoeBalance::kPhysicalExperts] -
                           replica_.desc[MegaMoeBalance::kHomeExperts];
    const uint32_t wqesPerSlot = 4U * (params_.tilingData->hiddenDim / 512U) + 2U * (k_ / 256U);
    if (uint64_t(slots) * wqesPerSlot >= shm::UDMA_SQ_BASKBLK_CNT / 4U) return 0;
    return Min(totalQps - blockNum_, blockNum_);
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::SubmitForwardReplicaGet(
    uint32_t matrix, uint32_t begin, uint32_t end, uint32_t workers, ForwardCombinePendingPeers& peers)
{
    if (begin == end) return;
    using namespace MegaMoeBalance;
    const uint32_t home = replica_.desc[kHomeExperts], slots = replica_.desc[kPhysicalExperts];
    auto* map = reinterpret_cast<__gm__ int32_t*>(replica_.desc[kPhysicalMap]) + rankId_ * slots;
    const uint32_t f = params_.tilingData->hiddenDim / 2;
    const uint32_t depth = matrix ? f : k_, rows = matrix ? k_ : f;
    const uint32_t halves = matrix ? 1U : 2U;
    const uint64_t plane = uint64_t(halves) * rows * depth;
    const uint32_t qp = blockNum_ + blockIdx_;
    auto* scratch = tokenDispatchScratch_.wqeScratch;
    const auto& w = moeWeightTensorListAddrs_;
    auto* data = matrix ? w.weight2 : w.weight1;
    auto* scale = matrix ? w.weightScales2 : w.weightScales1;
    const auto localWindow = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[rankId_]);
    for (uint32_t slot = home; slot < slots; ++slot) {
        const int expert = ReadGmByPassDCache(map + slot);
        if (expert < 0) continue;
        const uint32_t owner = expert / home;
        const auto source = replica_.WeightSource(localWindow, matrix, expert, plane);
        const uint64_t dstOffset = uint64_t(slot - replica_.weightSlotBase) * plane;
        for (uint32_t row = begin; row < end; row += 256U) {
            MegaMoeTrainTimerPassiveScope timer(trainingTimer_, matrix ? MegaMoeTrainTimer::AIV_REPLICA_W2
                                                                        : MegaMoeTrainTimer::AIV_REPLICA_W1,
                                                 slot, row, 256, qp, 256, 256, depth, depth, 0x4711U, owner);
            aclshmemx_submit_state_t batch{};
            const auto get = [&](GM_ADDR dst, GM_ADDR src, uint32_t bytes, bool submit) __aicore__ {
                // Split each plane into nearly equal 32-byte segments. The
                // workload is balanced even when the spare QP count is 24.
                const uint32_t blocks = bytes / 32U;
                const uint32_t base = blocks / workers, extra = blocks % workers;
                const uint32_t offset = (blockIdx_ * base + Min(blockIdx_, extra)) * 32U;
                const uint32_t count = (base + uint32_t(blockIdx_ < extra)) * 32U;
                if (submit) {
                    aclshmemx_udma_qp_get_nbi<uint8_t>(dst + offset, src + offset, scratch, count, owner, qp,
                                                      EVENT_ID7, aclshmemx_submit_t(batch));
                } else {
                    aclshmemx_udma_qp_get_nbi<uint8_t>(dst + offset, src + offset, scratch, count, owner, qp,
                                                      EVENT_ID7, aclshmemx_defer_t(batch));
                }
            };
            for (uint32_t half = 0; half < halves; ++half) {
                const uint64_t offset = uint64_t(half * rows + row) * depth;
                get(data + dstOffset + offset, source.data + offset, 256U * depth, false);
                get(scale + (dstOffset + offset) / 32U, source.scale + offset / 32U,
                    8U * depth, half + 1 == halves);
            }
        }
        if (worldSize_ <= ForwardCombinePendingPeers::kWordBits) peers.Mark<false>(owner);
        else peers.Mark<true>(owner);
    }
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::PublishForwardReplicaGet(
    uint32_t w1Rows, uint32_t w2Rows, uint32_t workers)
{
    using namespace MegaMoeBalance;
    DataSyncBarrier<MemDsbT::ALL>();
    const uint32_t home = replica_.desc[kHomeExperts], slots = replica_.desc[kPhysicalExperts];
    auto* map = reinterpret_cast<__gm__ int32_t*>(replica_.desc[kPhysicalMap]) + rankId_ * slots;
    for (uint32_t slot = home; slot < slots; ++slot) {
        if (ReadGmByPassDCache(map + slot) < 0) continue;
        // Each of the original consumer lines is owned by exactly one
        // weight sender, including lines for token-only AIV1 groups.
        for (uint32_t line = blockIdx_; line < blockNum_; line += workers) {
            WriteGmByPassDCache(replica_.Line(0, slot, line), int32_t(w1Rows / 256U));
            WriteGmByPassDCache(replica_.Line(1, slot, line), int32_t(w2Rows / 256U));
        }
    }
}
#endif

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ReplicaWindows(GM_ADDR* windows) const
{
    for (uint32_t r = 0; r < worldSize_; ++r)
        windows[r] = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[r]);
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline uint32_t MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ReplicaCopyBytes() const
{
    return tokenDispatchConfig_.slotBytes < 16384U ? tokenDispatchConfig_.slotBytes : 16384U;
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline bool MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::TryPublishForwardReplicaReady(
    uint32_t matrix, uint32_t rows)
{
    GM_ADDR windows[MegaMoeBalance::kMaxWorld];
    ReplicaWindows(windows);
    return replica_.TryPublishForwardReady(windows, replica_.desc[MegaMoeBalance::kBaseOffset],
                                           rankId_, matrix, rows, ReplicaCopyBytes());
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::PullForwardReplica(
    uint32_t matrix, uint32_t firstRow, uint32_t limitRow)
{
    GM_ADDR windows[MegaMoeBalance::kMaxWorld];
    ReplicaWindows(windows);
    const auto& w = moeWeightTensorListAddrs_;
    replica_.Pull(windows, replica_.desc[MegaMoeBalance::kBaseOffset], rankId_, k_,
                  params_.tilingData->hiddenDim / 2, w.weight1, w.weightScales1, w.weight2, w.weightScales2,
                  tokenDispatchScratch_.copyTmpBaseAddr, false, matrix, ReplicaCopyBytes(), firstRow, limitRow);
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::PullWaveReplicaW1(
    const ExpertTokenRange& range, uint32_t wave, bool chunkedDispatch)
{
    if (replica_.desc) {
        const uint32_t f = params_.tilingData->hiddenDim / 2;
        if (nextW1Row_ >= f) return;
        const bool stagedUdma = chunkedDispatch && UsesStagedUdmaReplicaPull();
        const bool stagedMte = shared_ && shared_->mxW2.data && !params_.tilingData->udmaStages && !replica_.OwnerPush();
        const bool staged = stagedMte || stagedUdma;
        if (stagedUdma && wave == 0 && TryPublishForwardReplicaReady(0, f)) {
            nextW1Row_ = f;
            return;
        }
        if (staged) {
            // Keep dispatch feeding home GEMMs while the same AIVs bring in W1.
            // Finish all stripes as soon as a wave reaches the replica half so
            // no ready-flag consumer can depend on a future dispatch wave.
            const bool reachesReplica = range.end.expertIdx >=
                                        static_cast<uint32_t>(replica_.desc[MegaMoeBalance::kHomeExperts]);
            // Chunked UDMA Dispatch also shares this lane with ready-row Combine.
            // Release it after one ready stripe while there are still home waves.
            const uint32_t rowsPerWave = stagedUdma ? 256U : 512U;
            const uint32_t limit = reachesReplica || f - nextW1Row_ < rowsPerWave ? f : nextW1Row_ + rowsPerWave;
            PullForwardReplica(0, nextW1Row_, limit);
            nextW1Row_ = limit;
        } else if (!staged && wave == 0) {
            PullForwardReplica(0);
        }
    }
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::DispatchNextWave(
    ExpertTokenPosition& dispatchPosition, uint32_t wave)
{
    uint32_t slots = params_.tilingData->scratchWaveSlots;
    if (slots != 0U && wave >= slots) {
        auto* released = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.scratchReleased);
        uint32_t releasedCount = (wave / slots) * gmmExecutionConfig_.blockJob.totalJobs;
        WaitUntilGmFlagAtLeast(released + (wave % slots) * INT_CACHELINE, static_cast<int32_t>(releasedCount));
    }
    BindWaveScratch(wave, dispatchPosition.globalTokenIndex);
    const auto dispatchRange = PlanWave(dispatchPosition);
    // Match W4A8's peer-balanced order for unquantized Combine. Route metadata
    // moves with each row so GMM2 still returns every result to its original slot.
    if (trainingTimer_ != nullptr) trainingTimer_->SetWave(wave);
    MegaMoeTrainTimerPassiveScope dispatchTimer(
        trainingTimer_, MegaMoeTrainTimer::AIV_DISPATCH, dispatchRange.begin.expertIdx,
        dispatchRange.begin.tokenIndexInExpert,
        dispatchRange.end.globalTokenIndex - dispatchRange.begin.globalTokenIndex);
    DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch,
                       CombineQuantMode == COMBINE_NO_QUANT>(
        tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
        g_winRankAddr_, tokenDispatchScratch_, dispatchRange);
    PullWaveReplicaW1(dispatchRange, wave);
    // 整 WAVE 的数据和 ready flag 发布完成后，再提交 Dispatch 进度。
    dispatchPosition = dispatchRange.end;
    return dispatchPosition;
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::AdvanceStartBlockIdxForSkippedGmm1(
    const ExpertTokenPosition& waveBeginPosition, const ExpertTokenPosition& waveEndPosition)
{
    if (IsSameExpertTokenPosition(waveBeginPosition, waveEndPosition) || gmmExecutionConfig_.blockJob.totalJobs == 0U) {
        return;
    }
    // AIV1 在 GMM1 时段执行 Dispatch，未进入 GMM1 scheduler。补上各 problem 的 tile 数，
    // 使后续 GMM2 与配对 AIC 从相同的 startBlockIdx 开始，不执行任何 GMM1 搬运。
    uint32_t lastExpertIdx =
        waveEndPosition.tokenIndexInExpert != 0U ? waveEndPosition.expertIdx : waveEndPosition.expertIdx - 1U;
    for (uint32_t expertIdx = waveBeginPosition.expertIdx; expertIdx <= lastExpertIdx && expertIdx < moeExpertPerRank_;
         ++expertIdx) {
        uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                     countWorkspace_, moeExpertPerRank_, expertIdx);
        uint32_t partBegin = expertIdx == waveBeginPosition.expertIdx ? waveBeginPosition.tokenIndexInExpert : 0U;
        uint32_t partEnd = (expertIdx == waveEndPosition.expertIdx && waveEndPosition.tokenIndexInExpert != 0U)
                               ? waveEndPosition.tokenIndexInExpert
                               : expertTokenCount;
        if (partEnd <= partBegin) {
            continue;
        }
        uint32_t problemMGroupCount = GetMGroupCountForRows(partEnd - partBegin, GMM1_TILE_M);
        uint32_t problemTileCount = problemMGroupCount * gmm1TilesPerMGroup_;
        startBlockIdx_ = (startBlockIdx_ + problemTileCount) % gmmExecutionConfig_.blockJob.totalJobs;
    }
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessGmm1Wave(
    ExpertTokenPosition& gmm1Position, ExpertLoopState& gmm1ExpertState, GMMAddrInfo& gmm1AddrInfo,
    GmmRuntimeState& runtimeState, void* persistentBlockMmadContext)
{
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            return gmm1Position;
        }
    }

    uint32_t processedMGroupCount = 0U;
    while (gmm1Position.expertIdx < moeExpertPerRank_ && processedMGroupCount < mGroupsPerWave_) {
        if (gmm1Position.tokenIndexInExpert == 0U) {
            if (!gmm1ExpertState.expertCountTableReady) {
                WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_,
                                                0U);
                gmm1ExpertState.expertCountTableReady = true;
            }
            uint32_t expertTokenCount =
                GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_,
                                                 moeExpertPerRank_, gmm1Position.expertIdx);
            UpdateExpertLoopState(gmm1ExpertState, gmm1Position.expertIdx, expertTokenCount);
        }

        uint64_t expertRowCount = Get<M_VALUE>(gmm1ExpertState.problemShape);
        if (expertRowCount == 0U || gmm1Position.tokenIndexInExpert >= expertRowCount) {
            ++gmm1Position.expertIdx;
            gmm1Position.tokenIndexInExpert = 0U;
            continue;
        }

        uint32_t remainingMGroupCount = mGroupsPerWave_ - processedMGroupCount;
        uint32_t waveEndTokenIndexInExpert = GetWaveEndRowOffsetInExpert(
            expertRowCount, gmm1Position.tokenIndexInExpert, remainingMGroupCount, GMM1_TILE_M);
        uint32_t waveRowCount = waveEndTokenIndexInExpert - gmm1Position.tokenIndexInExpert;
        uint32_t problemMGroupCount = GetMGroupCountForRows(waveRowCount, GMM1_TILE_M);
        bool skipGmm1Problem = false;
        if constexpr (g_coreType == AIC) {
            uint32_t problemTileCount = problemMGroupCount * gmm1TilesPerMGroup_;
            skipGmm1Problem = HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob,
                                                           runtimeState.startBlockIdx);
        }
        if (skipGmm1Problem) {
            processedMGroupCount += problemMGroupCount;
            gmm1Position.tokenIndexInExpert = waveEndTokenIndexInExpert;
            gmm1Position.globalTokenIndex += waveRowCount;
            if (gmm1Position.tokenIndexInExpert >= expertRowCount) {
                ++gmm1Position.expertIdx;
                gmm1Position.tokenIndexInExpert = 0U;
            }
            continue;
        }
        gmm1AddrInfo.replica = replica_;
        gmm1AddrInfo.replicaSlot = gmm1Position.expertIdx;
        ProblemShape gmm1WaveProblemShape = gmm1ExpertState.problemShape;
        Get<M_VALUE>(gmm1WaveProblemShape) = waveEndTokenIndexInExpert - gmm1Position.tokenIndexInExpert;
        UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationType, QuantScaleOutType,
                                        PackedElementTraits<QuantOutType>::ELEMENTS_PER_BYTE, false,
                                        TopkWeightsPrefetch>(
            gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, WeightsForSlot(gmm1Position.expertIdx), epilogueOp_,
            gmm1AddrInfo, gmm1ExpertState, gmm1Position.tokenIndexInExpert, gmm1TilesPerMGroup_);
        /*
         * 只有该 problem 从第 0 行覆盖到专家尾，后续 Wave 才不会再次读取同一份 GMM1 权重。
         * 热点专家的任一 Wave problem 都为 false，即使本次不足 256 行也保留正常 L2 cache。
         */
        bool isWholeExpert =
            gmm1Position.tokenIndexInExpert == 0U && static_cast<uint64_t>(waveEndTokenIndexInExpert) == expertRowCount;
        const bool savedEager = gmm1AddrInfo.eagerPublish;
        if (static_cast<uint64_t>(waveEndTokenIndexInExpert) >= expertRowCount &&
            gmm1Position.expertIdx + 1U >= moeExpertPerRank_) {
            gmm1AddrInfo.eagerPublish = true;
        }
        uint32_t waveTokenStartIndex =
            static_cast<uint32_t>(gmm1ExpertState.globalTokenStartIndex) + gmm1Position.tokenIndexInExpert;
        {
            MegaMoeTrainTimerPassiveScope timer(g_coreType == AIC ? trainingTimer_ : nullptr,
                                                MegaMoeTrainTimer::AIC_GMM1, gmm1Position.expertIdx,
                                                gmm1Position.tokenIndexInExpert, waveRowCount);
            RunGmm1GenericByWeightFormat<QuantOutType, ActivationType, QuantScaleOutType, GMM1_TILE_M, EPILOGUE_TILE_M,
                                         TopkWeightsPrefetch, GMM1_INTERLEAVED, true>(
                gmmExecutionConfig_, params_, epilogueOp_, gmm1AddrInfo, gmm1WaveProblemShape, waveTokenStartIndex,
                runtimeState, gmm1Position.expertIdx, persistentBlockMmadContext, isWholeExpert);
        }
        gmm1AddrInfo.eagerPublish = savedEager;

        processedMGroupCount += problemMGroupCount;
        gmm1Position.tokenIndexInExpert = waveEndTokenIndexInExpert;
        gmm1Position.globalTokenIndex += waveRowCount;
        if (gmm1Position.tokenIndexInExpert >= expertRowCount) {
            ++gmm1Position.expertIdx;
            gmm1Position.tokenIndexInExpert = 0U;
        }
    }
    return gmm1Position;
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessGmm2Wave(
    ExpertTokenPosition& gmm2Position, const ExpertTokenPosition& waveEndPosition, ExpertLoopState& gmm2ExpertState,
    GMMAddrInfo& gmm2AddrInfo, GmmRuntimeState& runtimeState, int32_t& gmm2TileSequence,
    uint32_t allCoreCombineExpertIndex, ExpertLoopState& allCoreCombineExpertState,
    void* persistentBlockMmadContext)
{
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT && g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            return;
        }
    }

    while (!IsSameExpertTokenPosition(gmm2Position, waveEndPosition) && gmm2Position.expertIdx < moeExpertPerRank_) {
        if (gmm2Position.tokenIndexInExpert == 0U) {
            uint32_t expertTokenCount =
                GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_,
                                                 moeExpertPerRank_, gmm2Position.expertIdx);
            UpdateExpertLoopState(gmm2ExpertState, gmm2Position.expertIdx, expertTokenCount);
        }

        uint64_t expertRowCount = Get<M_VALUE>(gmm2ExpertState.problemShape);
        if (expertRowCount == 0U || gmm2Position.tokenIndexInExpert >= expertRowCount) {
            ++gmm2Position.expertIdx;
            gmm2Position.tokenIndexInExpert = 0U;
            continue;
        }

        uint32_t waveEndTokenIndexInExpert = static_cast<uint32_t>(expertRowCount);
        if (gmm2Position.expertIdx == waveEndPosition.expertIdx) {
            waveEndTokenIndexInExpert = waveEndPosition.tokenIndexInExpert;
        }
        uint32_t waveRowCount = waveEndTokenIndexInExpert - gmm2Position.tokenIndexInExpert;
        uint32_t problemMGroupCount = GetMGroupCountForRows(waveRowCount, GMM1_TILE_M);
        bool skipGmm2Problem = false;
        if constexpr (g_coreType == AIC) {
            uint32_t problemTileCount = problemMGroupCount * gmm2TilesPerMGroup_;
            skipGmm2Problem = HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob,
                                                           runtimeState.startBlockIdx);
        }
        if (skipGmm2Problem) {
            gmm2Position.tokenIndexInExpert = waveEndTokenIndexInExpert;
            gmm2Position.globalTokenIndex += waveRowCount;
            if (gmm2Position.tokenIndexInExpert >= expertRowCount) {
                if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
                    NotifyWaveGmm2Ready(waveCombineJob_, params_, gmm2Position.expertIdx);
                }
                ++gmm2Position.expertIdx;
                gmm2Position.tokenIndexInExpert = 0U;
            }
            continue;
        }

        gmm2AddrInfo.replica = replica_;
        gmm2AddrInfo.replicaSlot = gmm2Position.expertIdx;
        ProblemShape gmm2WaveProblemShape = gmm2ExpertState.problemShape;
        Get<M_VALUE>(gmm2WaveProblemShape) = waveEndTokenIndexInExpert - gmm2Position.tokenIndexInExpert;
        UpdateMoeExpertGmm2GlobalBuffer<Weight1Type, ActivationType, QuantScaleOutType>(
            gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, WeightsForSlot(gmm2Position.expertIdx), gmm2AddrInfo,
            gmm2ExpertState, gmm2Position.tokenIndexInExpert);
        if (params_.workspaceInfo.combineRowsReady) {
            const uint64_t group = uint64_t(gmm2Position.globalTokenIndex) / L1_TILE_M_256 + gmm2Position.expertIdx;
            gmm2AddrInfo.combineRowsReady =
                reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.combineRowsReady) + group * INT_CACHELINE;
        }
        if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
            gmm2AddrInfo.gmmToEpilogueFlag =
                reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
                static_cast<uint64_t>(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
        }
        // GMM2 与 GMM1 使用相同保护：只有完整专家 problem 才允许进一步判断是否绕过 L2。
        bool isWholeExpert =
            gmm2Position.tokenIndexInExpert == 0U && static_cast<uint64_t>(waveEndTokenIndexInExpert) == expertRowCount;
        int32_t* tileSequence = nullptr;
        if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
            tileSequence = &gmm2TileSequence;
        }
        {
            constexpr auto stage = g_coreType == AIC ? MegaMoeTrainTimer::AIC_GMM2 : MegaMoeTrainTimer::AIV_COMBINE;
            auto* timer = g_coreType == AIC || GetSubBlockIdx() == 1U ? trainingTimer_ : nullptr;
            MegaMoeTrainTimerPassiveScope gmmTimer(timer, stage, gmm2Position.expertIdx,
                                                   gmm2Position.tokenIndexInExpert, waveRowCount);
            RunGmm2ByMode<COMBINE_NO_QUANT, QuantOutType, ActivationType, Weight1Type, QuantScaleOutType, false, false,
                          GMM1_TILE_M, TopkWeightsPrefetch, false, GMM1_INTERLEAVED, true,
                          CombineQuantMode == COMBINE_NO_QUANT>(
                gmmExecutionConfig_, gmm2AddrInfo, gmm2WaveProblemShape, runtimeState, persistentBlockMmadContext,
                isWholeExpert, gmm2Position.tokenIndexInExpert, &params_, tileSequence);
        }

        gmm2Position.tokenIndexInExpert = waveEndTokenIndexInExpert;
        gmm2Position.globalTokenIndex += waveRowCount;
        if (gmm2Position.tokenIndexInExpert >= expertRowCount) {
            if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
                if constexpr (g_coreType == AIV) {
                    if (GetSubBlockIdx() == 0U && gmm2Position.expertIdx == allCoreCombineExpertIndex) {
                        allCoreCombineExpertState = gmm2ExpertState;
                    }
                }
                NotifyWaveGmm2Ready(waveCombineJob_, params_, gmm2Position.expertIdx);
            }
            ++gmm2Position.expertIdx;
            gmm2Position.tokenIndexInExpert = 0U;
        }
    }
}

// 量化 Combine 保持原有专家粒度：只消费当前 WAVE 已完整完成的专家，最后一个非空专家由全部 AIV 处理。
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessCombineExperts(
    uint32_t expertBegin, uint32_t expertEnd, ExpertLoopState& combineState, GMMAddrInfo& combineAddrInfo,
    const CombineBufferConfig& bufferConfig, uint32_t allCoreCombineExpertIndex,
    const ExpertLoopState& allCoreCombineExpertState)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() == 0U) {
        if (allCoreCombineExpertIndex < expertBegin || allCoreCombineExpertIndex >= expertEnd) {
            return;
        }
        CombineBufferConfig activeBufferConfig =
            PrepareFinalWaveCombineBuffers<CombineQuantMode>(commonConfig_, bufferConfig, waveCombineScratch_);
        UpdateMoeExpertCombineGlobalBuffer(params_.workspaceInfo, combineAddrInfo, allCoreCombineExpertState);
        uint32_t rowSequence = 0U;
        RunWaveCombineStage<CombineQuantMode, true>(commonConfig_, waveCombineJob_, activeBufferConfig,
                                                    waveCombineScratch_, params_, combineAddrInfo,
                                                    allCoreCombineExpertState, allCoreCombineExpertIndex, rowSequence);
        DrainCombineRowBuffers(rowSequence, activeBufferConfig.rowBufferCount);
        return;
    }

    CombineBufferConfig activeBufferConfig = bufferConfig;
    uint32_t rowSequence = 0U;
    for (uint32_t expertIdx = expertBegin; expertIdx < expertEnd; ++expertIdx) {
        uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                     countWorkspace_, moeExpertPerRank_, expertIdx);
        UpdateExpertLoopState(combineState, expertIdx, expertTokenCount);
        if (expertTokenCount == 0U) {
            continue;
        }
        bool useAllAivCores = expertIdx == allCoreCombineExpertIndex;
        UpdateMoeExpertCombineGlobalBuffer(params_.workspaceInfo, combineAddrInfo, combineState);
        if (useAllAivCores) {
            activeBufferConfig =
                PrepareFinalWaveCombineBuffers<CombineQuantMode>(commonConfig_, bufferConfig, waveCombineScratch_);
            RunWaveCombineStage<CombineQuantMode, true>(commonConfig_, waveCombineJob_, activeBufferConfig,
                                                        waveCombineScratch_, params_, combineAddrInfo, combineState,
                                                        combineState.expertIdx, rowSequence);
        } else {
            RunWaveCombineStage<CombineQuantMode>(commonConfig_, waveCombineJob_, activeBufferConfig,
                                                  waveCombineScratch_, params_, combineAddrInfo, combineState,
                                                  combineState.expertIdx, rowSequence);
        }
    }
    DrainCombineRowBuffers(rowSequence, activeBufferConfig.rowBufferCount);
}

/*
 * 按动态 WAVE 边界滚动执行 A8W8 MoE 流水。AIV1 启动时连续准备 W0/W1，稳态消费已准备 WAVE 的同时
 * Dispatch 下一 WAVE，始终保持一轮 lookahead。每次先规划完整 WAVE 的 [begin, end) 范围，再通过统一的
 * DispatchTokenRange 执行搬运和 ready 发布；GMM1、Activation、GMM2 与 Combine 复用同一 WAVE 终点。
 */
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessMoeExpertStages()
{
    // GMM1/GMM2 交错流水只记录一次阶段入口，各 Wave 完成轮次由独立计数记录。
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::MOE_GMM1_ACTIVATION);
    uint64_t gmm1Count = 0U;
    uint64_t gmm2Count = 0U;
    tokenDispatchScratch_.expertRevNumsGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertRevTokenNumsPtr));
    DispatchBuffInit();
    CombineBufferConfig combineBufferConfig{};
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        combineBufferConfig = InitCombineBuffers();
    }
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            {
                MegaMoeTrainTimerFixedScope timer(trainingTimer_, MegaMoeTrainTimer::AIV_COUNT_EXCHANGE);
                PrepareMoeExpertTokenCountTable(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
            }
            // The input handshake retires inbox clears on every rank. Service
            // outgoing replicas even on a source with no local dispatch wave.
            if constexpr (TopkWeightsPrefetch) {
                if (replica_.OwnerPush()) {
                    GM_ADDR windows[MegaMoeBalance::kMaxWorld];
                    for (uint32_t r = 0; r < worldSize_; ++r)
                        windows[r] = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[r]);
                    const auto& w = moeWeightTensorListAddrs_;
                    replica_.Push(windows, rankId_, worldSize_, k_, params_.tilingData->hiddenDim / 2,
                                  w.weight1, w.weightScales1, w.weight2, w.weightScales2,
                                  tokenDispatchScratch_.copyTmpBaseAddr);
                }
            }
        } else if (shared_) {
            // AIV1 exchanges counts and starts Dispatch; AIV0 produces Down's MXFP8 input.
            WaitForAllCoreFlags(SharedFlag(SharedWaveFlag::GateUpDone), GetBlockNum());
        }
    }

    if constexpr (g_coreType == AIV && CombineQuantMode == COMBINE_NO_QUANT) {
        if (GetSubBlockIdx() == 1U && params_.workspaceInfo.combineRowsReady) {
            DispatchAndSendReadyRows();
            ExportCompactExpertTokenCounts(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
            return;
        }
    }
    bool stagedW2 = false;
    uint32_t nextW2Row = 0;
    if constexpr (g_coreType == AIV) {
        if (replica_.desc && GetSubBlockIdx() == 0U
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
            && ForwardReplicaWeightWorkers() == 0U
#endif
        ) {
            const bool stagedUdmaW2 = UsesStagedUdmaReplicaPull();
            const bool stagedMteW2 = TopkWeightsPrefetch && CombineQuantMode == COMBINE_NO_QUANT &&
                                     shared_ && shared_->mxW2.data && !params_.tilingData->udmaStages &&
                                     !replica_.OwnerPush() && params_.workspaceInfo.savedRoutesPtr;
            stagedW2 = stagedMteW2 || stagedUdmaW2;
            if (!stagedW2) {
                PullForwardReplica(1);
            } else if (stagedUdmaW2 && TryPublishForwardReplicaReady(1, k_)) {
                nextW2Row = k_;
            }
        }
    }
    MegaMoeSharedBF16::ActivationCursor activation{shared_, trainingTimer_, static_cast<uint32_t>(GetBlockIdx() / 2)};
    GMMAddrInfo gmm1AddrInfo{};
        int32_t ubSequence = 0;
    if constexpr (g_coreType == AIV) {
        if (shared_ && GetSubBlockIdx() == 0U) gmm1AddrInfo.sharedActivation = &activation;
    }
    if constexpr (!TopkWeightsPrefetch && !GMM1_INTERLEAVED) {
        if (shared_) {
            gmm1AddrInfo.gmm1UbTicket =
                reinterpret_cast<__gm__ int32_t*>(SharedFlag(SharedWaveFlag::RoutedTilePending)) +
                blockIdx_ * INT_CACHELINE;
            gmm1AddrInfo.gmm1UbSequence = &ubSequence;
        }
    }
    GMMAddrInfo gmm2AddrInfo{};
    GMMAddrInfo combineAddrInfo{};
#ifdef DEEPEP_MEGAMOE_TIMER
    gmm1AddrInfo.trainingTimer = trainingTimer_;
    gmm2AddrInfo.trainingTimer = trainingTimer_;
#endif
    ExpertLoopState gmm1ExpertState = CreateExpertLoopState(commonConfig_);
    ExpertLoopState gmm2ExpertState = CreateExpertLoopState(commonConfig_);
    ExpertLoopState combineExpertState = CreateExpertLoopState(commonConfig_);
    ExpertLoopState allCoreCombineExpertState = CreateExpertLoopState(commonConfig_);
    if (shared_ && shared_->mxX.data && blockNum_ > 0U) {
        // Rotate routed GMM1 start block past the extra Shared Gate+Up tiles so early-finishing AICs
        // absorb the next wave's remainder tiles instead of double-loading blockIdx 0..(rem-1).
        const uint32_t shTiles = 2U * Ops::Base::CeilDiv(shared_->m, 256U) * Ops::Base::CeilDiv(shared_->f, 256U);
        startBlockIdx_ = shTiles % blockNum_;
    }
    int32_t vecSetSyncCom = 0;
    int32_t gmm2TileSequence = 0;
    GmmRuntimeState gmm1RuntimeState{startBlockIdx_, vecSetSyncCom, gmm1PingPongIdx_};

    ExpertTokenPosition waveBeginPosition{};
    ExpertTokenPosition dispatchPosition{};
    ExpertTokenPosition gmm1Position{};
    ExpertTokenPosition gmm2Position{};
    ExpertTokenPosition preparedWaveEndPosition{};
    bool hasPreparedWave = false;
    uint32_t wave = 0U;
    uint32_t combineBeginExpertIndex = 0U;
    uint32_t allCoreCombineExpertIndex = moeExpertPerRank_;

    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            if (gmm1AddrInfo.sharedActivation) {
                auto* ready = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr) +
                              countWorkspace_.blockIdx * INT_CACHELINE;
                while (ReadGmByPassDCache(ready) == 0 && activation.RunTile()) {
                }
            }
            WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_, 0U);
        }
        if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
            for (uint32_t expertEnd = moeExpertPerRank_; expertEnd > 0U; --expertEnd) {
                uint32_t expertIdx = expertEnd - 1U;
                uint64_t countOffset =
                    GetExpertCountWorkspaceOffset(countWorkspace_, moeExpertPerRank_, expertIdx, true);
                __gm__ int32_t* expertTokenCountAddr =
                    reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertRevTokenNumsPtr) + countOffset;
                if (AscendC::ReadGmByPassDCache(expertTokenCountAddr) != 0) {
                    allCoreCombineExpertIndex = expertIdx;
                    break;
                }
            }
        }
    }

    const uint32_t slots = params_.tilingData->scratchWaveSlots;
    const bool lagGmm2 =
        params_.workspaceInfo.savedRoutesPtr != nullptr && params_.tilingData->bs >= 512 && (slots == 0 || slots >= 3);
    using PersistentMxMmad = GmmKernel::CatlassMxMatmul<
        GmmKernel::MxMatmulKey<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, false>>;
    using PersistentMmadContext = GmmKernel::BlockMmadContext<PersistentMxMmad>;
    struct PersistentMmadHolder : PersistentMmadContext {
        __aicore__ inline static void* operator new(size_t, void* address)
        {
            return address;
        }
    };
    struct EmptyMmadHolder {};
    using MmadStorage = std::conditional_t<g_coreType == AIC, PersistentMmadHolder, EmptyMmadHolder>;
    alignas(MmadStorage) uint8_t persistentMmadStorage[sizeof(MmadStorage)];
    PersistentMmadHolder* persistentMmadHolder = nullptr;
    if constexpr (g_coreType == AIC) {
        // The row-major and NZ paths use their own GEMM contexts and fixed events.
        if (!gmmExecutionConfig_.rowMajorWeight &&
            gmmExecutionConfig_.groupedMatmulMode != GROUPED_MATMUL_MODE_A8W8_NZ &&
            gmmExecutionConfig_.groupedMatmulMode != GROUPED_MATMUL_MODE_A4W4_NZ) {
            persistentMmadHolder = new (persistentMmadStorage) PersistentMmadHolder;
        }
    }
    void* persistentMmadPtr = static_cast<PersistentMmadContext*>(persistentMmadHolder);
    uint32_t gmm2StartBlock = startBlockIdx_;
    ExpertTokenRange pending{};
    ExpertTokenRange lastWaveRange{};
    const auto finishWave = [&](uint32_t computeWave, const ExpertTokenRange& range) __aicore__ {
        BindWaveScratch(computeWave, range.begin.globalTokenIndex);
        if (trainingTimer_ != nullptr) trainingTimer_->SetWave(computeWave);
        gmm2AddrInfo.eagerPublish = (range.end.expertIdx >= moeExpertPerRank_);
        GmmRuntimeState gmm2RuntimeState{lagGmm2 ? gmm2StartBlock : startBlockIdx_, vecSetSyncCom, gmm2PingPongIdx_};
        ProcessGmm2Wave(gmm2Position, range.end, gmm2ExpertState, gmm2AddrInfo, gmm2RuntimeState, gmm2TileSequence,
                        allCoreCombineExpertIndex, allCoreCombineExpertState, persistentMmadPtr);
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
        if constexpr (g_coreType == AIV && CombineQuantMode == COMBINE_NO_QUANT) {
            uint32_t slots = params_.tilingData->scratchWaveSlots;
            if (slots != 0U && GetSubBlockIdx() == 1U) {
                // ProcessGmm2Wave waits for every tile assigned to this sender and
                // drains its remote stores before returning, including tail tiles.
                auto* released = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.scratchReleased);
                SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID4>();
                AscendC::AtomicAdd(released + (computeWave % slots) * INT_CACHELINE, int32_t(1));
            }
        }
        if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
            uint32_t combineEndExpertIndex = range.end.expertIdx;
            ProcessCombineExperts(combineBeginExpertIndex, combineEndExpertIndex, combineExpertState, combineAddrInfo,
                                  combineBufferConfig, allCoreCombineExpertIndex, allCoreCombineExpertState);
            combineBeginExpertIndex = combineEndExpertIndex;
        }
    };

    while (waveBeginPosition.expertIdx < moeExpertPerRank_) {
        if (trainingTimer_ != nullptr) trainingTimer_->SetWave(wave);
        const uint32_t waveStartBlockIndex = startBlockIdx_;
        BindWaveScratch(wave, waveBeginPosition.globalTokenIndex);
        gmm1AddrInfo.eagerPublish = (wave == 0U) || (commonConfig_.tokenNum <= 1024U);
        ExpertTokenPosition waveEndPosition =
            ProcessGmm1Wave(gmm1Position, gmm1ExpertState, gmm1AddrInfo, gmm1RuntimeState, persistentMmadPtr);
        if constexpr (g_coreType == AIV && TopkWeightsPrefetch && CombineQuantMode == COMBINE_NO_QUANT) {
            if (stagedW2 && nextW2Row < k_) {
                // Each GMM1 epilogue has returned its UB scratch. Feed home
                // activation first, then fetch a few W2 stripes between waves.
                // Complete the prefix before any wave containing a replica
                // can enter GMM2. GMM1 only consumes W1, even on replica slots.
                const bool reachesReplica = waveEndPosition.expertIdx >=
                    static_cast<uint32_t>(replica_.desc[MegaMoeBalance::kHomeExperts]);
                constexpr uint32_t rowsPerWave = 4 * 256;
                const uint32_t limit = reachesReplica || k_ - nextW2Row < rowsPerWave ? k_ : nextW2Row + rowsPerWave;
                PullForwardReplica(1, nextW2Row, limit);
                nextW2Row = limit;
            }
        }
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                waveEndPosition = hasPreparedWave ? preparedWaveEndPosition : DispatchNextWave(dispatchPosition, wave);
                if (waveEndPosition.expertIdx < moeExpertPerRank_) {
                    preparedWaveEndPosition = DispatchNextWave(dispatchPosition, wave + 1U);
                    hasPreparedWave = true;
                } else {
                    hasPreparedWave = false;
                }
                // Dispatch can prepare the next slot. Combine consumes the current one.
                BindWaveScratch(wave, waveBeginPosition.globalTokenIndex);
                if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
                    AdvanceStartBlockIdxForSkippedGmm1(waveBeginPosition, waveEndPosition);
                }
            }
        }
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
        const uint32_t gmm1EndBlockIndex = startBlockIdx_;

        const ExpertTokenRange current{waveBeginPosition, waveEndPosition};
        lastWaveRange = current;
        if (lagGmm2) {
            if (wave != 0) finishWave(wave - 1, pending);
            pending = current;
        } else {
            finishWave(wave, current);
        }

        const bool hasNextWave = waveEndPosition.expertIdx < moeExpertPerRank_;
        const bool fixedRoleResonance =
            startBlockIdx_ == waveStartBlockIndex && gmm1EndBlockIndex != waveStartBlockIndex;
        if (!lagGmm2 && hasNextWave && fixedRoleResonance) {
            startBlockIdx_ = gmm1EndBlockIndex;
        }

        waveBeginPosition = waveEndPosition;
        ++wave;
    }

    if (lagGmm2 && wave != 0) finishWave(wave - 1, pending);
    if constexpr (g_coreType == AIV) {
        if (gmm1AddrInfo.sharedActivation) {
            while (activation.RunTile()) {
            }
            SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID0>();
            SetSharedFlag(SharedWaveFlag::ActivationDone, GetBlockIdx() / 2, 1);
        }
    }
    if constexpr (g_coreType == AIV && CombineQuantMode == COMBINE_NO_QUANT) {
        if (GetSubBlockIdx() == 0U && wave != 0U && params_.workspaceInfo.combineRowsReady != nullptr &&
            !(params_.tilingData->udmaStages & MegaMoeTransport::ForwardCombine)) {
            PipeBarrier<PIPE_ALL>();
            const uint32_t finalWaveIdx = wave - 1U;
            const auto buffers = InitWaveCombineBuffers<COMBINE_NO_QUANT, true, 4U>(commonConfig_, waveCombineScratch_);
            auto* counters = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.combineRowsReady);
            ExpertTokenPosition sent = lastWaveRange.begin;
            if (trainingTimer_) trainingTimer_->SetWave(finalWaveIdx);
            while (!IsSameExpertTokenPosition(sent, lastWaveRange.end)) {
                const uint32_t e = sent.expertIdx;
                const uint32_t rows = GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                       countWorkspace_, moeExpertPerRank_, e);
                if (sent.tokenIndexInExpert >= rows) {
                    ++sent.expertIdx;
                    sent.tokenIndexInExpert = 0U;
                    continue;
                }
                const auto count = Min(rows - sent.tokenIndexInExpert, uint32_t(L1_TILE_M_256));
                auto* flag = counters + (sent.globalTokenIndex / L1_TILE_M_256 + e) * INT_CACHELINE;
                const auto owned = GetRotatedBalancedTokenRange(count, aivCoreIdx_, blockAivNum_, sent.globalTokenIndex);
                if (owned.count) {
                    WaitUntilGmFlagAtLeast(flag, gmm2TilesPerMGroup_);
                    MegaMoeTrainTimerPassiveScope timer(trainingTimer_, MegaMoeTrainTimer::AIV_COMBINE, e,
                                                        sent.tokenIndexInExpert + owned.start, owned.count);
                    const uint64_t physical = slots ? uint64_t(finalWaveIdx % slots) * mGroupsPerWave_ * GMM1_TILE_M +
                                                          sent.globalTokenIndex - lastWaveRange.begin.globalTokenIndex
                                                    : sent.globalTokenIndex;
                    uint32_t seq = 0U;
                    for (uint32_t done = 0U; done < owned.count;) {
                        const auto n = Min(owned.count - done, uint32_t(WAVE_COMBINE_META_INFO_TOKEN_CAPACITY));
                        const uint32_t first = owned.start + done;
                        PreloadWaveCombineMetaInfo(params_, waveCombineScratch_, sent.globalTokenIndex + first, n, 0U);
                        auto* data = params_.workspaceInfo.gmm2MmadResPtr + physical * k_ * sizeof(bfloat16_t);
                        CombineWaveTokenRange<COMBINE_NO_QUANT>(commonConfig_, buffers, waveCombineScratch_, params_,
                                                                data, first, n, 0U, seq);
                        done += n;
                    }
                    DrainCombineRowBuffers(seq, buffers.rowBufferCount);
                }
                sent.tokenIndexInExpert += count;
                sent.globalTokenIndex += count;
                if (sent.tokenIndexInExpert == rows) {
                    ++sent.expertIdx;
                    sent.tokenIndexInExpert = 0U;
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    if (trainingTimer_ != nullptr) trainingTimer_->SetWave(MegaMoeTrainTimerSchema::NO_WAVE);
    if constexpr (!TopkWeightsPrefetch) {
        if (!gmm1AddrInfo.gmm1UbTicket) EndSync<GMM1_INTERLEAVED>(vecSetSyncCom, gmm1PingPongIdx_);
    }
    gmm1PingPongIdx_ = 0;
    ExportCompactExpertTokenCounts(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
    if constexpr (g_coreType == AIC) {
        if (persistentMmadHolder != nullptr) {
            persistentMmadHolder->~PersistentMmadHolder();
        }
    }
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessGmmPipeline()
{
    if (sharedExpertNum_ > 0) {
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::SHARED_EXPERT_GMM1);
        ProcessSharedExpertGmm1();
    }

    // 等待所有 rank 完成本轮输入准备，再读取远端 dispatch 数据。
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::CROSS_RANK_SYNC_INPUT);
    if (shared_) {
        if constexpr (g_coreType == AIC) {
            MegaMoeTrainTimerFixedScope timer(trainingTimer_, MegaMoeTrainTimer::AIC_SHARED_GATE_UP);
            MegaMoeSharedBF16::Projections(*shared_, *sharedResource_);
            SyncFuncStatic<HardEvent::FIX_S, SYNC_EVENT_ID0>();
            SetSharedFlag(SharedWaveFlag::GateUpDone, GetBlockIdx(), 1);
        } else if (GetSubBlockIdx() == 1U) {
            const AivJobContext routeJob{blockIdx_, blockNum_};
            GatherAndSendExpertCompactRoutes(routeJob, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                             sendMaskScratch_, trainingTimer_);
            PipeBarrier<PIPE_ALL>();
            MegaMoeTrainTimerFixedScope timer(trainingTimer_, MegaMoeTrainTimer::AIV_INPUT_CROSS_RANK_SYNC);
            CrossRankSyncInWorldSize<true>(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, routeJob,
                                           GetBlockIdx() - GetSubBlockIdx(),
                                           SharedFlag(SharedWaveFlag::InputHandshake));
        }
    } else {
        MegaMoeTrainTimerFixedScope timer(trainingTimer_, MegaMoeTrainTimer::AIV_INPUT_CROSS_RANK_SYNC);
        CrossRankSyncInWorldSize(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, aivJob_);
    }

    // Dispatch、GMM1、SwiGLU、GMM2 与 Combine 使用同一 wave 边界滚动推进。
    ProcessMoeExpertStages();

    if constexpr (g_coreType == AIV) {
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
    }

    if (sharedExpertNum_ > 0) {
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::SHARED_EXPERT_GMM2);
        ProcessSharedExpertGmm2();
    }
    if (shared_) {
        if constexpr (g_coreType == AIC) {
            WaitForAllCoreFlags(SharedFlag(SharedWaveFlag::ActivationDone), GetBlockNum());
            MegaMoeTrainTimerFixedScope timer(trainingTimer_, MegaMoeTrainTimer::AIC_SHARED_DOWN);
            const auto& s = *shared_;
            if (s.mxW2.data) {
                MegaMoeTrainW8A8::KernelGemm gemm(*sharedResource_);
                const auto down = MegaMoeTrainW8A8::MakeParams(
                    reinterpret_cast<GM_ADDR>(s.mxActivation.data), reinterpret_cast<GM_ADDR>(s.mxW2.data),
                    reinterpret_cast<GM_ADDR>(s.mxActivation.scale), reinterpret_cast<GM_ADDR>(s.mxW2.scale),
                    reinterpret_cast<GM_ADDR>(s.output), s.m, s.h, s.f);
                const uint32_t nTiles = CeilDiv(s.h, 256U);
                const uint32_t groups = CeilDiv(s.m, 256U);
                const uint32_t workers = GetBlockNum();
                const uint32_t workersPerGroup = groups && workers % groups == 0 ? workers / groups : 0;
                const bool grouped = replica_.desc && workersPerGroup && nTiles && nTiles % workersPerGroup == 0;
                const uint32_t columns = grouped ? nTiles / workersPerGroup : 0U;
                const uint32_t first = grouped ? (GetBlockIdx() / workersPerGroup) * nTiles +
                                                     (GetBlockIdx() % workersPerGroup) * columns
                                               : GetBlockIdx();
                const uint32_t step = grouped ? 1U : workers;
                const uint32_t end = grouped ? first + columns : groups * nTiles;
                bool hasPending = false;
                uint32_t pendingGrp = 0U;
                uint32_t fixSlot = 0U;
                auto retirePending = [&]() __aicore__ {
                    if (!hasPending) return;
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(fixSlot ? EVENT_ID7 : EVENT_ID6);
                    AscendC::AtomicAdd(tokenUnpermuteConfig_.sharedDownReady + pendingGrp * INT_CACHELINE, 1);
                    hasPending = false;
                };
                for (uint32_t job = first; job < end; job += step) {
                    const uint32_t group = job / nTiles;
                    const uint32_t next = job + step;
                    gemm.Run(down, job, group, job % nTiles, 0xffffffffU, false, false, true);
                    if (next < end) gemm.PrefetchNext(down, next, next / nTiles, next % nTiles, false, true, true);
                    retirePending();
                    fixSlot ^= 1U;
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(fixSlot ? EVENT_ID7 : EVENT_ID6);
                    pendingGrp = group;
                    hasPending = true;
                }
                retirePending();
            } else {
                MegaMoeSharedBF16::Matmul<MegaMoeSharedBF16::Row, MegaMoeSharedBF16::Col, false, true>(
                    *sharedResource_, s.activation, s.w2, s.output, s.m, s.h, s.f, tokenUnpermuteConfig_.sharedDownReady);
            }
        }
    }
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::Process()
{
    // 保存入口时的溢出模式，并初始化输入准备阶段使用的 UB。
    int64_t oriOverflowMode = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);
    SendAndQuantBuffInit();

    // 阶段 1：AIV 完成本卡输入量化、路由 mask 推送和 flag 清零。
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::INPUT_PREPARE);
    const SharedMXPair sharedX = shared_ && shared_->useRoutedQuantizedInput ? shared_->mxX : SharedMXPair{};
    if (TopkWeightsPrefetch && params_.tilingData->bf16RouteWeight) {
        QuantizeLocalTokens<QuantMode, QuantOutType, ActivationType, bfloat16_t, TopkWeightsPrefetch>(
            aivJob_, commonConfig_, params_, quantProcessConfig_, quantProcessScratch_, sharedX);
    } else {
        QuantizeLocalTokens<QuantMode, QuantOutType, ActivationType, TopkWeightsType, TopkWeightsPrefetch>(
            aivJob_, commonConfig_, params_, quantProcessConfig_, quantProcessScratch_, sharedX);
    }
    if (!shared_) {
        GatherAndSendExpertCompactRoutes(aivJob_, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                         sendMaskScratch_, trainingTimer_);
    } else if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            for (uint32_t g = GetBlockIdx() / 2; g < CeilDiv(shared_->m, tokenUnpermuteConfig_.sharedDownRows); g += GetBlockNum()) {
                WriteGmByPassDCache(tokenUnpermuteConfig_.sharedDownReady + g * INT_CACHELINE, 0);
            }
            for (uint32_t i = 0; i < uint32_t(SharedWaveFlag::Count); ++i) {
                SetSharedFlag(static_cast<SharedWaveFlag>(i), GetBlockIdx() / 2, 0);
            }
        }
    }
    if constexpr (g_coreType == AIV && TopkWeightsPrefetch) {
        if (GetSubBlockIdx() == 1U) {
            replica_.ResetReady(GetBlockIdx() / 2);
        }
        if (params_.workspaceInfo.combineRowsReady) {
            auto* ready = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.combineRowsReady);
            const uint32_t groups = CeilDiv(params_.tilingData->maxOutputSize, 256U) + moeExpertPerRank_;
            for (uint32_t group = GetBlockIdx(); group < groups; group += GetBlockNum() * 2U)
                WriteGmByPassDCache(ready + group * INT_CACHELINE, int32_t{0});
        }
        DataSyncBarrier<MemDsbT::ALL>();
        if (GetSubBlockIdx() == 1 && replica_.OwnerPush())
            replica_.ResetInbox(reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[rankId_]), k_,
                                params_.tilingData->hiddenDim / 2);
    }
    ResetSyncStatus<TopkWeightsPrefetch>(aivJob_, params_, resetBatchElementCount_, resetTensor_);
    if (sharedExpertNum_ > 0) {
        // 可选：为共享专家拆分连续布局的输入数据与 scale。
        PrepareSharedExpertInput<ActivationType, QuantScaleOutType, 1U>(
            aivJob_, commonConfig_, params_, quantProcessConfig_, sharedExpertPrepareScratch_);
    } else {
        if constexpr (g_coreType == AIV) {
            PipeBarrier<PIPE_ALL>();
        }
    }
    SyncAll<false>();  // AIC 等待 AIV 完成输入准备与 flag 清零后再进入计算

    ProcessGmmPipeline();

    // 阶段 3：等待所有 rank 的 Combine 发送完成，再执行本卡 Unpermute。
    if constexpr (g_coreType == AIV) {
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::CROSS_RANK_SYNC_OUTPUT);
        {
            MegaMoeTrainTimerFixedScope timer(trainingTimer_, MegaMoeTrainTimer::AIV_FINAL_CROSS_RANK_WAIT);
            CrossRankSyncInWorldSize(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, aivJob_);
        }
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::UNPERMUTE);
        {
            MegaMoeTrainTimerFixedScope timer(trainingTimer_, MegaMoeTrainTimer::AIV_UNPERMUTE);
            const bool packed = TopkWeightsPrefetch && CombineQuantMode == COMBINE_NO_QUANT &&
                                replica_.desc && (!params_.tilingData->udmaStages || UsesStagedUdmaReplicaPull()) &&
                                shared_ && shared_->mxW2.data &&
                                commonConfig_.sharedExpertNum == 0 && commonConfig_.topK == kPackedForwardRoutes &&
                                commonConfig_.tokenHiddenDim == 2 * kPackedForwardCols &&
                                tokenUnpermuteConfig_.sharedOutput &&
                                tokenUnpermuteConfig_.sharedDownReady;
            if (packed) {
                UnpermuteW8A8Packed(tokenUnpermuteConfig_, commonConfig_, params_);
            } else
#if DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE
            if constexpr (TopkWeightsPrefetch && CombineQuantMode == COMBINE_NO_QUANT) {
                if (commonConfig_.tokenHiddenDim <= 8192U && commonConfig_.topK >= 2U &&
                    (!shared_ || shared_->mxW2.data) &&
                    params_.workspaceInfo.savedRoutesPtr != nullptr) {
                    UnpermuteW8A8Pipelined(tokenUnpermuteConfig_, commonConfig_, params_);
                } else {
                    UnpermuteBufferConfig unpermuteBufferConfig = InitTokenUnpermuteBuffers();
                    UnpermuteTokens<CombineQuantMode, TopkWeightsType, TopkWeightsPrefetch, GMM1_TILE_M>(
                        tokenUnpermuteConfig_, commonConfig_, params_, tokenUnpermuteScratch_, unpermuteBufferConfig);
                }
            } else
#endif
            {
                UnpermuteBufferConfig unpermuteBufferConfig = InitTokenUnpermuteBuffers();
                UnpermuteTokens<CombineQuantMode, TopkWeightsType, TopkWeightsPrefetch, GMM1_TILE_M>(
                    tokenUnpermuteConfig_, commonConfig_, params_, tokenUnpermuteScratch_, unpermuteBufferConfig);
            }
        }
    }
    // 恢复入口时保存的溢出模式。
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(oriOverflowMode);
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::COMPLETE);
}

#undef TemplateMegaMoeA8W8WaveTypeClass
#undef TemplateMegaMoeA8W8WaveTypeFunc

}  // namespace MegaMoeImpl
#endif
