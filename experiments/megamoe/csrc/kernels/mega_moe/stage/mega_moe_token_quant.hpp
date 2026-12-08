// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_TOKEN_QUANT_H
#define MEGA_MOE_TOKEN_QUANT_H

#include "../common/mega_moe_mxfp8_utils.hpp"
#include "../common/mega_moe_shared_bf16_args.hpp"
#include "../common/mega_moe_utils.hpp"

namespace MegaMoeImpl {

using namespace AscendC;

struct QuantProcessConfig {
    uint32_t quantTokenAlignBytes;
    uint32_t quantScaleAlignBytes;
    uint32_t quantTokenScaleAlignBytes;
    uint32_t quantScaleNumAlignPerToken;
};

/*
 * 计算量化通信记录的对齐布局（普通与 wave 编排模板共用）。
 * 记录布局 = Align256(token 数据) + Align32(scale) + prefetch 时附加 Align32(topk 权重)，
 * 与 host CalcDispatchBufferConfig 的 copyBufferBytes 契约恒相等。
 */
template <typename ActivationType, typename QuantScaleOutType, bool TopkWeightsPrefetch, uint32_t AElemsPerByte>
__aicore__ inline QuantProcessConfig CreateQuantProcessConfig(uint32_t tokenHiddenDim, const Params& params)
{
    uint32_t quantScaleNumAlignPerToken = Ops::Base::CeilDiv(tokenHiddenDim, static_cast<uint32_t>(ALIGN_32));
    uint32_t quantTokenAlignBytes =
        Ops::Base::CeilAlign(tokenHiddenDim / AElemsPerByte, static_cast<uint32_t>(ALIGN_256)) * sizeof(ActivationType);
    uint32_t quantScaleAlignBytes = Ops::Base::CeilAlign(
        quantScaleNumAlignPerToken * static_cast<uint32_t>(sizeof(QuantScaleOutType)), static_cast<uint32_t>(ALIGN_32));
    uint32_t quantTokenScaleAlignBytes = quantTokenAlignBytes + quantScaleAlignBytes;
    if constexpr (TopkWeightsPrefetch) {
        uint32_t weightAlignBytes = Ops::Base::CeilAlign(static_cast<uint32_t>(params.tilingData->topK * sizeof(float)),
                                                         static_cast<uint32_t>(ALIGN_32));
        quantTokenScaleAlignBytes += weightAlignBytes;
    }
    return {quantTokenAlignBytes, quantScaleAlignBytes, quantTokenScaleAlignBytes, quantScaleNumAlignPerToken};
}

template <typename ActivationType>
struct QuantProcessScratch {
    LocalTensor<bfloat16_t> xInTensor0;
    LocalTensor<bfloat16_t> xInTensor1;
    LocalTensor<ActivationType> xOutTensor0;
    LocalTensor<ActivationType> xOutTensor1;
    LocalTensor<uint16_t> mxTempTensor;
};

template <typename TopkWeightsType, typename ActivationType, bool TopkWeightsPrefetch>
__aicore__ inline void LoadTopkWeightsToUb(const Params& params, const QuantProcessConfig& config,
                                           QuantProcessScratch<ActivationType>& scratch,
                                           const LocalTensor<ActivationType>& xOutTensor, int32_t tokenIndex,
                                           TEventID event)
{
    if constexpr (TopkWeightsPrefetch) {
        GlobalTensor<TopkWeightsType> weightGm;
        weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ TopkWeightsType*>(
            params.probsGmAddr +
            static_cast<uint64_t>(tokenIndex) * params.tilingData->topK * sizeof(TopkWeightsType)));
        uint32_t weightOffsetInUb = config.quantTokenAlignBytes + config.quantScaleAlignBytes;
        if constexpr (Std::IsSame<TopkWeightsType, bfloat16_t>::value) {
            LocalTensor<TopkWeightsType> weightBf16Tmp =
                scratch.mxTempTensor.template ReinterpretCast<TopkWeightsType>();
            // The previous token uses the same MX exponent scratch on the Vector pipe.
            SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID2>();
            DataCopyPad(weightBf16Tmp, weightGm,
                        {1U, static_cast<uint32_t>(params.tilingData->topK * sizeof(TopkWeightsType)), 0U, 0U, 0U},
                        {false, 0U, 0U, 0U});
            SetFlag<AscendC::HardEvent::MTE2_V>(event);
            WaitFlag<AscendC::HardEvent::MTE2_V>(event);
            LocalTensor<float> weightFp32Ub = xOutTensor[weightOffsetInUb].template ReinterpretCast<float>();
            Cast(weightFp32Ub, weightBf16Tmp, AscendC::RoundMode::CAST_NONE, params.tilingData->topK);
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<TopkWeightsType> weightUb =
                xOutTensor[weightOffsetInUb].template ReinterpretCast<TopkWeightsType>();
            DataCopyPad(weightUb, weightGm,
                        {1U, static_cast<uint32_t>(params.tilingData->topK * sizeof(TopkWeightsType)), 0U, 0U, 0U},
                        {false, 0U, 0U, 0U});
            SetFlag<AscendC::HardEvent::MTE2_V>(event);
            WaitFlag<AscendC::HardEvent::MTE2_V>(event);
        }
    }
}

// 原型：MegaMoe::QuantProcessInRank。量化一个逻辑 AIV 任务负责的本卡 token。
// FP8 输入只重排为原来的逐 token 通信记录；不解量化、不重复量化。
template <typename TopkWeightsType, bool TopkWeightsPrefetch, typename ActivationType>
__aicore__ inline void PackFp8LocalTokens(const WorkRange& range, uint32_t hidden, const Params& params,
                                          const QuantProcessConfig& config,
                                          QuantProcessScratch<ActivationType>& scratch, GM_ADDR data, GM_ADDR scale)
{
    GlobalTensor<uint8_t> input, scales, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(data));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scale));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.peermemInfo.quantTokenScalePtr));
    const uint32_t scaleBytes = config.quantScaleNumAlignPerToken;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (uint32_t index = 0; index < range.count; ++index) {
        const uint64_t row = range.start + index;
        const auto event = index % DOUBLE_BUFFER == 0 ? EVENT_ID0 : EVENT_ID1;
        auto buffer = (index % DOUBLE_BUFFER == 0 ? scratch.xOutTensor0 : scratch.xOutTensor1)
                          .template ReinterpretCast<uint8_t>();
        WaitFlag<HardEvent::MTE3_MTE2>(event);
        DataCopyPad(buffer, input[row * hidden], {1U, hidden, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        DataCopyPad(buffer[config.quantTokenAlignBytes], scales[row * scaleBytes], {1U, scaleBytes, 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
        if constexpr (TopkWeightsPrefetch) {
            auto tile = buffer.template ReinterpretCast<ActivationType>();
            LoadTopkWeightsToUb<TopkWeightsType, ActivationType, true>(params, config, scratch, tile, row, event);
            SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
        }
        SetFlag<HardEvent::MTE2_MTE3>(event);
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        DataCopyPad(output[row * config.quantTokenScaleAlignBytes], buffer,
                    {1U, config.quantTokenScaleAlignBytes, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE3_MTE2>(event);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <int32_t QuantMode, typename QuantOutType, typename ActivationType, typename TopkWeightsType,
          bool TopkWeightsPrefetch>
__aicore__ inline void QuantizeLocalTokens(const AivJobContext& job, const MoeStageCommonConfig& common,
                                           const Params& params, const QuantProcessConfig& config,
                                           QuantProcessScratch<ActivationType>& scratch, SharedMXPair sharedX = {}, SharedMXPair earlyX = {})
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    WorkRange tokenRange = TilingByJobContext(common.tokenNum, job.jobIndex, job.totalJobs, 1U);
    if (tokenRange.count == 0U) {
        return;
    }
    uint32_t hiddenDim = common.tokenHiddenDim;
    if (earlyX.data || params.inputScaleGmAddr != nullptr) {
        PackFp8LocalTokens<TopkWeightsType, TopkWeightsPrefetch>(tokenRange, hiddenDim, params, config, scratch,
            earlyX.data ? reinterpret_cast<GM_ADDR>(earlyX.data) : params.aGmAddr,
            earlyX.data ? reinterpret_cast<GM_ADDR>(earlyX.scale) : params.inputScaleGmAddr);
        return;
    }
    GlobalTensor<bfloat16_t> srcGlobalTensor;
    GlobalTensor<uint8_t> dstGlobalTensor;
    GlobalTensor<uint8_t> sharedData, sharedScales;
    if (sharedX.data) {
        sharedData.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(sharedX.data));
        sharedScales.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(sharedX.scale));
    }
    srcGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.aGmAddr) +
                                    static_cast<uint64_t>(tokenRange.start) * hiddenDim);
    const bool rawDispatch = TopkWeightsPrefetch && params.tilingData->bf16Dispatch;
    const uint32_t wireBytes =
        rawDispatch ? Bf16DispatchLayout(hiddenDim, common.topK).wireBytes : config.quantTokenScaleAlignBytes;
    dstGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.peermemInfo.quantTokenScalePtr) +
                                    static_cast<uint64_t>(tokenRange.start) * wireBytes);
    DataCopyParams xCopyInParams = {1U, static_cast<uint16_t>(hiddenDim * sizeof(bfloat16_t)), 0U, 0U};
    DataCopyPadParams xCopyInPadParams{true, 0, 0, 0};
    DataCopyExtParams xCopyOutParams = {1U, config.quantTokenScaleAlignBytes, 0U, 0U, 0U};
    __ubuf__ uint16_t* maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(scratch.mxTempTensor.GetPhyAddr());
    __ubuf__ uint16_t* halfScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(
        scratch.mxTempTensor[Ops::Base::CeilAlign(config.quantScaleNumAlignPerToken, static_cast<uint32_t>(ALIGN_32))]
            .GetPhyAddr());
    // Fast 3-stage software pipeline (MTE2[i+1] || PIPE_V[i] || MTE3[i-1]) for MXFP8 token quantization!
    // Uses upper unused half of 2 KiB mxTempTensor [512..576) uint16_t for double-buffered bf16 topk weights.
    const uint32_t scaleAlign = Ops::Base::CeilAlign(config.quantScaleNumAlignPerToken, static_cast<uint32_t>(ALIGN_32));
    if constexpr (QuantMode != E2M1_QUANT &&
                  (!TopkWeightsPrefetch || Std::IsSame<TopkWeightsType, bfloat16_t>::value)) {
        if (!rawDispatch && scaleAlign <= 256U && common.topK <= 32U) {
            const uint32_t weightOffsetInUb = config.quantTokenAlignBytes + config.quantScaleAlignBytes;
            const uint32_t scales = hiddenDim / 32U;
            GlobalTensor<bfloat16_t> probsGm;
            const bool coalescedProbs =
                TopkWeightsPrefetch && (common.topK == 8U) && (tokenRange.count * common.topK <= 512U);
            if constexpr (TopkWeightsPrefetch) {
                probsGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.probsGmAddr));
                if (coalescedProbs) {
                    auto wAll = scratch.mxTempTensor[512U].template ReinterpretCast<bfloat16_t>();
                    DataCopyPad(wAll, probsGm[static_cast<uint64_t>(tokenRange.start) * common.topK],
                                {1U, static_cast<uint32_t>(tokenRange.count * common.topK * sizeof(bfloat16_t)), 0U, 0U, 0U},
                                {false, 0U, 0U, 0U});
                    SyncFuncStatic<AscendC::HardEvent::MTE2_V, SYNC_EVENT_ID5>();
                }
            }
            SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            auto issueLoad = [&](uint32_t idx) __aicore__ {
                const uint32_t slot = idx & 1U;
                const auto evIn = slot ? EVENT_ID1 : EVENT_ID0;
                auto xIn = slot ? scratch.xInTensor1 : scratch.xInTensor0;
                WaitFlag<AscendC::HardEvent::V_MTE2>(evIn);
                DataCopyPad(xIn, srcGlobalTensor[static_cast<uint64_t>(idx) * hiddenDim], xCopyInParams,
                            xCopyInPadParams);
                if constexpr (TopkWeightsPrefetch) {
                    if (!coalescedProbs) {
                        auto wBuf = scratch.mxTempTensor[512U + slot * 32U].template ReinterpretCast<bfloat16_t>();
                        DataCopyPad(wBuf, probsGm[static_cast<uint64_t>(tokenRange.start + idx) * common.topK],
                                    {1U, static_cast<uint32_t>(common.topK * sizeof(bfloat16_t)), 0U, 0U, 0U},
                                    {false, 0U, 0U, 0U});
                    }
                }
                SetFlag<AscendC::HardEvent::MTE2_V>(evIn);
            };
            issueLoad(0U);
            for (uint32_t index = 0U; index < tokenRange.count; ++index) {
                if (index + 1U < tokenRange.count) {
                    issueLoad(index + 1U);
                }
                const uint32_t slot = index & 1U;
                const auto evIn = slot ? EVENT_ID1 : EVENT_ID0;
                const auto evOut = slot ? EVENT_ID3 : EVENT_ID2;
                auto xInTensor = slot ? scratch.xInTensor1 : scratch.xInTensor0;
                auto xOutTensor = slot ? scratch.xOutTensor1 : scratch.xOutTensor0;
                WaitFlag<AscendC::HardEvent::MTE2_V>(evIn);
                WaitFlag<AscendC::HardEvent::MTE3_V>(evOut);
                if constexpr (TopkWeightsPrefetch) {
                    LocalTensor<float> weightFp32Ub = xOutTensor[weightOffsetInUb].template ReinterpretCast<float>();
                    if (coalescedProbs) {
                        if ((index & 1U) == 0U) {
                            auto wBuf = scratch.mxTempTensor[512U + index * 8U].template ReinterpretCast<bfloat16_t>();
                            Cast(weightFp32Ub, wBuf, AscendC::RoundMode::CAST_NONE, 8U);
                        } else {
                            // Align 16-element BF16 pair at 32B boundary, cast to scratch [0..32) float, copy upper 8.
                            auto wPair = scratch.mxTempTensor[512U + (index - 1U) * 8U].template ReinterpretCast<bfloat16_t>();
                            auto tmpFp32 = scratch.mxTempTensor[0U].template ReinterpretCast<float>();
                            Cast(tmpFp32, wPair, AscendC::RoundMode::CAST_NONE, 16U);
                            PipeBarrier<PIPE_V>();
                            Adds(weightFp32Ub, tmpFp32[8U], 0.0f, 8U);
                        }
                    } else {
                        auto wBuf = scratch.mxTempTensor[512U + slot * 32U].template ReinterpretCast<bfloat16_t>();
                        Cast(weightFp32Ub, wBuf, AscendC::RoundMode::CAST_NONE, common.topK);
                    }
                    PipeBarrier<PIPE_V>();
                }
                __ubuf__ bfloat16_t* srcAddr = (__ubuf__ bfloat16_t*)xInTensor.GetPhyAddr();
                __ubuf__ int8_t* outDataAddr = (__ubuf__ int8_t*)xOutTensor.GetPhyAddr();
                __ubuf__ uint16_t* mxScaleAddr =
                    (__ubuf__ uint16_t*)xOutTensor[config.quantTokenAlignBytes].GetPhyAddr();
                Mxfp8::ComputeFp8Token<bfloat16_t, QuantOutType>(srcAddr, maxExpAddr, mxScaleAddr, halfScaleAddr,
                                                                 outDataAddr, hiddenDim,
                                                                 config.quantScaleNumAlignPerToken);
                SetFlag<AscendC::HardEvent::V_MTE2>(evIn);
                SetFlag<AscendC::HardEvent::V_MTE3>(evOut);
                WaitFlag<AscendC::HardEvent::V_MTE3>(evOut);
                auto xOutBytesTensor = xOutTensor.template ReinterpretCast<uint8_t>();
                DataCopyPad(dstGlobalTensor[static_cast<uint64_t>(index) * wireBytes], xOutBytesTensor, xCopyOutParams);
                if (sharedX.data) {
                    const uint64_t row = tokenRange.start + index;
                    DataCopyPad(sharedData[row * hiddenDim], xOutBytesTensor, {1U, hiddenDim, 0U, 0U, 0U});
                    DataCopyPad(sharedScales[row * scales], xOutBytesTensor[config.quantTokenAlignBytes],
                                {1U, scales, 0U, 0U, 0U});
                }
                SetFlag<AscendC::HardEvent::MTE3_V>(evOut);
            }
            WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID0>();
            return;
        }
    }
    // 量化 scratch（mxTemp/xOut0/xOut1/xIn0/xIn1）的跨 launch 残留清零由各编排的
    // SendAndQuantBuffInit 在分配处一次性完成（span 清零，与布局同源），见其注释。
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (uint32_t index = 0; index < tokenRange.count; ++index) {
        bool useFirstBuffer = index % DOUBLE_BUFFER == 0;
        auto event = useFirstBuffer ? EVENT_ID0 : EVENT_ID1;
        auto xInTensor = useFirstBuffer ? scratch.xInTensor0 : scratch.xInTensor1;
        auto xOutTensor = useFirstBuffer ? scratch.xOutTensor0 : scratch.xOutTensor1;
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
        DataCopyPad(xInTensor, srcGlobalTensor[static_cast<uint64_t>(index) * hiddenDim], xCopyInParams,
                    xCopyInPadParams);
        LoadTopkWeightsToUb<TopkWeightsType, ActivationType, TopkWeightsPrefetch>(params, config, scratch, xOutTensor,
                                                                                  tokenRange.start + index, event);
        if constexpr (!TopkWeightsPrefetch) {
            SetFlag<AscendC::HardEvent::MTE2_V>(event);
            WaitFlag<AscendC::HardEvent::MTE2_V>(event);
        }
        __ubuf__ bfloat16_t* srcAddr = (__ubuf__ bfloat16_t*)xInTensor.GetPhyAddr();
        __ubuf__ int8_t* outDataAddr = (__ubuf__ int8_t*)xOutTensor.GetPhyAddr();
        __ubuf__ uint16_t* mxScaleAddr = (__ubuf__ uint16_t*)xOutTensor[config.quantTokenAlignBytes].GetPhyAddr();

        if (rawDispatch) {
            const uint64_t rowOffset = static_cast<uint64_t>(index) * wireBytes;
            const uint32_t rawBytes = hiddenDim * sizeof(bfloat16_t);
            SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID2>();
            SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
            DataCopyPad(dstGlobalTensor[rowOffset], xInTensor.template ReinterpretCast<uint8_t>(),
                        {1U, rawBytes, 0U, 0U, 0U});
            DataCopyPad(dstGlobalTensor[rowOffset + rawBytes],
                        xOutTensor[config.quantTokenAlignBytes + config.quantScaleAlignBytes]
                            .template ReinterpretCast<uint8_t>(),
                        {1U, common.topK * 4U, 0U, 0U, 0U});
            if (!sharedX.data) {
                SetFlag<HardEvent::MTE3_MTE2>(event);
                continue;
            }
        }
        if constexpr (QuantMode == E2M1_QUANT) {
            Quant::ComputeMaxExp(srcAddr, maxExpAddr, hiddenDim);
            Quant::ComputeScale<QuantOutType>(maxExpAddr, mxScaleAddr, halfScaleAddr,
                                              config.quantScaleNumAlignPerToken);
            Quant::ComputeFp4Data<bfloat16_t, QuantOutType, AscendC::RoundMode::CAST_TRUNC,
                                  AscendC::RoundMode::CAST_RINT>(srcAddr, halfScaleAddr, outDataAddr, hiddenDim);
        } else {
            Mxfp8::ComputeFp8Token<bfloat16_t, QuantOutType>(srcAddr, maxExpAddr, mxScaleAddr, halfScaleAddr,
                                                             outDataAddr, hiddenDim, config.quantScaleNumAlignPerToken);
        }
        SetFlag<AscendC::HardEvent::V_MTE3>(event);
        WaitFlag<AscendC::HardEvent::V_MTE3>(event);
        auto xOutBytesTensor = xOutTensor.template ReinterpretCast<uint8_t>();
        if (!rawDispatch) {
            DataCopyPad(dstGlobalTensor[static_cast<uint64_t>(index) * wireBytes], xOutBytesTensor, xCopyOutParams);
        }
        if (sharedX.data) {
            const uint64_t row = tokenRange.start + index;
            const uint32_t scales = hiddenDim / 32U;
            DataCopyPad(sharedData[row * hiddenDim], xOutBytesTensor, {1U, hiddenDim, 0U, 0U, 0U});
            DataCopyPad(sharedScales[row * scales], xOutBytesTensor[config.quantTokenAlignBytes],
                        {1U, scales, 0U, 0U, 0U});
        }
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(event);
    }
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_TOKEN_QUANT_H
