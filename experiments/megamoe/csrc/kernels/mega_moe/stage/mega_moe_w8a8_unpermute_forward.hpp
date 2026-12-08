// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// W8A8 training-only ping-pong DMA; preserve the existing FP32 route order
// and the separate routed/shared BF16 rounding boundaries.
#pragma once

namespace MegaMoeImpl {
constexpr uint32_t kPackedForwardRoutes = 8;
constexpr uint32_t kPackedForwardCols = 3584;
constexpr uint32_t kPackedForwardRowBytes = kPackedForwardCols * sizeof(bfloat16_t);
constexpr uint32_t kPackedForwardInputBytes = (kPackedForwardRoutes + 1) * kPackedForwardRowBytes;

__simd_vf__ inline void ReducePackedForward(__ubuf__ bfloat16_t* result, __ubuf__ bfloat16_t* input)
{
    using MegaMoeSharedBF16::toBF;
    using MegaMoeSharedBF16::toFloat;
    for (uint32_t col = 0; col < kPackedForwardCols; col += 64) {
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<bfloat16_t> raw;
        Reg::RegTensor<float> sum, value;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, input + col);
        Reg::Cast<float, bfloat16_t, toFloat>(sum, raw, mask);
        for (uint32_t route = 1; route < kPackedForwardRoutes; ++route) {
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
                raw, input + route * kPackedForwardCols + col);
            Reg::Cast<float, bfloat16_t, toFloat>(value, raw, mask);
            Reg::Add(sum, sum, value, mask);
        }
        // Retain the routed BF16 rounding boundary before adding shared Down.
        Reg::Cast<bfloat16_t, float, toBF>(raw, sum, mask);
        Reg::Cast<float, bfloat16_t, toFloat>(sum, raw, mask);
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
            raw, input + kPackedForwardRoutes * kPackedForwardCols + col);
        Reg::Cast<float, bfloat16_t, toFloat>(value, raw, mask);
        Reg::Add(sum, sum, value, mask);
        Reg::Cast<bfloat16_t, float, toBF>(raw, sum, mask);
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(result + col, raw, mask);
    }
}

__aicore__ inline void LoadPackedForward(const TokenUnpermuteConfig& context,
                                        const GlobalTensor<bfloat16_t>& source, const GlobalTensor<bfloat16_t>& shared,
                                        uint32_t chunk, int32_t& readyGroup)
{
    constexpr uint32_t hidden = 2 * kPackedForwardCols;
    const uint32_t token = chunk / 2, slot = chunk % 2, column = slot * kPackedForwardCols;
    const auto event = slot ? EVENT_ID1 : EVENT_ID0;
    LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kPackedForwardInputBytes,
                                  (kPackedForwardRoutes + 1) * kPackedForwardCols};
    WaitFlag<HardEvent::V_MTE2>(event);
    DataCopyPad(input, source[uint64_t(token) * kPackedForwardRoutes * hidden + column],
                DataCopyExtParams{kPackedForwardRoutes, kPackedForwardRowBytes, kPackedForwardRowBytes, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    const int32_t group = token / context.sharedDownRows;
    if (group != readyGroup) {
        WaitUntilGmFlagAtLeast(context.sharedDownReady + group * INT_CACHELINE, hidden / 256);
        readyGroup = group;
    }
    DataCopy(input[kPackedForwardRoutes * kPackedForwardCols], shared[uint64_t(token) * hidden + column],
             kPackedForwardCols);
    SetFlag<HardEvent::MTE2_V>(event);
}

__aicore__ inline void UnpermuteW8A8Packed(const TokenUnpermuteConfig& context,
                                          const MoeStageCommonConfig& common, const Params& params)
{
    if constexpr (g_coreType == AIC) return;
    static_assert(2 * (kPackedForwardInputBytes + kPackedForwardRowBytes) <= Catlass::Arch::Ascend950::UB_SIZE);
    const auto range = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    if (!range.count) return;
    GlobalTensor<bfloat16_t> source, shared, output;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(context.sharedOutput));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
    shared.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const uint32_t end = (range.start + range.count) * 2;
    int32_t readyGroup = -1;
    LoadPackedForward(context, source, shared, range.start * 2, readyGroup);
    for (uint32_t chunk = range.start * 2; chunk < end; ++chunk) {
        const uint32_t next = chunk + 1, slot = chunk % 2;
        const bool prefetch = next < end && next / 2 / context.sharedDownRows == uint32_t(readyGroup);
        // A new shared group may still be computing. Always finish this group before polling the next.
        if (prefetch) LoadPackedForward(context, source, shared, next, readyGroup);
        const auto event = slot ? EVENT_ID1 : EVENT_ID0;
        LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kPackedForwardInputBytes,
                                      (kPackedForwardRoutes + 1) * kPackedForwardCols};
        LocalTensor<bfloat16_t> result{TPosition::VECOUT, 2 * kPackedForwardInputBytes + slot * kPackedForwardRowBytes,
                                       kPackedForwardCols};
        WaitFlag<HardEvent::MTE3_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        ReducePackedForward(reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()));
        SetFlag<HardEvent::V_MTE2>(event);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopy(output[uint64_t(chunk) * kPackedForwardCols], result, kPackedForwardCols);
        SetFlag<HardEvent::MTE3_V>(event);
        if (next < end && !prefetch) LoadPackedForward(context, source, shared, next, readyGroup);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

// BF16 -> FP32 conversion is exact. Keep one FP32 add per route in its
// original position while avoiding the temporary FP32 UB round trip.
__simd_vf__ inline void AccumulateW8A8RouteVF(__ubuf__ float* sum, __ubuf__ bfloat16_t* input,
                                             uint32_t length, bool first)
{
    static constexpr Reg::CastTrait cast = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                     Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    uint32_t remaining = length;
    for (uint16_t i = 0; i < (length + 63U) / 64U; ++i) {
        auto mask = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<bfloat16_t> raw;
        Reg::RegTensor<float> value, prior, result;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, input + i * 64U);
        Reg::Cast<float, bfloat16_t, cast>(value, raw, mask);
        if (first) {
            Reg::DataCopy(sum + i * 64U, value, mask);
        } else {
            Reg::DataCopy(prior, sum + i * 64U);
            Reg::Add(result, prior, value, mask);
            Reg::DataCopy(sum + i * 64U, result, mask);
        }
    }
}
__aicore__ inline void UnpermuteW8A8Pipelined(const TokenUnpermuteConfig& context,
                                             const MoeStageCommonConfig& common, const Params& params)
{
    if constexpr (g_coreType == AIC) return;
    constexpr uint32_t width = 8192;
    // Two 32 KiB (2-route) BF16 input slots [0, 64 KiB), two 32 KiB FP32 sums [64, 128 KiB),
    // two 16 KiB BF16 output slots [128, 160 KiB), and two 16 KiB shared slots [160, 192 KiB).
    static_assert(196608 <= Catlass::Arch::Ascend950::UB_SIZE);
    const uint32_t H = common.tokenHiddenDim;
    const uint32_t K = common.topK;
    const uint32_t kStep = (2U * H <= 16384U) ? 2U : 1U;
    const uint32_t chunks = (K + kStep - 1U) / kStep;
    const uint32_t numGroups = CeilDiv(common.tokenNum, 256U);
    GlobalTensor<bfloat16_t> source, output, shared;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(context.sharedOutput));
    shared.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    const int32_t sharedTarget = static_cast<int32_t>(CeilDiv(H, 256U));
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int32_t readyGroup = -1;
    uint32_t item = 0;
    for (uint32_t g = 0; g < numGroups; ++g) {
        const uint32_t gStart = g * 256U;
        const uint32_t gCount = common.tokenNum - gStart < 256U ? common.tokenNum - gStart : 256U;
        for (uint32_t t = context.job.jobIndex; t < gCount; t += context.job.totalJobs, ++item) {
            const uint32_t token = gStart + t;
            const uint32_t slot = item & 1U;
            const auto outId = slot ? EVENT_ID1 : EVENT_ID0;
            const auto shId = slot ? EVENT_ID3 : EVENT_ID2;
            LocalTensor<float> sum{TPosition::VECCALC, 65536 + slot * 32768, width};
            LocalTensor<bfloat16_t> result{TPosition::VECOUT, 131072 + slot * 16384, width};
            LocalTensor<bfloat16_t> sharedBuf{TPosition::VECIN, 163840 + slot * 16384, width};
            bool sharedIssued = false;
            const int32_t group = static_cast<int32_t>(g);
            if (context.sharedOutput) {
                if (!context.sharedDownReady || readyGroup == group ||
                    ReadGmByPassDCache(context.sharedDownReady + group * INT_CACHELINE) >= sharedTarget) {
                    readyGroup = group;
                    WaitFlag<HardEvent::V_MTE2>(shId);
                    DataCopy(sharedBuf, shared[uint64_t(token) * H], H);
                    SetFlag<HardEvent::MTE2_V>(shId);
                    sharedIssued = true;
                }
            }
            const auto issueChunk = [&](uint32_t c) __aicore__ {
                const uint32_t cSlot = c & 1U;
                const auto id = cSlot ? EVENT_ID1 : EVENT_ID0;
                const uint32_t kStart = c * kStep;
                const uint32_t kTake = K - kStart < kStep ? K - kStart : kStep;
                LocalTensor<bfloat16_t> input{TPosition::VECIN, cSlot * 32768, 16384};
                WaitFlag<HardEvent::V_MTE2>(id);
                DataCopy(input, source[(uint64_t(token) * K + kStart) * H], kTake * H);
                SetFlag<HardEvent::MTE2_V>(id);
            };
            issueChunk(0U);
            if (chunks > 1U) issueChunk(1U);
            WaitFlag<HardEvent::MTE3_V>(outId);
            auto* sumPtr = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
            for (uint32_t c = 0; c < chunks; ++c) {
                const uint32_t cSlot = c & 1U;
                const auto id = cSlot ? EVENT_ID1 : EVENT_ID0;
                const uint32_t kStart = c * kStep;
                const uint32_t kTake = K - kStart < kStep ? K - kStart : kStep;
                LocalTensor<bfloat16_t> input{TPosition::VECIN, cSlot * 32768, 16384};
                WaitFlag<HardEvent::MTE2_V>(id);
                auto* inPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
                for (uint32_t j = 0; j < kTake; ++j) {
                    const bool first = (kStart + j) == 0U;
                    __VEC_SCOPE__ { AccumulateW8A8RouteVF(sumPtr, inPtr + j * H, H, first); }
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE2>(id);
                if (c + 2U < chunks) issueChunk(c + 2U);
            }
            if (context.sharedOutput) {
                if (!sharedIssued) {
                    if (context.sharedDownReady && readyGroup != group) {
                        WaitUntilGmFlagAtLeast(context.sharedDownReady + group * INT_CACHELINE, sharedTarget);
                        readyGroup = group;
                    }
                    WaitFlag<HardEvent::V_MTE2>(shId);
                    DataCopy(sharedBuf, shared[uint64_t(token) * H], H);
                    SetFlag<HardEvent::MTE2_V>(shId);
                }
                WaitFlag<HardEvent::MTE2_V>(shId);
                PipeBarrier<PIPE_V>();
                __VEC_SCOPE__
                {
                    static constexpr Reg::CastTrait toFloat = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                    static constexpr Reg::CastTrait toBf16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    auto* sPtr = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
                    auto* shPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(sharedBuf.GetPhyAddr());
                    auto* dstPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr());
                    uint32_t remaining = H;
                    for (uint16_t i = 0; i < (H + 63U) / 64U; ++i) {
                        auto mask = Reg::UpdateMask<float>(remaining);
                        Reg::RegTensor<float> s, rf, sf, outF;
                        Reg::RegTensor<bfloat16_t> rBf, sBf, outBf;
                        Reg::DataCopy(s, sPtr + i * 64U);
                        Reg::Cast<bfloat16_t, float, toBf16>(rBf, s, mask);
                        Reg::Cast<float, bfloat16_t, toFloat>(rf, rBf, mask);
                        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sBf, shPtr + i * 64U);
                        Reg::Cast<float, bfloat16_t, toFloat>(sf, sBf, mask);
                        Reg::Add(outF, rf, sf, mask);
                        Reg::Cast<bfloat16_t, float, toBf16>(outBf, outF, mask);
                        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dstPtr + i * 64U, outBf, mask);
                    }
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(shId);
            } else {
                Cast(result, sum, RoundMode::CAST_RINT, H);
            }
            SetFlag<HardEvent::V_MTE3>(outId);
            WaitFlag<HardEvent::V_MTE3>(outId);
            DataCopy(output[uint64_t(token) * H], result, H);
            SetFlag<HardEvent::MTE3_V>(outId);
        }
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}
} // namespace MegaMoeImpl
