// Copyright (c) 2026, Lu Lu
#pragma once
#include "common/mega_moe_shared_bf16_args.hpp"
#include "common/mega_moe_utils.hpp"
#include "timer/ascend_timer_device.hpp"
#include "catlass_gmm/mega_moe_bf16_catlass_impl.hpp"
#include "catlass_gmm/mega_moe_w8a8_catlass_backward.hpp"
#include "epilogue/block_epilogue_mx_quant_backward.hpp"

namespace MegaMoeSharedBF16 {
using namespace AscendC;
using MegaMoeImpl::SharedBF16Args;
using MegaMoeImpl::SharedMXPair;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using Arch = Catlass::Arch::Ascend950;
using Policy = MegaMoeBF16ForwardCatlassImpl::DispatchPolicy;
using L1 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<256>>;
using L0 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<64>>;
using Swizzle = Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

static constexpr Reg::DivSpecificMode kDivMode{Reg::MaskMergeMode::ZEROING, true};

static constexpr Reg::CastTrait toFloat{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                        RoundMode::UNKNOWN};
static constexpr Reg::CastTrait toBF{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                     RoundMode::CAST_RINT};

template <class LA, class LB, class Result>
struct Copy : Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, LA, bfloat16_t, LB, Result, Row, void> {
    using Base = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, LA, bfloat16_t, LB, Result, Row, void>;
    template <class C>
    using CopyL0CToDst = Catlass::Gemm::Tile::CopyL0CToGmTla<Arch, typename Base::TensorL0C, C,
                                                             Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT, false>;
};

template <bool CacheReads = false, class Element = bfloat16_t>
__aicore__ inline GlobalTensor<Element> Plane(uint64_t address)
{
    GlobalTensor<Element> result;
    result.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(address));
    if constexpr (!CacheReads) result.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    return result;
}

template <class LA, class LB, bool CacheReads = false, bool PublishRows = false, bool WaitRows = false,
          class Result = bfloat16_t>
__aicore__ inline void Matmul(Catlass::Arch::Resource<Arch>& resource, uint64_t left, uint64_t right, uint64_t out,
                              uint32_t m, uint32_t n, uint32_t k, __gm__ int32_t* rowReady = nullptr,
                              uint32_t producers = 0)
{
    using MM =
        Catlass::Gemm::Block::BlockMmadTla<Policy, L1, L0, bfloat16_t, bfloat16_t, Result, void, Copy<LA, LB, Result>>;
    MM mm(resource);
    auto a =
        tla::MakeTensor(Plane<CacheReads>(left), tla::MakeLayout<bfloat16_t, LA>(m, k), Catlass::Arch::PositionGM{});
    auto b =
        tla::MakeTensor(Plane<CacheReads>(right), tla::MakeLayout<bfloat16_t, LB>(k, n), Catlass::Arch::PositionGM{});
    auto c = tla::MakeTensor(Plane<false, Result>(out), tla::MakeLayout<Result, Row>(m, n),
                             Catlass::Arch::PositionGM{});
    constexpr uint32_t tileM = MegaMoeImpl::kBf16SharedDownRows;
    constexpr uint32_t tileN = MegaMoeImpl::kBf16SharedDownColumns;
    Swizzle scheduler({m, n, k}, Catlass::MakeCoord(tileM, tileN));
    uint32_t previousRow = UINT32_MAX;
    for (uint32_t job = GetBlockIdx(); job < scheduler.GetCoreLoops(); job += GetBlockNum()) {
        auto coord = scheduler.GetBlockCoord(job);
        auto shape = scheduler.GetActualBlockShape(coord);
        if constexpr (WaitRows) {
            if (coord.m() != previousRow) {
                MegaMoeImpl::WaitUntilGmFlagAtLeast(rowReady + coord.m() * MegaMoeImpl::INT_CACHELINE, producers);
                previousRow = coord.m();
            }
        }
        const uint32_t i = coord.m() * tileM, j = coord.n() * tileN;
        auto aa = tla::GetTile(a, tla::MakeCoord(i, 0U), tla::MakeShape(shape.m(), shape.k()));
        auto bb = tla::GetTile(b, tla::MakeCoord(0U, j), tla::MakeShape(shape.k(), shape.n()));
        auto cc = tla::GetTile(c, tla::MakeCoord(i, j), tla::MakeShape(shape.m(), shape.n()));
        mm(aa, bb, cc, shape);
        if constexpr (PublishRows) {
            MegaMoeImpl::SyncFuncStatic<HardEvent::FIX_S, EVENT_ID0>();
            AtomicAdd(rowReady + coord.m() * MegaMoeImpl::INT_CACHELINE, int32_t(1));
        }
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void WeightMatmul(Catlass::Arch::Resource<Arch>& resource, uint64_t left, uint64_t right, uint64_t out,
                                    uint32_t m, uint32_t n, uint32_t k, bool fp32)
{
    if (fp32) {
        Matmul<Col, Row, true, false, false, float>(resource, left, right, out, m, n, k);
    } else {
        Matmul<Col, Row, true>(resource, left, right, out, m, n, k);
    }
}

__aicore__ inline SharedMXPair Offset(SharedMXPair pair, uint64_t elements)
{
    return {pair.data + elements, pair.scale + elements / 32};
}

__aicore__ inline void MXMatmul(MegaMoeTrainW8A8::KernelGemm& gemm, SharedMXPair x, SharedMXPair w, uint64_t y,
                                uint32_t m, uint32_t n, uint32_t k, bool syncEnd = true, bool cacheScaleB = false,
                                bool weightOrder = false, bool fp32 = false)
{
    const auto params = MegaMoeTrainW8A8::MakeParams(
        reinterpret_cast<GM_ADDR>(x.data), reinterpret_cast<GM_ADDR>(w.data),
        reinterpret_cast<GM_ADDR>(x.scale), reinterpret_cast<GM_ADDR>(w.scale),
        reinterpret_cast<GM_ADDR>(y), m, n, k);
    if (fp32) {
        gemm.Run<false, float>(params, 0xffffffffU, 0xffffffffU, 0, 0xffffffffU, weightOrder, syncEnd, cacheScaleB);
    } else {
        gemm.Run(params, 0xffffffffU, 0xffffffffU, 0, 0xffffffffU, weightOrder, syncEnd, cacheScaleB);
    }
}

__aicore__ inline void Projections(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    if (s.mxX.data) {
        MegaMoeTrainW8A8::KernelGemm gemm(resource);
        const uint32_t mTiles = (s.m + 255U) / 256U;
        const uint32_t nTiles = (s.f + 255U) / 256U;
        const uint32_t sideTiles = mTiles * nTiles;
        const uint32_t totalTiles = 2U * sideTiles;
        const auto p0 = MegaMoeTrainW8A8::MakeParams(
            reinterpret_cast<GM_ADDR>(s.mxX.data), reinterpret_cast<GM_ADDR>(s.mxW1.data),
            reinterpret_cast<GM_ADDR>(s.mxX.scale), reinterpret_cast<GM_ADDR>(s.mxW1.scale),
            reinterpret_cast<GM_ADDR>(s.gateUp), s.m, s.f, s.h);
        const auto w1 = Offset(s.mxW1, uint64_t(s.f) * s.h);
        const auto p1 = MegaMoeTrainW8A8::MakeParams(
            reinterpret_cast<GM_ADDR>(s.mxX.data), reinterpret_cast<GM_ADDR>(w1.data),
            reinterpret_cast<GM_ADDR>(s.mxX.scale), reinterpret_cast<GM_ADDR>(w1.scale),
            reinterpret_cast<GM_ADDR>(s.gateUp + uint64_t(s.m) * s.f * 2U), s.m, s.f, s.h);
        for (uint32_t job = GetBlockIdx(); job < totalTiles; job += GetBlockNum()) {
            const bool s1 = job >= sideTiles;
            const uint32_t rem = s1 ? (job - sideTiles) : job;
            gemm.Run(s1 ? p1 : p0, rem, rem / nTiles, rem % nTiles, 0xffffffffU, false, false, true);
            const uint32_t next = job + GetBlockNum();
            if (next < totalTiles) {
                const bool ns1 = next >= sideTiles;
                const uint32_t nrem = ns1 ? (next - sideTiles) : next;
                gemm.PrefetchNext(ns1 ? p1 : p0, nrem, nrem / nTiles, nrem % nTiles, false, true, true);
            }
        }
        return;
    }
    for (uint32_t i = 0; i < 2; ++i) {
        Matmul<Row, Col>(resource, s.x, s.w1 + uint64_t(i) * s.f * s.h * 2, s.gateUp + uint64_t(i) * s.m * s.f * 2, s.m,
                         s.f, s.h);
    }
}

__aicore__ inline void Fence()
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
}

__aicore__ inline void QuantizeFeatures(uint64_t src, SharedMXPair dst, uint32_t rows, uint32_t width, uint32_t worker,
                                        uint32_t workers)
{
    using Layout = MegaMoeTrainW8A8::SavedGateUpQuantUbLayout;
    constexpr uint32_t columns = Layout::kColumns;
    MegaMoeTrainW8A8Vec::TrainMxQuant quant;
    // Full 3-stage pipeline: 2x64 KiB BF16 inputs [0, 128 KiB) + 2x32 KiB MXFP8 outputs [128 KiB, 192 KiB).
    static_assert(2U * Layout::kElements * sizeof(bfloat16_t) <= Layout::gateData,
                  "QuantizeFeatures double-buffered input must fit before gateData");
    const uint64_t elements = uint64_t(rows) * width;
    const uint64_t tiles = elements / columns;
    const uint64_t begin = tiles * worker / workers;
    const uint64_t end = tiles * (worker + 1) / workers;
    if (begin < end) {
        auto srcGm = Plane(src);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        auto issueIn = [&](uint64_t idx, uint32_t slot) __aicore__ {
            const uint32_t count = end - idx < Layout::kRows ? uint32_t(end - idx) : Layout::kRows;
            const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
            LocalTensor<bfloat16_t> buf{TPosition::VECIN, slot * Layout::kElements * uint32_t(sizeof(bfloat16_t)),
                                        Layout::kElements};
            WaitFlag<HardEvent::V_MTE2>(ev);
            DataCopy(buf, srcGm[idx * columns], count * columns);
            SetFlag<HardEvent::MTE2_V>(ev);
        };
        issueIn(begin, 0U);
        uint32_t slot = 0U;
        for (uint64_t i = begin; i < end; slot ^= 1U) {
            const uint32_t count = end - i < Layout::kRows ? uint32_t(end - i) : Layout::kRows;
            const uint64_t next = i + count;
            if (next < end) issueIn(next, slot ^ 1U);
            const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
            LocalTensor<bfloat16_t> buf{TPosition::VECIN, slot * Layout::kElements * uint32_t(sizeof(bfloat16_t)),
                                        Layout::kElements};
            WaitFlag<HardEvent::MTE2_V>(ev);
            quant.QuantizeTileSlot(slot, buf, reinterpret_cast<GM_ADDR>(dst.data), reinterpret_cast<GM_ADDR>(dst.scale),
                                   count, columns, columns, i * columns, true);
            SetFlag<HardEvent::V_MTE2>(ev);
            i = next;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }
    LocalTensor<bfloat16_t> ub{TPosition::VECIN, 0, Layout::kElements};
    const uint32_t tail = elements % columns;
    if (tail && worker + 1 == workers) {
        const uint64_t offset = tiles * columns;
        MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
        DataCopy(ub, Plane(src)[offset], tail);
        MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
        quant.QuantizeOne(ub, reinterpret_cast<GM_ADDR>(dst.data), reinterpret_cast<GM_ADDR>(dst.scale), tail, tail,
                          offset, true);
    }
    PipeBarrier<PIPE_ALL>();
}

// Local MLP weights are unscaled BF16. Match the framework's FP32 activation and inclusive clamp gradient.
template <bool Backward, bool QuantizeDz = false>
__aicore__ inline void Activation(const SharedBF16Args& s, uint32_t worker = GetBlockIdx(),
                                  uint32_t workers = 2 * GetBlockNum(), uint64_t end = UINT64_MAX,
                                  uint64_t begin = 0)
{
    static_assert(!QuantizeDz || Backward);
    constexpr uint32_t block = QuantizeDz ? 8192 : 1024;
    constexpr uint32_t planeBytes = block * sizeof(bfloat16_t);
    using QuantLayout = MegaMoeTrainW8A8::SavedGateUpQuantUbLayout;
    static_assert(6 * planeBytes <= QuantLayout::gateData);
    static_assert(block <= QuantLayout::kElements && block % QuantLayout::kColumns == 0);
    const uint64_t size = uint64_t(s.m) * s.f;
    const uint64_t stop = end < size ? end : size;
    LocalTensor<bfloat16_t> gate{TPosition::VECIN, 0, block}, up{TPosition::VECIN, planeBytes, block},
        grad{TPosition::VECIN, 2 * planeBytes, block}, act{TPosition::VECOUT, 3 * planeBytes, block},
        dg{TPosition::VECOUT, 4 * planeBytes, block}, du{TPosition::VECOUT, 5 * planeBytes, block};
    auto g = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
    auto u = reinterpret_cast<__ubuf__ bfloat16_t*>(up.GetPhyAddr());
    auto dy = reinterpret_cast<__ubuf__ bfloat16_t*>(grad.GetPhyAddr());
    auto z = reinterpret_cast<__ubuf__ bfloat16_t*>(act.GetPhyAddr());
    auto dzg = reinterpret_cast<__ubuf__ bfloat16_t*>(dg.GetPhyAddr());
    auto dzu = reinterpret_cast<__ubuf__ bfloat16_t*>(du.GetPhyAddr());
    const float bound = s.limit > 0 ? s.limit : 0x1.fffffep127f;
    const bool clipped = s.limit > 0;
    for (uint64_t i = begin + uint64_t(worker) * block; i < stop; i += uint64_t(workers) * block) {
        const uint32_t count = stop - i < block ? stop - i : block;
        const uint16_t vectors = count / 64;  // F is an aligned BF16 GEMM width.
        MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
        MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_V, EVENT_ID0>();
        DataCopy(gate, Plane(s.gateUp)[i], count);
        DataCopy(up, Plane(s.gateUp)[size + i], count);
        if constexpr (Backward) DataCopy(grad, Plane(s.dh)[i], count);
        MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
        __VEC_SCOPE__
        {
            for (uint16_t j = 0; j < vectors; ++j) {
                const uint32_t off = j * 64U;
                auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                Reg::RegTensor<bfloat16_t> tmp;
                Reg::RegTensor<float> rawG, rawU, gf, uf, one, zero, hi, lo, sig, silu, t, dh, gradG, gradU;
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, g + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawG, tmp, mask);
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, u + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawU, tmp, mask);
                Reg::Duplicate(hi, bound, mask);
                Reg::Duplicate(lo, -bound, mask);
                Reg::Duplicate(one, 1.0f, mask);
                Reg::Min(gf, rawG, hi, mask);
                Reg::Min(uf, rawU, hi, mask);
                Reg::Max(uf, uf, lo, mask);
                Reg::Muls(t, gf, -1.0f, mask);
                Reg::Exp(t, t, mask);
                Reg::Adds(t, t, 1.0f, mask);
                if (clipped) {
                    Reg::Adds(uf, uf, 0.0f, mask);
                    if constexpr (Backward) Reg::Div(sig, one, t, mask);
                    Reg::Div(silu, gf, t, mask);
                } else {
                    if constexpr (QuantizeDz) {
                        Reg::Div(sig, one, t, mask);
                    } else if constexpr (Backward) {
                        Reg::Div<float, &kDivMode>(sig, one, t, mask);
                    }
                    Reg::Div<float, &kDivMode>(silu, gf, t, mask);
                }
                Reg::Mul(t, silu, uf, mask);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, t, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(z + off, tmp, mask);
                if constexpr (Backward) {
                    Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, dy + off);
                    Reg::Cast<float, bfloat16_t, toFloat>(dh, tmp, mask);
                    Reg::Sub(t, one, sig, mask);
                    Reg::Mul(t, t, gf, mask);
                    Reg::Adds(t, t, 1.0f, mask);
                    if (clipped) {
                        // Match ClippedSwigluGrad's FP32 products before the BF16 projection gradient.
                        Reg::Mul(gradU, dh, gf, mask);
                        Reg::Mul(gradU, gradU, sig, mask);
                        Reg::Mul(gradG, t, sig, mask);
                        Reg::Mul(gradG, gradG, uf, mask);
                        Reg::Mul(gradG, gradG, dh, mask);
                    } else if constexpr (QuantizeDz) {
                        // Match the plain CANN SwiGluGrad FP32 product order before the BF16 cast.
                        Reg::Mul(gradU, sig, dh, mask);
                        Reg::Mul(gradG, t, gradU, mask);
                        Reg::Mul(gradG, gradG, uf, mask);
                        Reg::Mul(gradU, gradU, gf, mask);
                    } else {
                        Reg::Mul(gradU, dh, silu, mask);
                        Reg::Mul(gradG, dh, uf, mask);
                        Reg::Mul(gradG, gradG, sig, mask);
                        Reg::Mul(gradG, gradG, t, mask);
                    }
                    Reg::MaskReg active;
                    Reg::Duplicate(zero, 0.0f, mask);
                    Reg::Compare<float, CMPMODE::LE>(active, rawG, hi, mask);
                    Reg::Select(gradG, gradG, zero, active);
                    Reg::Compare<float, CMPMODE::LE>(active, rawU, hi, mask);
                    Reg::Select(gradU, gradU, zero, active);
                    Reg::Compare<float, CMPMODE::GE>(active, rawU, lo, mask);
                    Reg::Select(gradU, gradU, zero, active);
                    Reg::Cast<bfloat16_t, float, toBF>(tmp, gradG, mask);
                    Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzg + off, tmp, mask);
                    Reg::Cast<bfloat16_t, float, toBF>(tmp, gradU, mask);
                    Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzu + off, tmp, mask);
                }
            }
        }
        MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
        if constexpr (!Backward) {
            if (s.mxActivation.data) {
                MegaMoeTrainW8A8Vec::TrainMxQuant quant;
                // The tile is contiguous. Each 32-value MX group stays within one activation row.
                quant.QuantizeOne(act, reinterpret_cast<GM_ADDR>(s.mxActivation.data),
                                  reinterpret_cast<GM_ADDR>(s.mxActivation.scale), count, count, i, true);
            } else {
                DataCopy(Plane(s.activation)[i], act, count);
            }
        }
        if constexpr (Backward) {
            DataCopy(Plane(s.activation)[i], act, count);
            DataCopy(Plane(s.dz)[i], dg, count);
            DataCopy(Plane(s.dz)[size + i], du, count);
        }
        if constexpr (QuantizeDz) {
            // Use the same BF16-rounded UB values kept for token-axis quantization.
            const auto quantizeDz = [&](LocalTensor<bfloat16_t> values, uint64_t offset) __aicore__ {
                constexpr uint32_t columns = QuantLayout::kColumns;
                const uint32_t rows = count / columns, tail = count % columns;
                auto data = reinterpret_cast<GM_ADDR>(s.mxDz.data);
                auto scale = reinterpret_cast<GM_ADDR>(s.mxDz.scale);
                MegaMoeTrainW8A8Vec::TrainMxQuant quant;
                if (rows) quant.QuantizeTile(values, data, scale, rows, columns, columns, offset, true);
                if (tail) {
                    const uint32_t head = rows * columns;
                    quant.QuantizeOne(values[head], data, scale, tail, tail, offset + head, true);
                }
            };
            quantizeDz(dg, i);
            quantizeDz(du, size + i);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// Double-buffered 4096-element backward shared SwiGLU + fused feature MXFP8 quantization in UB.
// Uses UB [0, 96 KiB) for 2 ping-pong slots (6 x 8 KiB each), disjoint from TrainMxQuant [128 KiB, 208 KiB).
__aicore__ inline void ActivationBackwardAndQuantize(const SharedBF16Args& s, uint64_t ownBegin, uint64_t ownEnd)
{
    constexpr uint32_t block = 4096;
    constexpr uint32_t slotBytes = 6U * block * 2U;  // 48 KiB per slot
    static_assert(2U * slotBytes <= MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::gateData);
    const uint64_t size = uint64_t(s.m) * s.f;
    const uint64_t stop = ownEnd < size ? ownEnd : size;
    if (ownBegin >= stop) return;
    const float bound = s.limit > 0 ? s.limit : 0x1.fffffep127f;
    const bool clipped = s.limit > 0;
    MegaMoeTrainW8A8Vec::TrainMxQuant quant;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    const auto issueLoad = [&](uint64_t pos, uint32_t slot) __aicore__ {
        const uint32_t count = stop - pos < block ? static_cast<uint32_t>(stop - pos) : block;
        const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
        const uint32_t base = slot * slotBytes;
        LocalTensor<bfloat16_t> gate{TPosition::VECIN, base + 0U, block};
        LocalTensor<bfloat16_t> up{TPosition::VECIN, base + block * 2U, block};
        LocalTensor<bfloat16_t> grad{TPosition::VECIN, base + block * 4U, block};
        WaitFlag<HardEvent::V_MTE2>(ev);
        DataCopy(gate, Plane(s.gateUp)[pos], count);
        DataCopy(up, Plane(s.gateUp)[size + pos], count);
        DataCopy(grad, Plane(s.dh)[pos], count);
        SetFlag<HardEvent::MTE2_V>(ev);
    };

    issueLoad(ownBegin, 0U);
    if (ownBegin + block < stop) issueLoad(ownBegin + block, 1U);

    uint32_t chunkIdx = 0;
    for (uint64_t i = ownBegin; i < stop; i += block, ++chunkIdx) {
        const uint32_t slot = chunkIdx & 1U;
        const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
        const uint32_t base = slot * slotBytes;
        const uint32_t count = stop - i < block ? static_cast<uint32_t>(stop - i) : block;
        const uint16_t vectors = static_cast<uint16_t>(count / 64U);
        LocalTensor<bfloat16_t> gate{TPosition::VECIN, base + 0U, block};
        LocalTensor<bfloat16_t> up{TPosition::VECIN, base + block * 2U, block};
        LocalTensor<bfloat16_t> grad{TPosition::VECIN, base + block * 4U, block};
        LocalTensor<bfloat16_t> act{TPosition::VECOUT, base + block * 6U, block};
        LocalTensor<bfloat16_t> dg{TPosition::VECOUT, base + block * 8U, block};
        LocalTensor<bfloat16_t> du{TPosition::VECOUT, base + block * 10U, block};
        auto g = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
        auto u = reinterpret_cast<__ubuf__ bfloat16_t*>(up.GetPhyAddr());
        auto dy = reinterpret_cast<__ubuf__ bfloat16_t*>(grad.GetPhyAddr());
        auto z = reinterpret_cast<__ubuf__ bfloat16_t*>(act.GetPhyAddr());
        auto dzg = reinterpret_cast<__ubuf__ bfloat16_t*>(dg.GetPhyAddr());
        auto dzu = reinterpret_cast<__ubuf__ bfloat16_t*>(du.GetPhyAddr());

        WaitFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE3_V>(ev);
        __VEC_SCOPE__
        {
            for (uint16_t j = 0; j < vectors; ++j) {
                const uint32_t off = j * 64U;
                auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                Reg::RegTensor<bfloat16_t> tmp;
                Reg::RegTensor<float> rawG, rawU, gf, uf, one, zero, hi, lo, sig, silu, t, dh, gradG, gradU;
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, g + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawG, tmp, mask);
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, u + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawU, tmp, mask);
                Reg::Duplicate(hi, bound, mask);
                Reg::Duplicate(lo, -bound, mask);
                Reg::Duplicate(one, 1.0f, mask);
                Reg::Min(gf, rawG, hi, mask);
                Reg::Min(uf, rawU, hi, mask);
                Reg::Max(uf, uf, lo, mask);
                Reg::Muls(t, gf, -1.0f, mask);
                Reg::Exp(t, t, mask);
                Reg::Adds(t, t, 1.0f, mask);
                if (clipped) {
                    Reg::Adds(uf, uf, 0.0f, mask);
                    Reg::Div(sig, one, t, mask);
                    Reg::Div(silu, gf, t, mask);
                } else {
                    Reg::Div(sig, one, t, mask);
                    Reg::Div<float, &kDivMode>(silu, gf, t, mask);
                }
                Reg::Mul(t, silu, uf, mask);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, t, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(z + off, tmp, mask);
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, dy + off);
                Reg::Cast<float, bfloat16_t, toFloat>(dh, tmp, mask);
                Reg::Sub(t, one, sig, mask);
                Reg::Mul(t, t, gf, mask);
                Reg::Adds(t, t, 1.0f, mask);
                if (clipped) {
                    Reg::Mul(gradU, dh, gf, mask);
                    Reg::Mul(gradU, gradU, sig, mask);
                    Reg::Mul(gradG, t, sig, mask);
                    Reg::Mul(gradG, gradG, uf, mask);
                    Reg::Mul(gradG, gradG, dh, mask);
                } else {
                    // Match the plain CANN SwiGluGrad FP32 product order before the BF16 cast.
                    Reg::Mul(gradU, sig, dh, mask);
                    Reg::Mul(gradG, t, gradU, mask);
                    Reg::Mul(gradG, gradG, uf, mask);
                    Reg::Mul(gradU, gradU, gf, mask);
                }
                Reg::MaskReg active;
                Reg::Duplicate(zero, 0.0f, mask);
                Reg::Compare<float, CMPMODE::LE>(active, rawG, hi, mask);
                Reg::Select(gradG, gradG, zero, active);
                Reg::Compare<float, CMPMODE::LE>(active, rawU, hi, mask);
                Reg::Select(gradU, gradU, zero, active);
                Reg::Compare<float, CMPMODE::GE>(active, rawU, lo, mask);
                Reg::Select(gradU, gradU, zero, active);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, gradG, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzg + off, tmp, mask);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, gradU, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzu + off, tmp, mask);
            }
        }
        SetFlag<HardEvent::V_MTE2>(ev);
        if (i + 2U * block < stop) issueLoad(i + 2U * block, slot);
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopy(Plane(s.activation)[i], act, count);
        DataCopy(Plane(s.dz)[i], dg, count);
        DataCopy(Plane(s.dz)[size + i], du, count);
        SetFlag<HardEvent::MTE3_V>(ev);
        // Quantize dg and du directly from UB without re-reading s.dz from GM.
        const uint16_t qRows = static_cast<uint16_t>(count / 256U);
        quant.QuantizeTile(dg, reinterpret_cast<GM_ADDR>(s.mxDz.data), reinterpret_cast<GM_ADDR>(s.mxDz.scale),
                           qRows, 256U, 256U, i, true);
        quant.QuantizeTile(du, reinterpret_cast<GM_ADDR>(s.mxDz.data), reinterpret_cast<GM_ADDR>(s.mxDz.scale),
                           qRows, 256U, 256U, size + i, true);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    SyncFunc<HardEvent::MTE3_S>();
}

// Shared activation may reuse UB only between completed routed epilogues.
struct ActivationCursor {
    const SharedBF16Args* shared = nullptr;
    MegaMoeTrainTimerDevice* timer = nullptr;
    uint32_t next = 0;
    __aicore__ inline bool RunTile()
    {
        constexpr uint32_t block = 4096;
        const auto& s = *shared;
        const uint64_t size = uint64_t(s.m) * s.f;
        const uint64_t pos = uint64_t(next) * block;
        if (pos >= size) return false;
        const uint32_t count = size - pos < block ? static_cast<uint32_t>(size - pos) : block;
        MegaMoeTrainTimerTileScope interval(timer, MegaMoeTrainTimer::AIV_SWIGLU, 0, static_cast<uint32_t>(pos / s.f),
                                            0, 1, count, 0, 1, count, 0x1000);
        if (s.mxActivation.data && (count % 256U == 0U)) {
            static_assert(3U * block * 2U <= MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::gateData);
            LocalTensor<bfloat16_t> gate{TPosition::VECIN, 0U, block};
            LocalTensor<bfloat16_t> up{TPosition::VECIN, block * 2U, block};
            LocalTensor<bfloat16_t> act{TPosition::VECOUT, block * 4U, block};
            auto g = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
            auto u = reinterpret_cast<__ubuf__ bfloat16_t*>(up.GetPhyAddr());
            auto z = reinterpret_cast<__ubuf__ bfloat16_t*>(act.GetPhyAddr());
            const float bound = s.limit > 0 ? s.limit : 0x1.fffffep127f;
            const bool clipped = s.limit > 0;
            const uint16_t vectors = static_cast<uint16_t>(count / 64U);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID0>();
            MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
            DataCopy(gate, Plane(s.gateUp)[pos], count);
            DataCopy(up, Plane(s.gateUp)[size + pos], count);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            __VEC_SCOPE__
            {
                for (uint16_t j = 0; j < vectors; ++j) {
                    const uint32_t off = j * 64U;
                    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<bfloat16_t> tmp;
                    Reg::RegTensor<float> rawG, rawU, gf, uf, hi, lo, silu, t;
                    Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, g + off);
                    Reg::Cast<float, bfloat16_t, toFloat>(rawG, tmp, mask);
                    Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, u + off);
                    Reg::Cast<float, bfloat16_t, toFloat>(rawU, tmp, mask);
                    Reg::Duplicate(hi, bound, mask);
                    Reg::Duplicate(lo, -bound, mask);
                    Reg::Min(gf, rawG, hi, mask);
                    Reg::Min(uf, rawU, hi, mask);
                    Reg::Max(uf, uf, lo, mask);
                    Reg::Muls(t, gf, -1.0f, mask);
                    Reg::Exp(t, t, mask);
                    Reg::Adds(t, t, 1.0f, mask);
                    if (clipped) {
                        Reg::Adds(uf, uf, 0.0f, mask);
                        Reg::Div(silu, gf, t, mask);
                    } else {
                        Reg::Div<float, &kDivMode>(silu, gf, t, mask);
                    }
                    Reg::Mul(t, silu, uf, mask);
                    Reg::Cast<bfloat16_t, float, toBF>(tmp, t, mask);
                    Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(z + off, tmp, mask);
                }
            }
            MegaMoeTrainW8A8Vec::TrainMxQuant quant;
            quant.QuantizeTile(act, reinterpret_cast<GM_ADDR>(s.mxActivation.data),
                               reinterpret_cast<GM_ADDR>(s.mxActivation.scale),
                               static_cast<uint16_t>(count / 256U), 256U, 256U, pos, true);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID0>();
        } else {
            PipeBarrier<PIPE_ALL>();
            Activation<false>(s, static_cast<uint32_t>(pos / 1024U), 1U, pos + count);
        }
        next += GetBlockNum();
        return true;
    }
};

__aicore__ inline void BackwardInputs(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    if (s.recompute) Projections(s, resource);
    if (s.mxDy.data) {
        MegaMoeTrainW8A8::KernelGemm gemm(resource);
        MXMatmul(gemm, s.mxDy, s.mxW2T, s.dh, s.m, s.f, s.h);
        return;
    }
    Matmul<Row, Row, true>(resource, s.dy, s.w2, s.dh, s.m, s.f, s.h);
}

constexpr uint32_t kSharedMxGradientJobs = 5;

__aicore__ inline void BackwardMxProjection(const SharedBF16Args& s, MegaMoeTrainW8A8::KernelGemm& gemm,
                                             uint32_t job)
{
    const uint32_t pad = (s.m + 63) / 64 * 64;
    if (job == 0) {
        MXMatmul(gemm, s.mxDyToken, s.mxActivationToken, s.dw2, s.h, s.f, pad, true, false, false, s.fp32WeightGrad);
        return;
    }
    const uint32_t plane = (job - 1) / 2;
    const uint64_t size = uint64_t(plane) * s.h * s.f;
    if (job % 2) {
        const uint64_t dwBytes = s.fp32WeightGrad ? sizeof(float) : sizeof(bfloat16_t);
        MXMatmul(gemm, Offset(s.mxDzToken, uint64_t(plane) * s.f * pad), s.mxXToken,
                 s.dw1 + size * dwBytes, s.f, s.h, pad, true, false, false, s.fp32WeightGrad);
    } else {
        MXMatmul(gemm, Offset(s.mxDz, uint64_t(plane) * s.m * s.f), Offset(s.mxW1T, size),
                 plane ? s.dxUp : s.dxGate, s.m, s.h, s.f);
    }
}

template <bool DxAlreadyComputed = false>
__aicore__ inline void BackwardGradientsWithGemm(const SharedBF16Args& s, MegaMoeTrainW8A8::KernelGemm& gemm,
                                                 MegaMoeTrainTimerDevice* capture)
{
    MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_GRADS);
    const uint32_t pad = (s.m + 63) / 64 * 64;
    const uint64_t dwBytes = s.fp32WeightGrad ? sizeof(float) : sizeof(bfloat16_t);
    MXMatmul(gemm, s.mxDyToken, s.mxActivationToken, s.dw2, s.h, s.f, pad, false, false, true, s.fp32WeightGrad);
    if constexpr (DxAlreadyComputed) {
        if (s.f % 256U == 0U) {
            const uint32_t w = AscendC::GetBlockNum();
            const uint32_t dw2Tiles = ((s.h + 255U) / 256U) * ((s.f + 255U) / 256U);
            const uint32_t firstDw1 = (AscendC::GetBlockIdx() + w - (dw2Tiles % w)) % w;
            const auto dw1Params = MegaMoeTrainW8A8::MakeParams(
                reinterpret_cast<GM_ADDR>(s.mxDzToken.data), reinterpret_cast<GM_ADDR>(s.mxXToken.data),
                reinterpret_cast<GM_ADDR>(s.mxDzToken.scale), reinterpret_cast<GM_ADDR>(s.mxXToken.scale),
                reinterpret_cast<GM_ADDR>(s.dw1), 2U * s.f, s.h, pad);
            gemm.RunWeightRange(dw1Params, firstDw1, false, s.fp32WeightGrad);
        } else {
            for (uint32_t i = 0; i < 2; ++i) {
                uint64_t wf = uint64_t(i) * s.h * s.f;
                MXMatmul(gemm, Offset(s.mxDzToken, uint64_t(i) * s.f * pad), s.mxXToken, s.dw1 + wf * dwBytes,
                         s.f, s.h, pad, false, false, true, s.fp32WeightGrad);
            }
        }
    } else {
        for (uint32_t i = 0; i < 2; ++i) {
            uint64_t wf = uint64_t(i) * s.h * s.f;
            MXMatmul(gemm, Offset(s.mxDzToken, uint64_t(i) * s.f * pad), s.mxXToken, s.dw1 + wf * dwBytes,
                     s.f, s.h, pad, false, false, true, s.fp32WeightGrad);
            MXMatmul(gemm, Offset(s.mxDz, uint64_t(i) * s.m * s.f), Offset(s.mxW1T, wf), i ? s.dxUp : s.dxGate,
                     s.m, s.h, s.f, false, true, false);
        }
    }
}

template <bool DxAlreadyComputed = false>
__aicore__ inline void BackwardGradients(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource,
                                         MegaMoeTrainTimerDevice* capture)
{
    if (s.mxDy.data) {
        MegaMoeTrainW8A8::KernelGemm gemm(resource);
        BackwardGradientsWithGemm<DxAlreadyComputed>(s, gemm, capture);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_DW2);
        WeightMatmul(resource, s.dy, s.activation, s.dw2, s.h, s.f, s.m, s.fp32WeightGrad);
    }
    for (uint32_t i = 0; i < 2; ++i) {
        uint64_t dz = s.dz + uint64_t(i) * s.m * s.f * 2;
        const uint64_t wElements = uint64_t(i) * s.f * s.h;
        {
            MegaMoeTrainTimerFixedScope timer(
                capture, i ? MegaMoeTrainTimer::AIC_BW_SHARED_DW1_UP : MegaMoeTrainTimer::AIC_BW_SHARED_DW1_GATE);
            const uint64_t dwBytes = s.fp32WeightGrad ? sizeof(float) : sizeof(bfloat16_t);
            WeightMatmul(resource, dz, s.x, s.dw1 + wElements * dwBytes, s.f, s.h, s.m, s.fp32WeightGrad);
        }
        if constexpr (!DxAlreadyComputed) {
            MegaMoeTrainTimerFixedScope timer(
                capture, i ? MegaMoeTrainTimer::AIC_BW_SHARED_DX_UP : MegaMoeTrainTimer::AIC_BW_SHARED_DX_GATE);
            Matmul<Row, Row, true>(resource, dz, s.w1 + wElements * sizeof(bfloat16_t), i ? s.dxUp : s.dxGate, s.m, s.h, s.f);
        }
    }
}
template <class Publish, class Fetch>
__aicore__ inline void Backward(const SharedBF16Args& s, MegaMoeTrainTimerDevice* capture, Publish publish, Fetch fetch)
{
    if constexpr (g_coreType == AIC) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS);
        Catlass::Arch::Resource<Arch> resource;
        BackwardInputs(s, resource);
    } else {
        publish();
    }
    Fence();
    if constexpr (g_coreType == AIV) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIV_BW_SHARED_SWIGLU);
        Activation<true>(s);
    }
    Fence();
    if constexpr (g_coreType == AIC) {
        Catlass::Arch::Resource<Arch> resource;
        BackwardGradients(s, resource, capture);
    } else {
        fetch();
    }
    Fence();
}

// Round routed dX and (gate dX + up dX) separately, then add them in FP32.
__aicore__ inline void AddInputGradients(LocalTensor<bfloat16_t> routed, LocalTensor<bfloat16_t> gate,
                                         LocalTensor<bfloat16_t> up, LocalTensor<float> sum, LocalTensor<float> tmp,
                                         uint32_t n)
{
    PipeBarrier<PIPE_V>();
    Cast(sum, gate, RoundMode::CAST_NONE, n);
    Cast(tmp, up, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Add(sum, sum, tmp, n);
    PipeBarrier<PIPE_V>();
    Cast(gate, sum, RoundMode::CAST_RINT, n);
    Cast(tmp, routed, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Cast(sum, gate, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Add(sum, tmp, sum, n);
    PipeBarrier<PIPE_V>();
    Cast(routed, sum, RoundMode::CAST_RINT, n);
}

__aicore__ inline void AddToRouted(const SharedBF16Args& s, GM_ADDR routed, MegaMoeTrainTimerDevice* capture)
{
    Fence();
    if constexpr (g_coreType == AIV) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIV_SHARED_ADD);
        constexpr uint32_t width = 4096;
        LocalTensor<bfloat16_t> a{TPosition::VECIN, 0, width}, b{TPosition::VECIN, 8192, width};
        LocalTensor<float> sum{TPosition::VECCALC, 16384, width}, tmp{TPosition::VECCALC, 32768, width};
        auto y = Plane(reinterpret_cast<uint64_t>(routed));
        const uint64_t size = uint64_t(s.m) * s.h;
        for (uint64_t i = uint64_t(GetBlockIdx()) * width; i < size; i += uint64_t(2 * GetBlockNum()) * width) {
            const uint32_t n = size - i < width ? size - i : width;
            DataCopy(a, Plane(s.output)[i], n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            Cast(sum, a, RoundMode::CAST_NONE, n);
            DataCopy(b, y[i], n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            Cast(tmp, b, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Add(sum, tmp, sum, n);
            PipeBarrier<PIPE_V>();
            Cast(a, sum, RoundMode::CAST_RINT, n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
            DataCopy(y[i], a, n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID0>();
        }
    }
}
}  // namespace MegaMoeSharedBF16
