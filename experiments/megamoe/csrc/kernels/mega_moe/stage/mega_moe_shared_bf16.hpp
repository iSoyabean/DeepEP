// Copyright (c) 2026, Lu Lu
#pragma once
#include "common/mega_moe_shared_bf16_args.hpp"
#include "common/mega_moe_utils.hpp"
#include "timer/ascend_timer_device.hpp"
#include "catlass_gmm/mega_moe_bf16_catlass_impl.hpp"

namespace MegaMoeSharedBF16 {
using namespace AscendC;
using MegaMoeImpl::SharedBF16Args;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using Arch = Catlass::Arch::Ascend950;
using Policy = MegaMoeBF16ForwardCatlassImpl::DispatchPolicy;
using L1 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<256>>;
using L0 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<64>>;
using WideL1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<256>>;
using WideL0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<64>>;
using Swizzle = Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

static constexpr Reg::DivSpecificMode kDivMode{Reg::MaskMergeMode::ZEROING, true};

static constexpr Reg::CastTrait toFloat{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                        RoundMode::UNKNOWN};
static constexpr Reg::CastTrait toBF{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                     RoundMode::CAST_RINT};

template <class LA, class LB>
struct Copy : Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, LA, bfloat16_t, LB, bfloat16_t, Row, void> {
    using Base = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, LA, bfloat16_t, LB, bfloat16_t, Row, void>;
    template <class C>
    using CopyL0CToDst = Catlass::Gemm::Tile::CopyL0CToGmTla<Arch, typename Base::TensorL0C, C,
                                                             Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT, false>;
};

__aicore__ inline GlobalTensor<bfloat16_t> Plane(uint64_t address, bool reuseInL2 = false)
{
    GlobalTensor<bfloat16_t> result;
    result.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(address));
    if (!reuseInL2) result.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    return result;
}

__aicore__ inline void WaitActivation(const SharedBF16Args& s, uint32_t row);

template <class LA, class LB, bool CacheLeft = false, bool CacheRight = false, bool PublishRows = false,
          bool WideM = false>
__aicore__ inline void Matmul(Catlass::Arch::Resource<Arch>& resource, uint64_t left, uint64_t right, uint64_t out,
                              uint32_t m, uint32_t n, uint32_t k,
                              const SharedBF16Args* activation = nullptr, MegaMoeTrainTimerDevice* capture = nullptr,
                              __gm__ int32_t* rowReady = nullptr)
{
    using L1Shape = std::conditional_t<WideM, WideL1, L1>;
    using L0Shape = std::conditional_t<WideM, WideL0, L0>;
    using MM =
        Catlass::Gemm::Block::BlockMmadTla<Policy, L1Shape, L0Shape, bfloat16_t, bfloat16_t, bfloat16_t, void,
                                           Copy<LA, LB>>;
    MM mm(resource);
    auto a = tla::MakeTensor(Plane(left, CacheLeft), tla::MakeLayout<bfloat16_t, LA>(m, k), Catlass::Arch::PositionGM{});
    auto b = tla::MakeTensor(Plane(right, CacheRight), tla::MakeLayout<bfloat16_t, LB>(k, n), Catlass::Arch::PositionGM{});
    auto c = tla::MakeTensor(Plane(out), tla::MakeLayout<bfloat16_t, Row>(m, n), Catlass::Arch::PositionGM{});
    constexpr uint32_t tileM = WideM ? 256U : MegaMoeImpl::kSharedDownRows;
    constexpr uint32_t tileN = MegaMoeImpl::kSharedDownColumns;
    Swizzle scheduler({m, n, k}, Catlass::MakeCoord(tileM, tileN));
    uint32_t readyChunk = UINT32_MAX;
    for (uint32_t job = GetBlockIdx(); job < scheduler.GetCoreLoops(); job += GetBlockNum()) {
        auto coord = scheduler.GetBlockCoord(job);
        auto shape = scheduler.GetActualBlockShape(coord);
        const uint32_t i = coord.m() * tileM, j = coord.n() * tileN;
        if (activation && readyChunk != i / MegaMoeImpl::kSharedActivationRows) {
            MegaMoeTrainTimerFixedScope wait(capture, MegaMoeTrainTimer::AIC_SHARED_ACTIVATION_WAIT, true);
            WaitActivation(*activation, i);
            readyChunk = i / MegaMoeImpl::kSharedActivationRows;
        }
        auto aa = tla::GetTile(a, tla::MakeCoord(i, 0U), tla::MakeShape(shape.m(), shape.k()));
        auto bb = tla::GetTile(b, tla::MakeCoord(0U, j), tla::MakeShape(shape.k(), shape.n()));
        auto cc = tla::GetTile(c, tla::MakeCoord(i, j), tla::MakeShape(shape.m(), shape.n()));
        mm(aa, bb, cc, shape);
        if constexpr (PublishRows) {
            // Unpermute may read this row group as soon as all column tiles retire.
            MegaMoeImpl::SyncFuncStatic<HardEvent::FIX_S, EVENT_ID0>();
            AtomicAdd(rowReady + coord.m() * MegaMoeImpl::INT_CACHELINE, int32_t(1));
        }
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Projections(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    using namespace MegaMoeBF16ForwardCatlassImpl;
    using namespace MegaMoeBF16Impl::Wave;
    if (s.f % kPairedColumns != 0) {
        Matmul<Row, Col>(resource, s.x, s.w1, s.gateUp, s.m, s.f, s.h);
        Matmul<Row, Col>(resource, s.x, s.w1 + uint64_t(s.f) * s.h * 2, s.gateUp + uint64_t(s.m) * s.f * 2,
                         s.m, s.f, s.h);
        return;
    }
    using MM = Catlass::Gemm::Block::BlockMmadTla<Policy, WaveL1TileShape, WaveL0TileShape, bfloat16_t,
                                                bfloat16_t, bfloat16_t, void, WaveGmTileCopy<Col>>;
    MM mm(resource);
    auto weight = Plane(s.w1);
    weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(s.w1), 2ULL * s.f * s.h);
    auto a = tla::MakeTensor(Plane(s.x), tla::MakeLayout<bfloat16_t, Row>(s.m, s.h), Catlass::Arch::PositionGM{});
    auto b = tla::MakeTensor(weight, tla::MakeLayout<bfloat16_t, Col>(s.h, s.f * 2), Catlass::Arch::PositionGM{});
    auto layout = tla::MakeLayout<bfloat16_t, Row>(s.m, s.f);
    auto gate = tla::MakeTensor(Plane(s.gateUp), layout, Catlass::Arch::PositionGM{});
    auto up = tla::MakeTensor(Plane(s.gateUp + uint64_t(s.m) * s.f * 2), layout, Catlass::Arch::PositionGM{});
    Swizzle scheduler({s.m, s.f, s.h}, Catlass::MakeCoord(kGmm1Rows, kPairedColumns));
    for (uint32_t job = GetBlockIdx(); job < scheduler.GetCoreLoops(); job += GetBlockNum()) {
        const auto coord = scheduler.GetBlockCoord(job);
        const auto shape = scheduler.GetActualBlockShape(coord);
        const uint32_t row = coord.m() * kGmm1Rows, col = coord.n() * kPairedColumns;
        auto aa = tla::GetTile(a, tla::MakeCoord(row, 0U), tla::MakeShape(shape.m(), shape.k()));
        auto bb = tla::GetTile(b, tla::MakeCoord(0U, 2U * col), tla::MakeShape(shape.k(), 2U * shape.n()));
        auto gg = tla::GetTile(gate, tla::MakeCoord(row, col), tla::MakeShape(shape.m(), shape.n()));
        auto uu = tla::GetTile(up, tla::MakeCoord(row, col), tla::MakeShape(shape.m(), shape.n()));
        WaveGateUpWeight<decltype(bb)> paired(bb);
        WaveGateUpOutput<decltype(gg)> result(gg, uu);
        mm(aa, paired, result, Catlass::GemmCoord{shape.m(), 2U * shape.n(), shape.k()});
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Fence()
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
}

// Local MLP weights are unscaled BF16. Match the framework's FP32 activation and inclusive clamp gradient.
template <bool Backward>
__aicore__ inline void Activation(const SharedBF16Args& s, uint32_t worker = GetBlockIdx(),
                                  uint32_t workers = 2 * GetBlockNum(), uint64_t first = 0,
                                  uint64_t end = UINT64_MAX)
{
    constexpr uint32_t block = 1024;
    const uint64_t size = uint64_t(s.m) * s.f;
    LocalTensor<bfloat16_t> gate{TPosition::VECIN, 0, block}, up{TPosition::VECIN, 2048, block},
        grad{TPosition::VECIN, 4096, block}, act{TPosition::VECOUT, 6144, block}, dg{TPosition::VECOUT, 8192, block},
        du{TPosition::VECOUT, 10240, block};
    auto g = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
    auto u = reinterpret_cast<__ubuf__ bfloat16_t*>(up.GetPhyAddr());
    auto dy = reinterpret_cast<__ubuf__ bfloat16_t*>(grad.GetPhyAddr());
    auto z = reinterpret_cast<__ubuf__ bfloat16_t*>(act.GetPhyAddr());
    auto dzg = reinterpret_cast<__ubuf__ bfloat16_t*>(dg.GetPhyAddr());
    auto dzu = reinterpret_cast<__ubuf__ bfloat16_t*>(du.GetPhyAddr());
    const float bound = s.limit > 0 ? s.limit : 0x1.fffffep127f;
    const bool clipped = s.limit > 0;
    const uint64_t stop = end < size ? end : size;
    const uint32_t chunk = Backward ? (s.f < block ? s.f : block) : block;
    for (uint64_t job = worker;; job += workers) {
        const uint32_t tilesPerRow = (s.f + chunk - 1) / chunk;
        const uint64_t i = first + (Backward ? (job / tilesPerRow) * s.f + (job % tilesPerRow) * chunk
                                              : job * block);
        if (i >= stop) break;
        const uint64_t remaining = Backward ? s.f - (i % s.f) : stop - i;
        const uint32_t count = remaining < chunk ? remaining : chunk;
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
                    if constexpr (Backward) Reg::Div<float, &kDivMode>(sig, one, t, mask);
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
            DataCopy(Plane(s.activation)[i], act, count);
        }
        if constexpr (Backward) {
            DataCopy(Plane(s.activation)[i], act, count);
            const uint64_t paired = i + (i / s.f) * s.f;
            DataCopy(Plane(s.dz)[paired], dg, count);
            DataCopy(Plane(s.dz)[paired + s.f], du, count);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// Each lane publishes one cache line after its GM writes finish. AIV1 can
// enter the routed wave while AIC and AIV0 finish the shared MLP.
enum class ForwardFlag : uint32_t { Routes, GateUp, Activation };

__aicore__ inline GM_ADDR Flag(const SharedBF16Args& s, ForwardFlag stage, uint32_t chunk = 0)
{
    return reinterpret_cast<GM_ADDR>(s.forwardFlags) +
           (uint32_t(stage) + chunk) * GetBlockNum() * MegaMoeImpl::INT_CACHELINE * sizeof(int32_t);
}

__aicore__ inline __gm__ int32_t* OutputReady(const SharedBF16Args& s)
{
    return reinterpret_cast<__gm__ int32_t*>(
        Flag(s, ForwardFlag::Activation, MegaMoeImpl::SharedActivationChunks(s.m)));
}

__aicore__ inline void Signal(const SharedBF16Args& s, ForwardFlag stage, uint32_t worker, uint32_t chunk = 0)
{
    PipeBarrier<PIPE_ALL>();
    auto* flags = reinterpret_cast<__gm__ int32_t*>(Flag(s, stage, chunk));
    WriteGmByPassDCache(flags + worker * MegaMoeImpl::INT_CACHELINE, 1);
}

__aicore__ inline void Wait(const SharedBF16Args& s, ForwardFlag stage)
{
    MegaMoeImpl::WaitForAllCoreFlags(Flag(s, stage), GetBlockNum());
}

__aicore__ inline void WaitActivation(const SharedBF16Args& s, uint32_t row)
{
    MegaMoeImpl::WaitForAllCoreFlags(Flag(s, ForwardFlag::Activation, row / MegaMoeImpl::kSharedActivationRows),
                                    GetBlockNum());
}

__aicore__ inline void ForwardGateUp(const SharedBF16Args& s, MegaMoeTrainTimerDevice* capture)
{
    MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_SHARED_GATE_UP, true);
    Catlass::Arch::Resource<Arch> resource;
    Projections(s, resource);
    Signal(s, ForwardFlag::GateUp, GetBlockIdx());
}

__aicore__ inline void ForwardActivation(const SharedBF16Args& s, uint32_t worker, MegaMoeTrainTimerDevice* capture)
{
    {
        MegaMoeTrainTimerFixedScope wait(capture, MegaMoeTrainTimer::AIV_SHARED_GATE_WAIT);
        Wait(s, ForwardFlag::GateUp);
    }
    MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIV_SHARED_SWIGLU);
    const uint64_t stride = uint64_t(MegaMoeImpl::kSharedActivationRows) * s.f;
    for (uint32_t chunk = 0; chunk < MegaMoeImpl::SharedActivationChunks(s.m); ++chunk) {
        Activation<false>(s, worker, GetBlockNum(), chunk * stride, (chunk + 1) * stride);
        Signal(s, ForwardFlag::Activation, worker, chunk);
    }
}

__aicore__ inline void ForwardDown(const SharedBF16Args& s, MegaMoeTrainTimerDevice* capture)
{
    MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_SHARED_DOWN, true);
    Catlass::Arch::Resource<Arch> resource;
    Matmul<Row, Col, false, false, true>(
        resource, s.activation, s.w2, s.output, s.m, s.h, s.f, &s, capture, OutputReady(s));
}

__aicore__ inline void BackwardInputs(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    if (s.recompute) Projections(s, resource);
    Matmul<Row, Row, true, true, false, true>(resource, s.dy, s.w2, s.dh, s.m, s.f, s.h);
}

__aicore__ inline void BackwardGradients(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    // Reuse immutable caller operands across output tiles. Scratch planes
    // written by the vector lanes retain their existing cache policy.
    Matmul<Col, Row, true>(resource, s.dy, s.activation, s.dw2, s.h, s.f, s.m);
    Matmul<Col, Row, false, true>(resource, s.dz, s.x, s.dw1, 2 * s.f, s.h, s.m);
    // Accumulate both projections before the final BF16 rounding; dZ and W1 retain Gate then Up order.
    Matmul<Row, Row, false, true>(resource, s.dz, s.w1, s.dx, s.m, s.h, 2 * s.f);
}

__aicore__ inline void BackwardSharedDx(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    Matmul<Row, Row, false, true, false, true>(resource, s.dz, s.w1, s.dx, s.m, s.h, 2 * s.f);
}

__aicore__ inline void BackwardSharedWeightGrads(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    Matmul<Col, Row, true, false, false, true>(resource, s.dy, s.activation, s.dw2, s.h, s.f, s.m);
    Matmul<Col, Row, false, true, false, true>(resource, s.dz, s.x, s.dw1, 2 * s.f, s.h, s.m);
}

__aicore__ inline void BackwardPipelinedEntry(const SharedBF16Args& s, GM_ADDR sharedSync,
                                              MegaMoeTrainTimerDevice* capture)
{
    // Zero-bubble shared backward entry (no global Fence):
    // - AIC (32 cores) computes SharedInputs and immediately enters routed P1 DHP
    //   without waiting for AIV1 SharedSwiGLU.
    // - AIV1 (32 cores) waits only for AIC SharedInputs, computes SharedSwiGLU -> GM,
    //   signals aiv1Done, and immediately enters routed P1 SwiGLUGrad.
    // - AIV0 (32 cores) returns immediately at t=0 to run Gather -> Staged dO Dispatch -> W2 prefetch.
    auto* aicDone = reinterpret_cast<__gm__ int32_t*>(sharedSync);
    auto* aiv1Done = aicDone + MegaMoeImpl::INT_CACHELINE;
    const int32_t target = static_cast<int32_t>(GetBlockNum());

    if constexpr (g_coreType == AIC) {
        {
            MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS, true);
            Catlass::Arch::Resource<Arch> resource;
            BackwardInputs(s, resource);
        }
        PipeBarrier<PIPE_ALL>();
        AtomicAdd(aicDone, int32_t(1));
    } else if (GetSubBlockIdx() == 1) {
        while (ReadGmByPassDCache(aicDone) < target) {
        }
        DataSyncBarrier<MemDsbT::ALL>();
        {
            MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIV_BW_SHARED_SWIGLU);
            Activation<true>(s, GetBlockIdx() / 2U, GetBlockNum());
        }
        PipeBarrier<PIPE_ALL>();
        AtomicAdd(aiv1Done, int32_t(1));
    }
}

__aicore__ inline void RunDeferredSharedDx(const SharedBF16Args& s, GM_ADDR sharedSync,
                                           MegaMoeTrainTimerDevice* capture)
{
    if constexpr (g_coreType == AIC) {
        auto* aiv1Done = reinterpret_cast<__gm__ int32_t*>(sharedSync) + MegaMoeImpl::INT_CACHELINE;
        auto* sharedDxDone = reinterpret_cast<__gm__ int32_t*>(sharedSync) + 15U * MegaMoeImpl::INT_CACHELINE;
        const int32_t target = static_cast<int32_t>(GetBlockNum());
        while (ReadGmByPassDCache(aiv1Done) < target) {
        }
        DataSyncBarrier<MemDsbT::ALL>();
        {
            MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_DX, true);
            Catlass::Arch::Resource<Arch> resource;
            BackwardSharedDx(s, resource);
        }
        PipeBarrier<PIPE_ALL>();
        AtomicAdd(sharedDxDone, int32_t(1));
    }
}

__aicore__ inline void RunDeferredSharedWeightGrads(const SharedBF16Args& s, MegaMoeTrainTimerDevice* capture)
{
    if constexpr (g_coreType == AIC) {
        {
            MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_GRADS, true);
            Catlass::Arch::Resource<Arch> resource;
            BackwardSharedWeightGrads(s, resource);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
template <class Publish, class Fetch>
__aicore__ inline void Backward(const SharedBF16Args& s, MegaMoeTrainTimerDevice* capture, Publish publish, Fetch fetch)
{
    if constexpr (g_coreType == AIC) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS, true);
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
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_GRADS, true);
        Catlass::Arch::Resource<Arch> resource;
        BackwardGradients(s, resource);
    } else {
        fetch();
    }
    Fence();
}

template <class Aiv0Comm>
__aicore__ inline void BackwardDecoupled(const SharedBF16Args& s, GM_ADDR sharedSync,
                                         MegaMoeTrainTimerDevice* capture, Aiv0Comm aiv0Comm)
{
    // Decoupled shared backward:
    // - AIV0 (32 cores) owns HCCS communication continuously from t=0 (Gather -> W2 -> dO Dispatch)
    //   without ever stalling on global Fence() or touching Shared SwiGLU.
    // - AIV1 (32 cores) owns Shared SwiGLU compute and synchronizes only with AIC via GM flags.
    auto* aicDone = reinterpret_cast<__gm__ int32_t*>(sharedSync);
    auto* aiv1Done = aicDone + MegaMoeImpl::INT_CACHELINE;
    const int32_t target = static_cast<int32_t>(GetBlockNum());

    if constexpr (g_coreType == AIC) {
        {
            MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS, true);
            Catlass::Arch::Resource<Arch> resource;
            BackwardInputs(s, resource);
        }
        PipeBarrier<PIPE_ALL>();
        AtomicAdd(aicDone, int32_t(1));
        while (ReadGmByPassDCache(aiv1Done) < target) {
        }
        DataSyncBarrier<MemDsbT::ALL>();
        {
            MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_GRADS, true);
            Catlass::Arch::Resource<Arch> resource;
            BackwardGradients(s, resource);
        }
    } else if (GetSubBlockIdx() == 0) {
        aiv0Comm();
    } else {
        while (ReadGmByPassDCache(aicDone) < target) {
        }
        DataSyncBarrier<MemDsbT::ALL>();
        {
            MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIV_BW_SHARED_SWIGLU);
            Activation<true>(s, GetBlockIdx() / 2U, GetBlockNum());
        }
        PipeBarrier<PIPE_ALL>();
        AtomicAdd(aiv1Done, int32_t(1));
    }
    Fence();
}

}  // namespace MegaMoeSharedBF16
