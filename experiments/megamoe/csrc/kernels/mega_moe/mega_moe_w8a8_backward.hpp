// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Native W8A8 backward consuming the forward Wave's canonical expert rows.
// Cube uses MXFP8 throughout; BF16 vector arithmetic follows BF16 train.
#pragma once

#include <type_traits>

#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "catlass_gmm/mega_moe_w8a8_catlass_backward.hpp"
#include "common/mega_moe_w8a8_backward_params.hpp"
#include "common/mega_moe_w8a8_dz_ready.hpp"
#include "common/mega_moe_gradient_tiles.hpp"
#include "common/w8a8_replica.hpp"
#include "epilogue/block_epilogue_mx_quant_backward.hpp"
#include "epilogue/block_epilogue_swiglu_w8a8_backward.hpp"
#include "epilogue/topk_grad_reduce.hpp"
#include "stage/mega_moe_staged_wave_backward.hpp"
#include "stage/mega_moe_unpermute_bf16.hpp"
#ifdef DEEPEP_MEGAMOE_UDMA
#include "../mega_moe_urma/mega_moe_dispatch.hpp"
#endif
#ifdef DEEPEP_MEGAMOE_UDMA
#include "../mega_moe_urma/mega_moe_combine.hpp"
#include "common/mega_moe_udma_qp.hpp"
#endif
#include "stage/mega_moe_shared_bf16.hpp"
#include "common/mega_moe_replay_peer_range.hpp"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeTrainW8A8 {
using namespace AscendC;
using VecShape = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<256>>;
using BwdSwi = MegaMoeTrainW8A8Vec::TrainSwigluBackwardBF16<VecShape>;
using Quant = MegaMoeTrainW8A8Vec::TrainMxQuant;

// Flag 6 fences routing/activation stages; 8/10 transfer BF16 matrix ownership.
// Avoid CANN's reserved SyncAll flags 11..14. Wait on MTE2, then bridge to S
// so both data reads and scalar metadata reads observe the producer.
// Paired AIV1 uses the high flag bank, exactly as in BF16 train.
__aicore__ inline void VectorPublish(uint16_t flag = 6)
{
    SyncFunc<HardEvent::MTE3_S>();
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    CrossCoreSetFlag<4, PIPE_MTE3>(flag);
}
__aicore__ inline void CubeWait(uint16_t flag = 6)
{
    CrossCoreWaitFlag<4, PIPE_MTE2>(flag);
    CrossCoreWaitFlag<4, PIPE_MTE2>(flag + 16);
    SetFlag<HardEvent::MTE2_S>(7);
    WaitFlag<HardEvent::MTE2_S>(7);
}
__aicore__ inline void CubePublish(uint16_t flag = 4)
{
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<4, PIPE_FIX>(flag);
    CrossCoreSetFlag<4, PIPE_FIX>(flag + 16);
}
__aicore__ inline void VectorWait(uint16_t flag = 4)
{
    CrossCoreWaitFlag<4, PIPE_MTE2>(flag);
    SetFlag<HardEvent::MTE2_S>(7);
    WaitFlag<HardEvent::MTE2_S>(7);
    SyncAll<true>();
}

class FusedTrain {
public:
    __aicore__ inline FusedTrain(const TrainParams& args, MegaMoeTrainTimerDevice* timer,
                                 Catlass::Arch::Resource<Arch>* resource = nullptr)
        : a(args),
          timer_(timer),
          cubeResource_(resource),
          peer(args.world, args.maxTokens, args.hidden, args.topk, args.experts, args.topkWeightType)
    {
    }
    __aicore__ inline void Backward();

private:
    TrainParams a;
    MegaMoeBalance::GradientTiles gradientTiles_;
    MegaMoeBalance::MxReplica replica_;
#ifdef DEEPEP_MEGAMOE_TIMER
    bool firstReplicaRelease_[2]{};
#endif

    __aicore__ inline uint64_t DgradExpert(uint32_t expert, uint32_t plane, uint64_t execution, uint64_t stride) const
    {
        if (a.homeWeights[plane] && expert < a.experts / 2) return a.homeWeights[plane] + expert * stride;
        return execution + (expert - a.dgradSlotBase) * stride;
    }

    __aicore__ inline GM_ADDR GradientOutput(uint32_t expert, uint32_t matrix) const
    {
        if (a.balanceMap && expert >= a.experts / 2) return gradientTiles_.Partial(a.rank, expert, matrix);
        const uint64_t bytes = uint64_t(a.ffn) * a.hidden * (matrix ? 1 : 2) * WeightGradBytes();
        return Addr((matrix ? a.dw2 : a.dw1) + expert * bytes);
    }

    __aicore__ inline void RunGradientJob(const Gemm::Params& params, uint32_t job, uint32_t e, uint32_t matrix)
    {
        // The dZ readiness checks, GEMM and owner publication share one weight-tile order.
        cubeGemm->RunWeightTile(params, job, a.transposeWeightGrad, a.fp32WeightGrad,
                                gradientTiles_.packedPartials && e >= a.experts / 2);
        if (!a.balanceMap || (e < a.experts / 2 && !gradientTiles_.SharedHome(e))) return;
        const auto coord = WeightBlockCoord(params.problemShape, job);
        const uint32_t row = coord.m() * 256, col = coord.n() * 256, columns = matrix ? a.ffn : a.hidden;
        auto* flags = gradientTiles_.Flags(a.rank, e, matrix);
        // A W8A8 FIX tile releases two 128x256 owner reduction tiles.
        MegaMoeBalance::PublishGradientTile(flags, a.balanceEpoch, row, col, columns);
#ifdef DEEPEP_MEGAMOE_TIMER
        // Sample the first visible 128-row replica tile per Cube and projection.
        if (timer_ && e >= a.experts / 2 && !firstReplicaRelease_[matrix]) {
            firstReplicaRelease_[matrix] = true;
            const auto before = timer_->SaveMetadataContext();
            {
                MegaMoeTrainTimerPassiveScope release(timer_, matrix ? MegaMoeTrainTimer::AIC_BW_DW2
                                                                     : MegaMoeTrainTimer::AIC_BW_DW1,
                                                      e, row, 128, col, 128, 256, 0, 256, 0x4250);
            }
            timer_->RestoreMetadataContext(before);
        }
#endif
        MegaMoeBalance::PublishGradientTile(flags, a.balanceEpoch, row + 128, col, columns);
    }

    MegaMoeTrainTimerDevice* timer_;
    Catlass::Arch::Resource<Arch>* cubeResource_;
    PeerLayout peer;
    KernelGemm* cubeGemm = nullptr;
    Quant quant;
    struct HpTokenConsumer {
        static constexpr bool enabled = true;
        FusedTrain* owner;
        uint32_t expert, row, column;
        template <bool PreserveDUp = false>
        __aicore__ inline void operator()(LocalTensor<bfloat16_t> hp, uint32_t rows, uint32_t columns,
                                          uint32_t stride) const
        {
            owner->QuantizeHpUb<PreserveDUp>(hp, stride, expert, row, column, rows, columns);
        }
    };
    template <bool PreserveDUp>
    __aicore__ inline void QuantizeHpUb(LocalTensor<bfloat16_t> hp, uint32_t stride, uint32_t e, uint32_t row,
                                        uint32_t column, uint32_t rows, uint32_t columns);
    // Per-Cube cursor, initialized at backward entry before any use.
    bool priorityDw1_;
    __aicore__ inline void SelectDw1Expert();
    __aicore__ inline uint32_t FirstDw1Job() const;
    uint32_t dw1Expert_, dw1Job_, dw1GradReady_, dw1XReady_;
    __aicore__ inline uint32_t RotatedStart(uint32_t offset) const
    {
        const uint32_t w = GetBlockNum();
        return (GetBlockIdx() + w - (offset % w)) % w;
    }
    __aicore__ inline uint32_t ActiveExpertsBefore(uint32_t e) const
    {
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < e; ++i) {
            if (Rows(i)) ++cnt;
        }
        return cnt;
    }
    __aicore__ inline uint32_t Dw2Start(uint32_t e) const
    {
        const uint32_t jobs = ((a.hidden + 255U) / 256U) * ((a.ffn + 255U) / 256U);
        return RotatedStart(ActiveExpertsBefore(e) * jobs);
    }
    __aicore__ inline uint32_t Dw1Start(uint32_t e) const
    {
        const uint32_t jobs = ((2U * a.ffn + 255U) / 256U) * ((a.hidden + 255U) / 256U);
        return RotatedStart((GetBlockNum() / 2U) + ActiveExpertsBefore(e) * jobs);
    }
    __aicore__ inline uint32_t DxStart(uint32_t e) const
    {
        uint32_t tiles = 0;
        const uint32_t nTiles = (a.hidden + 255U) / 256U;
        for (uint32_t i = 0; i < e; ++i) {
            const uint32_t m = Rows(i);
            if (m) tiles += ((m + 255U) / 256U) * nTiles;
        }
        return RotatedStart(tiles);
    }
    __aicore__ inline bool CanRunReadyDw1Tile();
    __aicore__ inline Gemm::Params MakeDw1Params(uint32_t expert, uint32_t k) const;
    __aicore__ inline void RunReadyDw1Tile();
    __aicore__ inline void WaitDw2InputsWithDw1(uint32_t e);
    __aicore__ inline uint32_t WeightBytes() const
    {
        return a.topkWeightType ? 4U : 2U;
    }
    __aicore__ inline uint32_t WeightGradBytes() const
    {
        return a.fp32WeightGrad ? 4U : 2U;
    }
    __aicore__ inline uint32_t VCore() const
    {
        return GetBlockIdx();
    }
    __aicore__ inline uint32_t VCores() const
    {
        return GetBlockNum() * 2;
    }
    __aicore__ inline bool UsesBackwardUdma() const
    {
        return a.udmaStages & (MegaMoeTransport::BackwardRedispatch | MegaMoeTransport::BackwardDispatch |
                               MegaMoeTransport::BackwardCombine);
    }
    __aicore__ inline bool UsesReplicaSchedule() const
    {
        return !UsesBackwardUdma() ||
               (MegaMoeTransport::W8A8StageMask(a.udmaStages) == MegaMoeTransport::kW8A8Default &&
                a.balanceMap && a.homeWeights[0] &&
                a.shared.mxDy.data && a.shared.quantizeBackwardTokens && a.replaySourceX && !a.dispatchBf16 &&
                a.saveMode == kSaveMxFp8 && a.tokens % 64U == 0 &&
                a.hidden % 256U == 0 && a.ffn % 256U == 0);
    }
#ifdef DEEPEP_MEGAMOE_UDMA
    __aicore__ inline uint32_t BackwardUdmaQueue() const
    {
        return MegaMoeImpl::TrainingUdmaQueueForOwner(VCore() / 2, a.rank, a.world, a.ranksPerNode, GetBlockNum());
    }
#endif
    __aicore__ inline bool OwnsDxCombine() const
    {
        // The replay/gradient producer can send completed rows between its tiles.
        bool useAiv1 = UsesWholeDxRows() && a.shared.f && a.saveMode == kSaveMxFp8 && a.replaySourceX;
#ifdef DEEPEP_MEGAMOE_UDMA
        useAiv1 = useAiv1 || (a.udmaStages & MegaMoeTransport::BackwardCombine);
#endif
        return VCore() % 2 == (useAiv1 ? 1U : 0U);
    }
    __aicore__ inline GM_ADDR Addr(uint64_t p) const
    {
        return reinterpret_cast<GM_ADDR>(p);
    }
    __aicore__ inline GM_ADDR Peer(uint32_t rank, uint64_t offset) const
    {
        auto peers = reinterpret_cast<__gm__ uint64_t*>(a.peers);
        return reinterpret_cast<GM_ADDR>(ReadGmByPassDCache(peers + rank) + offset);
    }
    __aicore__ inline int32_t I32(uint64_t p, uint64_t i) const
    {
        return ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(p) + i);
    }
    static constexpr uint32_t kMaxCachedExperts = 32;
    uint32_t cachedOffsets_[kMaxCachedExperts + 1]{};
    uint32_t cachedPadBegins_[kMaxCachedExperts + 1]{};
    bool hasCachedOffsets_ = false;
    __aicore__ inline void InitExpertOffsetCache()
    {
        if (a.experts <= kMaxCachedExperts) {
            uint32_t padSum = 0;
            for (uint32_t i = 0; i <= a.experts; ++i) {
                cachedOffsets_[i] = static_cast<uint32_t>(I32(a.offsets, i));
                cachedPadBegins_[i] = padSum;
                if (i < a.experts) {
                    const uint32_t nextOff = static_cast<uint32_t>(I32(a.offsets, i + 1));
                    const uint32_t r = nextOff - cachedOffsets_[i];
                    padSum += (r + 63U) / 64U * 64U;
                }
            }
            hasCachedOffsets_ = true;
        }
    }
    __aicore__ inline uint32_t Begin(uint32_t e) const
    {
        return hasCachedOffsets_ ? cachedOffsets_[e] : static_cast<uint32_t>(I32(a.offsets, e));
    }
    __aicore__ inline uint32_t Rows(uint32_t e) const
    {
        return Begin(e + 1) - Begin(e);
    }
    __aicore__ inline uint32_t Total() const
    {
        return Begin(a.experts);
    }
    __aicore__ inline uint64_t DqData(uint32_t e) const
    {
        return a.packedY + uint64_t(Begin(e)) * a.hidden * 2;
    }
    __aicore__ inline uint64_t DqScale(uint32_t e) const
    {
        return DqData(e) + uint64_t(Rows(e)) * a.hidden;
    }
    __aicore__ inline uint32_t PadBegin(uint32_t e) const
    {
        if (hasCachedOffsets_) return cachedPadBegins_[e];
        uint32_t sum = 0;
        for (uint32_t i = 0; i < e; ++i) sum += (Rows(i) + 63) / 64 * 64;
        return sum;
    }

    __aicore__ inline void RankFence(uint32_t phase);
    __aicore__ inline void FenceReturnedDxDp();
    __aicore__ inline void SourceFenceForSharedReplay();
    __aicore__ inline bool PeerwiseSourceReady() const;
    __aicore__ inline void WaitReplaySource(uint32_t rank);
    __aicore__ inline bool UsesReplayRowReady(uint32_t expert) const;
    __aicore__ inline uint64_t ReplayRowsReadyAddress(uint32_t expert, uint32_t group) const;
    __aicore__ inline void PublishReplayRows(uint32_t expert, uint32_t first, uint32_t count);
    __aicore__ inline void WaitReplayRows(uint32_t expert, uint32_t group, uint32_t count);
    uint32_t sourceReady_[4]{};
    __aicore__ inline void Copy(uint64_t dst, uint64_t src, uint64_t bytes, bool cacheData = false);
    __aicore__ inline void Zero(uint64_t dst, uint64_t bytes);
    __aicore__ inline void StoreRouteProbabilities(LocalTensor<int32_t> maps, uint32_t first, uint32_t rows);
    __aicore__ inline void LoadBF(LocalTensor<bfloat16_t> dst, uint64_t src, uint32_t count);
    __aicore__ inline void LoadBFMatrix(LocalTensor<bfloat16_t> dst, uint64_t src, uint32_t rows, uint32_t columns,
                                        uint32_t width);
    __aicore__ inline void PublishDy();
    __aicore__ inline __gm__ int32_t* SharedDyReady(uint32_t group) const;
    static constexpr uint32_t kReplayBatchRows = 32;
    template <bool WaitForCompletion = true>
    __aicore__ inline void FetchRows(LocalTensor<int32_t> records, uint32_t count, uint64_t peerOffset, uint64_t dst,
                                     uint32_t rowBytes,
                                     MegaMoeTransport::Stage stage = MegaMoeTransport::BackwardDispatch);
    struct ReplayWindow {
        uint32_t source = UINT32_MAX;
        uint32_t first = 0, end = 0, deferredDxChecks = 0;
        bool pending = false, more = false, started = false;
    };
    template <bool Prefetch = false>
    __aicore__ inline void ReplaySourceRows(uint32_t worker, uint32_t workers, uint32_t expert, bool wideRemote = false,
                                           uint32_t visit = 0, uint32_t* sendVisit = nullptr, uint32_t* sendSeq = nullptr,
                                           ReplayWindow* initial = nullptr);
    template <class Visit>
    __aicore__ inline void ForEachExpertPeerRange(uint32_t expert, uint32_t worker, uint32_t workers,
                                                  const Visit& visit) const;
    __aicore__ inline void QuantizeReplayRows(uint32_t first, uint32_t count);
    __aicore__ inline void PrepareRawRows(uint32_t worker, uint32_t workers);
    __aicore__ inline void ReplayBeforeDispatch();
    __aicore__ inline void ComputeSharedDhp();
    __aicore__ inline void ComputeStreamedSharedGradients(KernelGemm* sharedGemm);
    __aicore__ inline void PrepareSharedGradientInputs();
    __aicore__ inline void DispatchDy(uint32_t e, uint32_t first, uint32_t rows, uint32_t& ping, bool remote);
    __aicore__ inline uint32_t SourceRow(uint32_t e, uint32_t source) const;
    __aicore__ inline void Combine(bool backward);
    __aicore__ inline void CombinePipelined(bool backward, uint32_t worker, uint32_t workers);
    __aicore__ inline void CopyTopkGradient(uint32_t worker, uint32_t workers);
    __aicore__ inline void GradientTile(uint32_t e, uint32_t row, uint32_t col, uint32_t rows, uint32_t cols);
    __aicore__ inline void TokenQuantRows(uint64_t source, uint64_t q, uint64_t scale, uint32_t width, uint32_t worker,
                                          uint32_t workers, uint32_t rows, uint32_t firstRow, uint32_t paddedBefore);
    __aicore__ inline void TokenQuantRange(uint64_t source, uint64_t q, uint64_t scale, uint32_t width, uint32_t worker,
                                           uint32_t workers, uint32_t expert = 0xffffffffU);
    __aicore__ inline void DecodeRange(uint64_t q, uint64_t scale, uint64_t out, uint32_t width, uint32_t worker,
                                       uint32_t workers, uint32_t rows = 0xffffffffU);
    __aicore__ inline void RequantizeToken(uint64_t input, uint64_t inputScale, uint64_t output, uint64_t outputScale,
                                           uint32_t width, uint32_t worker, uint32_t workers,
                                           uint32_t expert = 0xffffffffU, bool gradient = false, bool waitReplay = false);
    template <uint32_t TileRows, uint32_t TileColumns>
    __aicore__ inline void RequantizeTokenTiles(uint64_t input, uint64_t inputScale, uint64_t output,
                                                uint64_t outputScale, uint32_t width, uint32_t worker,
                                                uint32_t workers, uint32_t expert, bool gradient, bool waitReplay);
    __aicore__ inline void PrepareXExpert(uint32_t e, bool forward);
    __aicore__ inline void TokenQuantTile(uint64_t source, uint64_t q, uint64_t scale, uint32_t width, uint32_t e,
                                          uint32_t row, uint32_t col, uint32_t rows, uint32_t cols);
    __aicore__ inline void TokenQuantUb(LocalTensor<bfloat16_t> source, uint32_t stride, uint64_t q, uint64_t scale,
                                        uint32_t width, uint32_t e, uint32_t row, uint32_t col, uint32_t rows,
                                        uint32_t cols);
    __aicore__ inline bool UsesWholeDxRows() const
    {
        // FlexBal MTE can return completed columns while other Cubes finish a row group.
        return !a.balanceMap || (a.udmaStages & MegaMoeTransport::BackwardCombine);
    }
    static constexpr uint32_t kDxHalfTiles = 14;
    static constexpr uint32_t kDxHalfColumns = kDxHalfTiles * 256;
    __aicore__ inline bool UsesUdmaDxHalves() const
    {
#ifdef DEEPEP_MEGAMOE_UDMA
        return MegaMoeTransport::W8A8StageMask(a.udmaStages) == MegaMoeTransport::kW8A8Default && a.flexbalFastPath &&
               a.hidden == 2 * kDxHalfColumns && UsesReplicaSchedule();
#else
        return false;
#endif
    }
    // The sender can issue one half early, then advances only after the other half.
    uint32_t dxSentHalf_ = 0;
    __aicore__ inline void SendTile(uint32_t e, uint32_t localRow, uint32_t col, uint32_t rows, uint32_t cols);
#ifdef DEEPEP_MEGAMOE_UDMA
    __aicore__ inline bool UsesDxPutWindows() const
    {
        return MegaMoeTransport::UseW8A8SmallHiddenTuning(a.udmaStages) && !UsesUdmaDxHalves();
    }
    struct DxPutWindow {
        int32_t peer = -1;
        uint32_t rows = 0;
#ifdef DEEPEP_MEGAMOE_TIMER
        uint32_t expert = 0, row = 0, column = 0, width = 0;
#endif
    };
    static constexpr uint32_t kDxWindowPeers = 4;
    DxPutWindow pendingDx_[kDxWindowPeers];
    __aicore__ inline void RetireDxWindow(DxPutWindow& window);
    __aicore__ inline void RetireDxPutForPeer(uint32_t peer);
    __aicore__ inline void RetireDxPut();
#endif
    __aicore__ inline void SendDxRows(uint32_t expert, uint32_t row, uint32_t rows, uint32_t col, uint32_t columns,
                                     bool drain);
    __aicore__ inline void ComputeDp(uint32_t worker, uint32_t workers);
    __aicore__ inline void SendDpRows(uint32_t start, uint32_t rows, LocalTensor<float> sums, uint32_t dpSlot = 0U,
                                      uint32_t ubShift = 0U);
    __aicore__ inline uint32_t RowFlagCount() const
    {
        return a.experts * ((a.capacity + 255) / 256);
    }
    __aicore__ inline uint32_t DzStripes() const
    {
        return a.saveMode != kSaveNone && a.ffn % 256 == 0 ? a.ffn / 256 : 0;
    }
    __aicore__ inline bool AggregatesDzDone() const
    {
        return MegaMoeTrainW8A8::AggregatesDzDone(a.flexbalFastPath, DzStripes());
    }
    __aicore__ inline __gm__ int32_t* DzStripeReady(uint32_t expert, uint32_t stripe) const
    {
        const uint64_t base = uint64_t(RowFlagCount()) + 11ULL * a.experts * VCores();
        return reinterpret_cast<__gm__ int32_t*>(a.pipeline + (base + uint64_t(expert) * DzStripes() + stripe) * 64);
    }
    __aicore__ inline uint64_t FlagAddress(uint32_t section, uint32_t e, uint32_t worker) const;
    __aicore__ inline void PublishFlag(uint32_t section, uint32_t e, uint32_t worker, uint32_t value);
    __aicore__ inline void WaitFlagValue(uint32_t section, uint32_t e, uint32_t worker, uint32_t value);
    __aicore__ inline void WaitWorkers(uint32_t section, uint32_t e, uint32_t count, uint32_t value = 1);

    using WavePlan = MegaMoeImpl::StagedBackwardWavePlan<256>;
    struct ExpertPeerEnds {
        const FusedTrain& train;
        uint32_t expert;
        __aicore__ inline uint32_t Get(uint32_t peer) const
        {
            return train.SourceRow(expert, peer + 1);
        }
    };
    __aicore__ inline void PrepareWavePlans();
    __aicore__ inline WavePlan LoadWavePlan(uint32_t expert, uint32_t rows, uint32_t precedingTiles) const;
    __aicore__ inline void DispatchTiles();
    __aicore__ inline void ConsumeGradientTile(uint32_t expert, uint32_t row, uint32_t rows, uint32_t col,
                                               uint32_t columns);
    __aicore__ inline void RecomputeGateUp(bool waitForReplay);
    __aicore__ inline void ComputeOutputTiles(bool backward);
    __aicore__ inline void ComputeOutputExpert(bool backward, uint32_t e);
    __aicore__ inline uint32_t FirstDxDw2Job(uint32_t expert, bool dx) const;
    // FlexBal stores replicas in the second half. Visit that half first on
    // receiver ranks. Tensor offsets and per-expert flags always use physical IDs.
    uint32_t firstBackwardExpert_ = 0;
    __aicore__ inline uint32_t BackwardExpert(uint32_t visit) const
    {
        const uint32_t e = firstBackwardExpert_ + visit;
        return e < a.experts ? e : e - a.experts;
    }
    static constexpr uint32_t kSharedComplete = 0x7fffffffU;
    bool borrowShared_ = false;
    uint32_t sharedGradientJob_ = 0, sharedProducersReady_ = 0;
    __aicore__ inline bool CanBorrowSharedGradient();
    __aicore__ inline void RunSharedGradient();
    uint32_t dw2DonorVisit_ = 0;
    uint32_t dw2Job_ = 0;
    uint32_t dw2Producers_ = 0;
    __aicore__ inline Gemm::Params MakeDw2Params(uint32_t e, uint32_t k) const;
    __aicore__ inline bool CanBorrowDw2(uint32_t visit);
    __aicore__ inline void WaitDhpInput(uint32_t visit, uint32_t row, uint32_t rows);
    __aicore__ inline void ComputeEarlyDw2();
    __aicore__ inline void PrepareDExpert(uint32_t e);
    __aicore__ inline bool SendNextDxTile(uint32_t& visit, uint32_t& sequence, bool wait);
    __aicore__ inline bool SendNextDxRowGroup(uint32_t& visit, uint32_t& sequence, bool wait);
    __aicore__ inline bool SendNextDx(uint32_t& visit, uint32_t& sequence, bool wait)
    {
        return UsesWholeDxRows() ? SendNextDxRowGroup(visit, sequence, wait) : SendNextDxTile(visit, sequence, wait);
    }
    __aicore__ inline void ComputeDBTiles();
    __aicore__ inline void ConsumeGradientTiles(uint32_t& combineExpert, uint32_t& combineSequence,
                                                bool replayPerExpert);
    __aicore__ inline void ComputeWgrad();
    __aicore__ inline void BackwardPipeline();
};

__aicore__ inline void FusedTrain::Copy(uint64_t dst, uint64_t src, uint64_t bytes, bool cacheData)
{
    GlobalTensor<uint8_t> gs, gd;
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
    gd.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
    gs.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    gd.SetL2CacheHint(cacheData ? AscendC::CacheMode::CACHE_MODE_NORMAL : AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint8_t> tmp{TPosition::VECIN, 0, 16384};
    // UB 0 may still contain scalar route counters or vector quantization
    // input. MTE3_MTE2 alone only retires DMA readers; it does not retire S/V
    // writers from the previous stage before this MTE2 fill.
    SyncFunc<HardEvent::S_MTE2>();
    SyncFunc<HardEvent::V_MTE2>();
    for (uint64_t off = 0; off < bytes; off += 16384) {
        const uint32_t n = bytes - off < 16384 ? bytes - off : 16384;
        SyncFunc<HardEvent::MTE3_MTE2>();
        DataCopyPad(tmp, gs[off], DataCopyExtParams{1, n, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SyncFunc<HardEvent::MTE2_MTE3>();
        DataCopyPad(gd[off], tmp, DataCopyExtParams{1, n, 0, 0, 0});
    }
    SyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void FusedTrain::Zero(uint64_t dst, uint64_t bytes)
{
    GlobalTensor<uint8_t> gd;
    gd.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
    gd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint8_t> tmp{TPosition::VECOUT, 0, 16384};
    SyncFunc<HardEvent::MTE3_V>();
    Duplicate(tmp, uint8_t(0), 16384);
    SyncFunc<HardEvent::V_MTE3>();
    for (uint64_t off = uint64_t(VCore()) * 16384; off < bytes; off += uint64_t(VCores()) * 16384) {
        uint32_t n = bytes - off < 16384 ? bytes - off : 16384;
        DataCopyPad(gd[off], tmp, DataCopyExtParams{1, n, 0, 0, 0});
    }
    SyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void FusedTrain::RankFence(uint32_t phase)
{
    MegaMoeTrainTimerWaitScope wait(timer_, MegaMoeTrainTimer::AIV_SYNC_WAIT);
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    {
        for (uint32_t rank = VCore(); rank < a.world; rank += VCores()) {
            auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(rank, (uint64_t(phase) * a.world + a.rank) * 64));
            WriteGmByPassDCache(signal, int32_t(a.generation));
        }
        for (uint32_t rank = VCore(); rank < a.world; rank += VCores()) {
            auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, (uint64_t(phase) * a.world + rank) * 64));
            while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
            }
        }
    }
    SyncAll<true>();
}

__aicore__ inline void FusedTrain::LoadBF(LocalTensor<bfloat16_t> dst, uint64_t src, uint32_t count)
{
    GlobalTensor<bfloat16_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src));
    gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    SyncFunc<HardEvent::MTE3_MTE2>();
    DataCopyPad(dst, gm, DataCopyExtParams{1, count * 2, 0, 0, 0}, DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    SyncFunc<HardEvent::MTE2_V>();
}

__aicore__ inline void FusedTrain::LoadBFMatrix(LocalTensor<bfloat16_t> dst, uint64_t src, uint32_t rows,
                                                uint32_t columns, uint32_t width)
{
    GlobalTensor<bfloat16_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src));
    gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    SyncFunc<HardEvent::MTE3_MTE2>();
    DataCopyPad(dst, gm, DataCopyExtParams{uint16_t(rows), columns * 2, (width - columns) * 2, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    SyncFunc<HardEvent::MTE2_V>();
}

__aicore__ inline __gm__ int32_t* FusedTrain::SharedDyReady(uint32_t group) const
{
    const uint32_t groups = a.shared.m / MegaMoeImpl::kMxSharedBackwardRows;
    return reinterpret_cast<__gm__ int32_t*>(a.shared.waveFlags) +
           (2 * groups + group) * MegaMoeImpl::INT_CACHELINE;
}

__aicore__ inline void FusedTrain::PublishDy()
{
    if (!a.dispatchBf16) {
        const auto publish = [&](uint64_t source, uint64_t offset) __aicore__ {
            auto data = reinterpret_cast<uint64_t>(Peer(a.rank, offset));
            MegaMoeSharedBF16::QuantizeFeatures(source, {data, data + uint64_t(a.maxTokens) * a.hidden}, a.tokens,
                                                a.hidden, VCore(), VCores());
        };
        publish(a.x, peer.xq);
        if (a.shared.useRoutedQuantizedInput) {
            constexpr uint32_t groupRows = MegaMoeImpl::kMxSharedBackwardRows;
            // The host admits whole-row producer intervals in this path.
            const uint32_t rows = a.shared.m / VCores();
            const uint32_t begin = VCore() * rows, end = begin + rows;
            DataSyncBarrier<MemDsbT::DDR>();
            for (uint32_t g = begin / groupRows; g <= (end - 1) / groupRows; ++g)
                AscendC::AtomicAdd(SharedDyReady(g), 1);
        }
        if (a.replaySourceX) publish(a.replaySourceX, peer.replayX);
        return;
    }
    const uint64_t bytes = uint64_t(a.tokens) * a.hidden * sizeof(bfloat16_t);
    for (uint64_t off = uint64_t(VCore()) * 16384; off < bytes; off += uint64_t(VCores()) * 16384) {
        const uint32_t count = bytes - off < 16384 ? bytes - off : 16384;
        Copy(reinterpret_cast<uint64_t>(Peer(a.rank, peer.xq)) + off, a.x + off, count);
        if (a.replaySourceX) {
            Copy(reinterpret_cast<uint64_t>(Peer(a.rank, peer.replayX)) + off, a.replaySourceX + off, count);
        }
    }
}

// A canonical interval may straddle peers; every row is addressed by its source token.
template <bool WaitForCompletion>
__aicore__ inline void FusedTrain::FetchRows(LocalTensor<int32_t> records, uint32_t count, uint64_t peerOffset,
                                             uint64_t dst, uint32_t rowBytes, MegaMoeTransport::Stage stage)
{
    for (uint32_t first = 0; first < count;) {
        const uint32_t rank = records.GetValue(first * a.mapStride);
        uint32_t end = first + 1;
        while (end < count && uint32_t(records.GetValue(end * a.mapStride)) == rank) ++end;
        WaitReplaySource(rank);
        auto sourceRow = [&](uint32_t row)
                             __aicore__ -> uint32_t { return records.GetValue((first + row) * a.mapStride + 1); };
#ifdef DEEPEP_MEGAMOE_UDMA
        if ((a.udmaStages & stage) && rank != a.rank) {
            RetireDxPutForPeer(rank);
            LocalTensor<uint8_t> wqe{TPosition::VECIN, 67 * 1024, 16 * 64};
            MegaMoeUrma::GetIndexedRows<16, WaitForCompletion>(
                Addr(dst + uint64_t(first) * rowBytes), Peer(a.rank, peerOffset), end - first, rowBytes, rank,
                BackwardUdmaQueue(), reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr()), EVENT_ID3, sourceRow);
        } else
#endif
        {
            const uint64_t src = reinterpret_cast<uint64_t>(Peer(rank, peerOffset));
            // Adaptive HBM-budgeted FetchRows: below 160 MiB/rank dispatch footprint, AIC has spare HBM
            // bandwidth so 2 x 64 KiB ping-pong accelerates transport; above 160 MiB/rank, gentle 32 KiB
            // single-buffering avoids throttling 92-94% MFU concurrent AIC GEMMs.
            const bool aggressivePingPong =
                (uint64_t(Total()) * a.hidden <= 160ULL * 1024ULL * 1024ULL) && (rowBytes <= 64U * 1024U) && (rowBytes % 32 == 0);
            constexpr uint32_t gatherBytes = 32U * 1024U;
            if (aggressivePingPong) {
                constexpr uint32_t ppBytes = 64U * 1024U;
                GlobalTensor<uint8_t> input, output;
                input.SetGlobalBuffer(Addr(src));
                output.SetGlobalBuffer(Addr(dst));
                input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                MegaMoeImpl::SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID4>();
                MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID4>();
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                const uint32_t maxBatch = ppBytes / rowBytes;
                uint32_t slot = 0U;
                for (uint32_t row = first; row < end; slot ^= 1U) {
                    const auto ev = slot ? EVENT_ID5 : EVENT_ID4;
                    LocalTensor<uint8_t> packed{TPosition::VECIN, slot * ppBytes, ppBytes};
                    const uint32_t batch = end - row < maxBatch ? end - row : maxBatch;
                    WaitFlag<HardEvent::MTE3_MTE2>(ev);
                    for (uint32_t i = 0; i < batch; ++i) {
                        const uint64_t offset = uint64_t(sourceRow(row - first + i)) * rowBytes;
                        DataCopy(packed[i * rowBytes], input[offset], rowBytes);
                    }
                    SetFlag<HardEvent::MTE2_MTE3>(ev);
                    WaitFlag<HardEvent::MTE2_MTE3>(ev);
                    DataCopy(output[uint64_t(row) * rowBytes], packed, batch * rowBytes);
                    SetFlag<HardEvent::MTE3_MTE2>(ev);
                    row += batch;
                }
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID4>();
            } else if (rowBytes > gatherBytes || rowBytes % 32 != 0) {
                for (uint32_t row = first; row < end; ++row)
                    Copy(dst + uint64_t(row) * rowBytes, src + uint64_t(sourceRow(row - first)) * rowBytes, rowBytes);
            } else {
                GlobalTensor<uint8_t> input, output;
                input.SetGlobalBuffer(Addr(src));
                output.SetGlobalBuffer(Addr(dst));
                input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                LocalTensor<uint8_t> packed{TPosition::VECIN, 0, gatherBytes};
                MegaMoeImpl::SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID4>();
                MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID4>();
                for (uint32_t row = first; row < end;) {
                    const uint32_t batch = end - row < gatherBytes / rowBytes ? end - row : gatherBytes / rowBytes;
                    MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID4>();
                    for (uint32_t i = 0; i < batch; ++i) {
                        const uint64_t offset = uint64_t(sourceRow(row - first + i)) * rowBytes;
                        DataCopy(packed[i * rowBytes], input[offset], rowBytes);
                    }
                    MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_MTE3, EVENT_ID4>();
                    DataCopy(output[uint64_t(row) * rowBytes], packed, batch * rowBytes);
                    row += batch;
                }
                MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID4>();
            }
        }
        first = end;
    }
}

template <bool Prefetch>
__aicore__ inline void FusedTrain::ReplaySourceRows(uint32_t worker, uint32_t workers, uint32_t expert, bool wideRemote,
                                                   uint32_t visit, uint32_t* sendVisit, uint32_t* sendSeq, ReplayWindow* initial)
{
    constexpr uint32_t batchRows = kReplayBatchRows;
    constexpr uint32_t chunkBytes = 16 * 1024;
    GlobalTensor<int32_t> maps;
    maps.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps));
    maps.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<int32_t> records{TPosition::VECIN, 228 * 1024, batchRows * a.mapStride};
    const auto copyBatch = [&](uint32_t begin, uint32_t rows) __aicore__ {
        const DataCopyExtParams mapCopy{1, rows * a.mapStride * uint32_t(sizeof(int32_t)), 0, 0, 0};
        SyncFunc<HardEvent::S_MTE2>();
        DataCopyPad(records, maps[uint64_t(begin) * a.mapStride], mapCopy,
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SyncFunc<HardEvent::MTE2_S>();
        if (a.dispatchBf16) {
            FetchRows(records, rows, peer.replayX, a.replayRows + uint64_t(begin) * a.hidden * 2, a.hidden * 2,
                      MegaMoeTransport::BackwardRedispatch);
        } else {
            const uint64_t offset = uint64_t(begin) * a.hidden;
            // The matching scale pass on each peer/QP retires both GET streams.
            FetchRows<false>(records, rows, peer.replayX, a.xq + offset, a.hidden,
                             MegaMoeTransport::BackwardRedispatch);
            FetchRows(records, rows, peer.replayX + uint64_t(a.maxTokens) * a.hidden, a.sx + offset / 32, a.hidden / 32,
                      MegaMoeTransport::BackwardRedispatch);
        }
    };
    if (expert < a.experts) {
        const uint32_t base = Begin(expert);
        ForEachExpertPeerRange(expert, worker, workers, [&](uint32_t source, uint32_t first, uint32_t end) __aicore__ {
#ifdef DEEPEP_MEGAMOE_UDMA
            if (wideRemote && !a.dispatchBf16 && source != a.rank &&
                (a.udmaStages & MegaMoeTransport::BackwardRedispatch)) {
                if constexpr (Prefetch) {
                    if (initial->pending) {
                        initial->more = true;
                        return;
                    }
                } else if (initial && initial->source == source && initial->first == first) {
                    first = initial->end;
                }
                if (first < end) WaitReplaySource(source);
                // The owner already established one peer for [first,end). Keep that
                // peer's data and scale on one QP, with one local completion per window.
                const bool tuneWindow = MegaMoeTransport::UseW8A8SmallHiddenTuning(a.udmaStages);
                const uint32_t maxRows = (tuneWindow && !Prefetch) ? 256U : 128U;
                constexpr uint32_t submitRows = 32;
                const uint32_t mapCapacity = (32 * 1024) / (a.mapStride * sizeof(int32_t));
                const uint32_t window = mapCapacity < maxRows ? mapCapacity : maxRows;
                LocalTensor<int32_t> wideRecords{TPosition::VECIN, 32 * 1024, window * a.mapStride};
                LocalTensor<uint8_t> wqe{TPosition::VECIN, 67 * 1024, submitRows * 64};
                auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr());
                for (uint32_t row = first; row < end; row += window) {
                    const uint32_t count = end - row < window ? end - row : window;
                    MegaMoeTrainTimerPassiveScope submit(Prefetch ? timer_ : nullptr, MegaMoeTrainTimer::AIV_BW_DISPATCH,
                                                         expert, row, count, UINT32_MAX, 256, 256, 0, 0, 0x2050, source);
                    const uint64_t begin = uint64_t(base) + row;
                    SyncFunc<HardEvent::S_MTE2>();
                    DataCopyPad(wideRecords, maps[begin * a.mapStride],
                                DataCopyExtParams{1, count * a.mapStride * uint32_t(sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SyncFunc<HardEvent::MTE2_S>();
                    const auto sourceToken = [&](uint32_t i) __aicore__ -> uint32_t {
                        return wideRecords.GetValue(i * a.mapStride + 1);
                    };
                    const uint64_t offset = begin * a.hidden;
                    RetireDxPutForPeer(source);
                    if (tuneWindow) {
                        MegaMoeUrma::GetIndexedMxRows<!Prefetch>(Addr(a.xq + offset), Addr(a.sx + offset / 32),
                            Peer(a.rank, peer.replayX), Peer(a.rank, peer.replayX + uint64_t(a.maxTokens) * a.hidden),
                            count, a.hidden, source, BackwardUdmaQueue(), scratch, EVENT_ID3, sourceToken);
                    } else {
                        MegaMoeUrma::GetIndexedRows<submitRows, false>(Addr(a.xq + offset), Peer(a.rank, peer.replayX),
                            count, a.hidden, source, BackwardUdmaQueue(), scratch, EVENT_ID3, sourceToken);
                        MegaMoeUrma::GetIndexedRows<submitRows, !Prefetch>(Addr(a.sx + offset / 32),
                            Peer(a.rank, peer.replayX + uint64_t(a.maxTokens) * a.hidden), count, a.hidden / 32,
                            source, BackwardUdmaQueue(), scratch, EVENT_ID3, sourceToken);
                    }
                    if constexpr (Prefetch) {
                        initial->source = source;
                        initial->first = row;
                        initial->end = row + count;
                        initial->pending = true;
                        initial->more = initial->end < end;
                        if (sendVisit && *sendVisit < visit && OwnsDxCombine())
                            ++initial->deferredDxChecks;
                        return;
                    }
                    PublishReplayRows(expert, row, count);
                    if (sendVisit && *sendVisit < visit && OwnsDxCombine())
                        SendNextDx(*sendVisit, *sendSeq, false);
                }
                return;
            }
#endif
            // Local ranges already completed synchronously during the first pass.
            if (!Prefetch && initial && source == a.rank) return;
            for (uint32_t row = first; row < end; row += batchRows) {
                copyBatch(base + row, end - row < batchRows ? end - row : batchRows);
                if (sendVisit && *sendVisit < visit && OwnsDxCombine()) {
                    if (Prefetch && initial->pending)
                        ++initial->deferredDxChecks;
                    else
                        SendNextDx(*sendVisit, *sendSeq, false);
                }
            }
            if (UsesReplayRowReady(expert)) {
                SyncFunc<HardEvent::MTE3_S>();
                PublishReplayRows(expert, first, end - first);
            }
            if (a.dispatchBf16 && a.saveMode == kSaveNone) {
                SyncFunc<HardEvent::MTE3_MTE2>();
                QuantizeReplayRows(base + first, end - first);
            }
        });
    } else {
        // The same worker copies and feature-quantizes each whole-rank replay batch.
        const uint32_t rows = Total();
        for (uint32_t row = worker * batchRows; row < rows; row += workers * batchRows) {
            copyBatch(row, rows - row < batchRows ? rows - row : batchRows);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FusedTrain::QuantizeReplayRows(uint32_t first, uint32_t count)
{
    const uint64_t offset = uint64_t(first) * a.hidden;
    MegaMoeSharedBF16::QuantizeFeatures(a.replayRows + offset * sizeof(bfloat16_t),
                                        MegaMoeSharedBF16::Offset({a.xq, a.sx}, offset), count, a.hidden, 0, 1);
}

__aicore__ inline void FusedTrain::PrepareRawRows(uint32_t worker, uint32_t workers)
{
    if (a.replaySourceX) {
        MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_REDISPATCH_X);
        ReplaySourceRows(worker, workers, UINT32_MAX);
    }
    if (!a.replayRows || (a.saveMode != kSaveNone && a.dispatchBf16)) return;
    // Keep each copied row batch on its producer until H-axis quantization finishes.
    const uint32_t activeRows = Total();
    for (uint32_t first = worker * kReplayBatchRows; first < activeRows; first += workers * kReplayBatchRows) {
        const uint32_t remaining = activeRows - first;
        const uint32_t count = remaining < kReplayBatchRows ? remaining : kReplayBatchRows;
        QuantizeReplayRows(first, count);
    }
}

// FP32 source p uses bounded raw-bit windows. Keep the 128 KiB source
// budget of BF16 routing, reusing it for each 32768-element window. Route
// batches may contain arbitrary source indices: do not assume sorted maps.
// Large BF16 p tables reuse the same 128 KiB source UB in raw-bit windows.
// Preserve route order and maps; no arithmetic or new GM allocation is added.
__aicore__ inline void FusedTrain::Combine(bool backward)
{
    CombinePipelined(backward, VCore(), VCores());
    return;
    LocalTensor<bfloat16_t> bf{TPosition::VECIN, 0, 32768};
    LocalTensor<float> sum{TPosition::VECCALC, 65536, 16384};
    LocalTensor<float> fp{TPosition::VECCALC, 131072, 16384};
    const uint32_t tiles = (a.hidden + 16383) / 16384;
    for (uint64_t task = VCore(); task < uint64_t(a.tokens) * tiles; task += VCores()) {
        uint32_t token = task / tiles, col = (task % tiles) * 16384;
        uint32_t n = a.hidden - col < 16384 ? a.hidden - col : 16384;
        SyncFunc<HardEvent::MTE3_V>();
        Duplicate(sum, 0.0f, n);
        for (uint32_t slot = 0; slot < a.topk; ++slot) {
            uint64_t off = (uint64_t(token) * a.topk + slot) * a.hidden + col;
            LoadBF(bf, reinterpret_cast<uint64_t>(Peer(a.rank, peer.result + off * 2)), n);
            Cast(fp, bf, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, fp, n);
            SyncFunc<HardEvent::V_MTE2>();
        }
        PipeBarrier<PIPE_V>();
        Cast(bf, sum, RoundMode::CAST_RINT, n);
        SyncFunc<HardEvent::V_MTE3>();
        GlobalTensor<bfloat16_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.output) + uint64_t(token) * a.hidden + col);
        DataCopyPad(output, bf, DataCopyExtParams{1, n * 2, 0, 0, 0});
        SyncFunc<HardEvent::MTE3_V>();
    }
    if (backward) {
        for (uint32_t t = VCore(); t < a.tokens; t += VCores()) {
            Copy(a.dpOutput + uint64_t(t) * a.topk * WeightBytes(),
                 reinterpret_cast<uint64_t>(Peer(a.rank, peer.dp + uint64_t(t) * a.topk * WeightBytes())),
                 a.topk * WeightBytes());
        }
    }
}

// Ordinary W8A8 keeps the entire K reduction in L0C. A completed matrix is
// published once, instead of exporting FP32 partials and syncing every strip.
__aicore__ inline void FusedTrain::Backward()
{
    InitExpertOffsetCache();
    int64_t oriCtrl = 0;
    if constexpr (g_coreType == AIV) {
        oriCtrl = GetCtrlSpr<60, 60>();
        if (oriCtrl != 0) SetCtrlSpr<60, 60>(0);
    }
    BackwardPipeline();
    if constexpr (g_coreType == AIV) {
        if (oriCtrl != 0) {
            SyncFunc<HardEvent::V_S>();
            SetCtrlSpr<60, 60>(oriCtrl);
        }
    }
}
#include "stage/mega_moe_w8a8_unpermute_backward.hpp"
#include "stage/mega_moe_w8a8_vector_backward.hpp"
#include "stage/mega_moe_w8a8_requantize_backward.hpp"
#include "stage/mega_moe_w8a8_send_backward.hpp"
#include "stage/mega_moe_w8a8_schedule_backward.hpp"
}  // namespace MegaMoeTrainW8A8
