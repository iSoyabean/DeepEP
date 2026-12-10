// Copyright (c) 2026, DeepEP contributors.
// Bounded replica-weight service for the BF16 Wave forward.

#pragma once

#include <cstdint>
#include "mega_moe_bf16_wave_plan.hpp"
#include "mega_moe_peer_slots.hpp"

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGA_MOE_REPLICA_HOST_DEVICE __host_aicore__
#else
#define MEGA_MOE_REPLICA_HOST_DEVICE
#endif

#if defined(__NPU_DEVICE__)
#include "timer/ascend_timer_device.hpp"
#ifdef DEEPEP_MEGAMOE_UDMA
#include "shmem.h"
#include "mega_moe_utils.hpp"
#endif
#endif

namespace MegaMoeReplicaForward {

constexpr uint32_t kDescriptorWords = MegaMoeBalance::kForwardDescriptorWords;
constexpr uint32_t kReadyLineWords = MegaMoeBalance::kReadyLineInts;
constexpr uint32_t kCopyElements = MegaMoeBalance::kCopyElements;  // One bounded 8 KiB BF16 transfer.

// The existing AIV1 Dispatch, Combine, index and TopK-weight scratch remain
// live. Reserve our copy buffer after all of them, below the metadata region.
MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t CopyUbBase(uint32_t hidden)
{
    return 8ULL * ((hidden + 31U) / 32U * 32U) + MegaMoeBF16Impl::Wave::kWeightUbBytes;
}

MEGA_MOE_REPLICA_HOST_DEVICE constexpr bool ScratchFits(uint32_t hidden, uint32_t world, uint32_t experts)
{
    return MegaMoeBF16Impl::Wave::ScratchFits(hidden, world, experts) &&
           CopyUbBase(hidden) + kCopyElements * sizeof(uint16_t) <=
           MegaMoeBF16Impl::Wave::MetadataUbBase(world, experts);
}

// Shared with the CPU protocol test. Each worker owns disjoint strided
// chunks, and advancing is independent of Dispatch/Combine ring credits.
constexpr uint32_t kStripeColumns = 256;

struct CopyCursor {
    uint32_t physical, firstExpert, worker, workers, matrix, hidden, ffn;
    uint32_t ordinal = 0, stripe = 0;
    uint64_t chunk;

    MEGA_MOE_REPLICA_HOST_DEVICE constexpr CopyCursor(uint32_t slots, uint32_t first, uint32_t workerIndex,
                                                       uint32_t workerCount, uint32_t h, uint32_t f, uint32_t projection)
        : physical(slots), firstExpert(slots ? first % slots : 0U), worker(workerIndex), workers(workerCount),
          matrix(projection), hidden(h), ffn(f), chunk(workerIndex) {}
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr bool Pending() const { return ordinal < physical; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Slot() const { return (firstExpert + ordinal) % physical; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Columns() const { return matrix ? hidden : ffn; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Depth() const { return matrix ? ffn : hidden; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Width() const {
        const uint32_t left = Columns() - stripe * kStripeColumns;
        return left < kStripeColumns ? left : kStripeColumns;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t Plane() const { return uint64_t(hidden) * ffn; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t HalfElements() const { return uint64_t(Width()) * Depth(); }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t HalfChunks() const {
        return (HalfElements() + kCopyElements - 1) / kCopyElements;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Count() const {
        if (chunk >= HalfChunks() * (matrix ? 1U : 2U)) return 0;
        const uint64_t left = HalfElements() - (chunk % HalfChunks()) * kCopyElements;
        return left < kCopyElements ? static_cast<uint32_t>(left) : kCopyElements;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t Offset() const {
        return (chunk / HalfChunks()) * Plane() + uint64_t(stripe) * kStripeColumns * Depth()
               + (chunk % HalfChunks()) * kCopyElements;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr void AdvanceChunk() { chunk += workers; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr void AdvanceMatrix() { ++ordinal; stripe = 0; chunk = worker; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr void AdvanceStripe() {
        ++stripe;
        chunk = worker;
        if (stripe * kStripeColumns >= Columns()) AdvanceMatrix();
    }
};

struct WeightGetSlice {
    uint32_t offset, bytes;
};

MEGA_MOE_REPLICA_HOST_DEVICE constexpr WeightGetSlice SplitWeightGet(
    uint32_t bytes, uint32_t worker, uint32_t workers)
{
    const uint32_t blocks = bytes / 32U;
    const uint32_t count = blocks / workers, extra = blocks % workers;
    return {(worker * count + (worker < extra ? worker : extra)) * 32U,
            (count + (worker < extra ? 1U : 0U)) * 32U};
}

#if defined(__NPU_DEVICE__)

// BalancePlan owns the descriptor ABI. All descriptor words are immutable for a
// forward: base offset, W1 offset, W2 offset, physical-map pointer, ready
// pointer, home experts, physical experts, AIV1 workers. Offsets are bytes;
// W1/W2 offsets are relative to the appended balance region at base offset.
struct Descriptor {
    uint64_t inboxReadyOffset = 0, baseOffset = 0, weightOffset[2] = {0, 0};
    __gm__ int32_t* map = nullptr;
    __gm__ int32_t* ready = nullptr;
    __gm__ uint64_t* peerHomeWeights = nullptr;
    uint32_t home = 0, physical = 0, workers = 0;

    __aicore__ inline explicit Descriptor(GM_ADDR address)
    {
        if (address == nullptr) return;
        auto* words = reinterpret_cast<__gm__ uint64_t*>(address);
        baseOffset = words[MegaMoeBalance::kBaseOffset];
        inboxReadyOffset = words[MegaMoeBalance::kInboxReadyOffset];
        weightOffset[0] = words[MegaMoeBalance::kWeight1Offset];
        weightOffset[1] = words[MegaMoeBalance::kWeight2Offset];
        map = reinterpret_cast<__gm__ int32_t*>(words[MegaMoeBalance::kPhysicalMap]);
        ready = reinterpret_cast<__gm__ int32_t*>(words[MegaMoeBalance::kReady]);
        peerHomeWeights = reinterpret_cast<__gm__ uint64_t*>(words[MegaMoeBalance::kPeerHomeWeights]);
        home = static_cast<uint32_t>(words[MegaMoeBalance::kHomeExperts]);
        physical = static_cast<uint32_t>(words[MegaMoeBalance::kPhysicalExperts]);
        workers = static_cast<uint32_t>(words[MegaMoeBalance::kAicWorkers]);
    }

    __aicore__ inline __gm__ int32_t* InboxReady(GM_ADDR window, uint32_t matrix, uint32_t replica, uint32_t worker) const
    {
        return reinterpret_cast<__gm__ int32_t*>(window + baseOffset + inboxReadyOffset) +
               ((uint64_t(matrix) * (physical - home) + replica) * workers + worker) * kReadyLineWords;
    }

    __aicore__ inline __gm__ int32_t* Ready(uint32_t matrix, uint32_t slot, uint32_t worker) const
    {
        return ready + ((uint64_t(matrix) * physical + slot) * workers + worker) * kReadyLineWords;
    }
};

__aicore__ inline bool IsReplica(GM_ADDR address, uint32_t slot)
{
    if (address == nullptr) return false;
    auto* words = reinterpret_cast<__gm__ uint64_t*>(address);
    return slot >= words[MegaMoeBalance::kHomeExperts];
}

__aicore__ inline void WaitWeight(GM_ADDR address, uint32_t matrix, uint32_t slot, uint32_t stripe)
{
    if (address == nullptr) return;
    const Descriptor descriptor(address);
    if (slot < descriptor.home) return;  // The caller materialized home weights before launch.
    for (uint32_t worker = 0; worker < descriptor.workers; ++worker) {
        while (AscendC::ReadGmByPassDCache(descriptor.Ready(matrix, slot, worker)) < static_cast<int32_t>(stripe + 1)) {
        }
    }
    AscendC::SyncFunc<AscendC::HardEvent::S_MTE2>();
}

// AIV1 writes directly from canonical owner weights to a symmetric inbox at
// each participating destination. Its local copy service retains per-call
// weights for reverse-order backward. The grad planes are idle until backward.
class OwnerPush {
public:
    __aicore__ inline OwnerPush(GM_ADDR address, GM_ADDR localWindow, uint32_t rank, uint32_t world, uint32_t worker,
                                uint32_t hidden, uint32_t ffn, uint64_t w1, uint64_t w2,
                                MegaMoeTrainTimerDevice* timer)
        : desc_(address), worker_(worker), hidden_(hidden), ffn_(ffn), timer_(timer)
    {
        weights_[0] = w1;
        weights_[1] = w2;
        if (!desc_.inboxReadyOffset) return;
        const MegaMoeBalance::WindowLayout layout(world, hidden, ffn, desc_.home, desc_.physical - desc_.home);
        targets_.Init(localWindow + desc_.baseOffset, layout, worker);
        for (uint32_t peer = 0; peer < world; ++peer) {
            for (uint32_t slot = desc_.home; slot < desc_.physical; ++slot) {
                const int32_t id = AscendC::ReadGmByPassDCache(desc_.map + peer * desc_.physical + slot);
                if (id < static_cast<int32_t>(rank * desc_.home) ||
                    id >= static_cast<int32_t>((rank + 1) * desc_.home)) continue;
                targets_.Set(count_++, (peer << 16) | ((slot - desc_.home) << 8) | (id - rank * desc_.home));
            }
        }
    }

    __aicore__ inline bool Pending() const { return count_ && matrix_ < 2; }

    __aicore__ inline bool Step(GM_ADDR const* windows)
    {
        if (!Pending()) return false;
        const uint32_t target = targets_.Get(index_);
        const uint32_t peer = target >> 16, slot = (target >> 8) & 255U, expert = target & 255U;
        CopyCursor cursor(1, 0, worker_, desc_.workers, hidden_, ffn_, matrix_);
        cursor.stripe = stripe_;
        const uint64_t elements = cursor.Plane() * (matrix_ ? 1U : 2U);
        const uint32_t column = stripe_ * kStripeColumns;
        MegaMoeTrainTimerPassiveScope capture(timer_, matrix_ ? MegaMoeTrainTimer::AIV_OWNER_W2_PUSH :
            MegaMoeTrainTimer::AIV_OWNER_W1_PUSH, desc_.home + slot, 0, 1, column, 1, kStripeColumns,
            cursor.Depth(), cursor.Width(), 0, peer);
        AscendC::GlobalTensor<bfloat16_t> input, output;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weights_[matrix_]) + uint64_t(expert) * elements);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(windows[peer] + desc_.baseOffset +
                               desc_.weightOffset[matrix_]) + uint64_t(slot) * elements);
        input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::LocalTensor<bfloat16_t> scratch{
            AscendC::TPosition::VECIN, static_cast<uint32_t>(CopyUbBase(hidden_)), kCopyElements};
        while (cursor.Count()) {
            AscendC::DataCopy(scratch, input[cursor.Offset()], cursor.Count());
            AscendC::SyncFunc<AscendC::HardEvent::MTE2_MTE3>();
            AscendC::DataCopy(output[cursor.Offset()], scratch, cursor.Count());
            AscendC::SyncFunc<AscendC::HardEvent::MTE3_MTE2>();
            cursor.AdvanceChunk();
        }
        AscendC::SyncFunc<AscendC::HardEvent::MTE3_S>();
        AscendC::WriteGmByPassDCache(desc_.InboxReady(windows[peer], matrix_, slot, worker_), int32_t(stripe_ + 1));
        // First Gate+Up stripe at every destination before the second stripe;
        // W2 is not on the first replica Gate/Up dependency chain.
        if (++index_ == count_) {
            index_ = 0;
            if (++stripe_ * kStripeColumns >= cursor.Columns()) {
                ++matrix_;
                stripe_ = 0;
            }
        }
        return true;
    }
private:
    Descriptor desc_;
    uint32_t worker_, hidden_, ffn_;
    MegaMoeTrainTimerDevice* timer_;
    uint64_t weights_[2];
    // The owner-push path is selected by the online MoonEP planner.
    MegaMoeBalance::PeerSlots targets_;
    uint32_t count_ = 0, index_ = 0, stripe_ = 0, matrix_ = 0;
};

// Every AIV1 worker has its own cursor and 64-byte completion line. No service
// step waits for another core, an AIC, or an activation/slot credit. This is
// essential when the first rotated Wave is a replica or the X ring is full.
// AIV1 services W1, AIV0 services W2. Each producer line is a monotonic
// stripe watermark. W1 publishes a stripe only after both Gate and Up retire.
class CopyService {
public:
    __aicore__ inline CopyService(GM_ADDR address, uint32_t rank, uint32_t hidden, uint32_t ffn,
                                  uint32_t worker, uint32_t firstExpert, uint32_t matrix, MegaMoeTrainTimerDevice* timer)
        : descriptor_(address), rank_(rank), hidden_(hidden), worker_(worker), timer_(timer),
          cursor_(descriptor_.physical, firstExpert, worker, descriptor_.workers, hidden, ffn, matrix)
    {
    }

    __aicore__ inline bool Pending() const
    {
        return descriptor_.ready != nullptr && cursor_.Pending();
    }

    __aicore__ inline bool Step(GM_ADDR const* peerWindows, GM_ADDR weight1, GM_ADDR weight2,
                                uint32_t replicaWeightOffset = 0U)
    {
        if (!Pending()) return false;
        const uint32_t matrix = cursor_.matrix;
        const uint32_t slot = cursor_.Slot();
        if (slot < descriptor_.home) {
            cursor_.AdvanceMatrix();
            return true;
        }
        const int32_t logical = AscendC::ReadGmByPassDCache(
            descriptor_.map + uint64_t(rank_) * descriptor_.physical + slot);
        if (logical < 0) {
            cursor_.AdvanceMatrix();
            return true;
        }
        const uint64_t elements = cursor_.Plane() * (matrix ? 1U : 2U);
        const bool pushed = descriptor_.inboxReadyOffset != 0;
        if (pushed && AscendC::ReadGmByPassDCache(descriptor_.InboxReady(
                peerWindows[rank_], matrix, slot - descriptor_.home, worker_)) < static_cast<int32_t>(cursor_.stripe + 1)) {
            return false;  // The caller can dispatch, push or release credits meanwhile.
        }
        const auto stage = matrix ? MegaMoeTrainTimer::AIV_W2_STRIPE_READY : MegaMoeTrainTimer::AIV_W1_STRIPE_READY;
        const uint32_t stripeStart = cursor_.stripe * kStripeColumns;
        if (timer_ != nullptr && timer_->Enabled() && cursor_.chunk == worker_) {
            timer_->SetSlice(slot, 0, 1);
            timer_->SetTaskShape(1, kStripeColumns, 0, cursor_.Depth(), cursor_.Width());
            timer_->SetTaskContext(-1, 0);
            stripeTimer_ = timer_->BeginPassiveInterval(stage, stripeStart, kStripeColumns);
        }
        if (cursor_.Count() != 0U) {
            const uint32_t count = cursor_.Count();
            const uint32_t source = static_cast<uint32_t>(logical) / descriptor_.home;
            const uint32_t expert = static_cast<uint32_t>(logical) % descriptor_.home;
            AscendC::GlobalTensor<bfloat16_t> input, output;
            GM_ADDR sourceBase =
                (!pushed && descriptor_.peerHomeWeights != nullptr)
                    ? reinterpret_cast<GM_ADDR>(AscendC::ReadGmByPassDCache(
                          descriptor_.peerHomeWeights + static_cast<uint64_t>(matrix) * MegaMoeBalance::kMaxWorld + source))
                    : (peerWindows[pushed ? rank_ : source] + descriptor_.baseOffset + descriptor_.weightOffset[matrix]);
            input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sourceBase) +
                                  uint64_t(pushed ? slot - descriptor_.home : expert) * elements + cursor_.Offset());
            output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(matrix == 0U ? weight1 : weight2) +
                                   uint64_t(slot - replicaWeightOffset) * elements + cursor_.Offset());
            input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::LocalTensor<bfloat16_t> scratch{
                AscendC::TPosition::VECIN, static_cast<uint32_t>(CopyUbBase(hidden_)), kCopyElements};
            const auto copyStage = matrix ? MegaMoeTrainTimer::AIV_W2_FIRST_STRIPE_COPY
                                          : MegaMoeTrainTimer::AIV_W1_FIRST_STRIPE_COPY;
            // Record exact DMA intervals for the first stripe; later stripes
            // retain their first-copy-to-ready envelope and task coordinates.
            MegaMoeTrainTimerPassiveScope copy(timer_, copyStage, slot, 0, cursor_.stripe == 0 ? count : 0U,
                                               stripeStart, 1, kStripeColumns, cursor_.Depth(), cursor_.Width(), 0, source);
            AscendC::DataCopy(scratch, input, count);
            AscendC::SyncFunc<AscendC::HardEvent::MTE2_MTE3>();
            AscendC::DataCopy(output, scratch, count);
            // Publish only after the actual destination writes have retired.
            AscendC::SyncFunc<AscendC::HardEvent::MTE3_S>();
            cursor_.AdvanceChunk();
        }
        if (cursor_.Count() == 0U) {
            // Include workers with no chunks: every consumer waits for exactly
            // descriptor.workers producer lines, with no collective barrier.
            AscendC::WriteGmByPassDCache(descriptor_.Ready(matrix, slot, worker_), static_cast<int32_t>(cursor_.stripe + 1));
            if (timer_ != nullptr && stripeTimer_ >= 0) {
                timer_->EndPassiveInterval(stage, stripeTimer_);
                stripeTimer_ = -1;
            }
            cursor_.AdvanceStripe();
        }
        return true;
    }

private:
    Descriptor descriptor_;
    uint32_t rank_, hidden_, worker_;
    MegaMoeTrainTimerDevice* timer_;
    CopyCursor cursor_;
    int stripeTimer_ = -1;
};

#ifdef DEEPEP_MEGAMOE_UDMA
// One stripe of one projection and replica per worker is outstanding. The
// token QP may make progress between submission and retirement of the weight QP.
class AsyncGetService {
public:
    __aicore__ inline AsyncGetService(GM_ADDR address, uint32_t rank, uint32_t hidden, uint32_t ffn,
                                      uint32_t block, uint32_t blocks, uint32_t workers, uint32_t firstExpert,
                                      uint32_t offset, MegaMoeTrainTimerDevice* timer)
        : desc_(address), rank_(rank), block_(block), qp_(blocks + block), workers_(workers),
          offset_(offset), timer_(timer),
          w1_(desc_.physical, firstExpert, block, workers, hidden, ffn, 0),
          w2_(desc_.physical, firstExpert, block, workers, hidden, ffn, 1)
    {}

    __aicore__ inline bool Pending() const
    {
        return block_ < workers_ && (w1_.Pending() || w2_.Pending());
    }

    __aicore__ inline bool Step(GM_ADDR localWindow, GM_ADDR weight1, GM_ADDR weight2)
    {
        if (!Pending()) return false;
        auto& cursor = w1_.Pending() ? w1_ : w2_;
        if (inFlight_) {
            retireReplica(cursor);
            return true;
        }
        const auto slot = cursor.Slot();
        if (slot < desc_.home) {
            cursor.AdvanceMatrix();
            return true;
        }
        const auto expert = AscendC::ReadGmByPassDCache(desc_.map + uint64_t(rank_) * desc_.physical + slot);
        if (expert < 0) {
            cursor.AdvanceMatrix();
            return true;
        }
        peer_ = uint32_t(expert) / desc_.home;
        timerStage_ = cursor.matrix ? MegaMoeTrainTimer::AIV_W2_STRIPE_READY : MegaMoeTrainTimer::AIV_W1_STRIPE_READY;
        if (timer_ != nullptr && timer_->Enabled()) {
            timer_->SetSlice(slot, 0, 1);
            timer_->SetTaskShape(1, kStripeColumns, 0, cursor.Depth(), cursor.Width());
            timer_->SetTaskContext(-1, 0);
            timerIndex_ = timer_->BeginPassiveInterval(timerStage_, cursor.stripe * kStripeColumns, kStripeColumns);
        }
        SubmitForwardReplicaGet(cursor, uint32_t(expert) % desc_.home, localWindow,
                                cursor.matrix ? weight2 : weight1);
        inFlight_ = true;
        return true;
    }

private:
    __aicore__ inline void SubmitForwardReplicaGet(const CopyCursor& cursor, uint32_t expert, GM_ADDR localWindow,
                                                  GM_ADDR weights)
    {
        constexpr uint32_t elementBytes = sizeof(bfloat16_t);
        const uint64_t plane = cursor.Plane() * elementBytes;
        const uint64_t expertBytes = plane * (cursor.matrix ? 1U : 2U);
        const uint64_t stripeOffset = uint64_t(cursor.stripe) * kStripeColumns * cursor.Depth() * elementBytes;
        auto* src = localWindow + desc_.baseOffset + desc_.weightOffset[cursor.matrix] + expert * expertBytes;
        auto* dst = weights + uint64_t(cursor.Slot() - offset_) * expertBytes;
        const auto part = SplitWeightGet(cursor.Width() * cursor.Depth() * elementBytes, block_, workers_);
        for (uint32_t half = 0; half < (cursor.matrix ? 1U : 2U); ++half) {
            const uint64_t begin = half * plane + stripeOffset + part.offset;
            if (part.bytes == 0U) continue;
            if (peer_ == rank_) {
                AscendC::LocalTensor<uint8_t> scratch{AscendC::TPosition::VECIN,
                    static_cast<uint32_t>(CopyUbBase(cursor.hidden)), kCopyElements * elementBytes};
                MegaMoeImpl::CopyContiguous(dst + begin, src + begin, part.bytes, 0, 1, scratch);
            } else {
                aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(dst + begin, src + begin, nullptr, part.bytes, peer_, qp_);
            }
        }
    }

    __aicore__ inline void PublishForwardReplicaGet(const CopyCursor& cursor)
    {
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        for (uint32_t line = block_; line < desc_.workers; line += workers_)
            AscendC::WriteGmByPassDCache(desc_.Ready(cursor.matrix, cursor.Slot(), line),
                                          static_cast<int32_t>(cursor.stripe + 1));
    }

    __aicore__ inline void retireReplica(CopyCursor& cursor)
    {
        if (peer_ != rank_) aclshmemx_udma_qp_quiet(peer_, qp_);
        PublishForwardReplicaGet(cursor);
        if (timer_ != nullptr && timerIndex_ >= 0) timer_->EndPassiveInterval(timerStage_, timerIndex_);
        timerIndex_ = -1;
        cursor.AdvanceStripe();
        inFlight_ = false;
    }

    Descriptor desc_;
    uint32_t rank_, block_, qp_, workers_, offset_, peer_ = 0;
    MegaMoeTrainTimerDevice* timer_;
    CopyCursor w1_, w2_;
    bool inFlight_ = false;
    int timerIndex_ = -1;
    MegaMoeTrainTimer::DynamicTimingType timerStage_ = MegaMoeTrainTimer::AIV_W1_STRIPE_READY;
};
#endif

#endif  // __NPU_DEVICE__

}  // namespace MegaMoeReplicaForward

#undef MEGA_MOE_REPLICA_HOST_DEVICE
