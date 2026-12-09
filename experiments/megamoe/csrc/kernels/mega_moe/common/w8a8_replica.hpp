// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "mega_moe_peer_slots.hpp"
#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "shmem.h"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

// Each AIV owns disjoint DMA chunks and one monotonic cache line per
// (projection, replica). A Cube can use a completed stripe immediately.
struct MxReplica {
    ReplicaDescriptor desc;
    MegaMoeTrainTimerDevice* timer = nullptr;
    uint32_t weightSlotBase = 0;

    __aicore__ inline void Bind(const ReplicaDescriptor& descriptor) { desc = descriptor; }

    __aicore__ inline uint32_t WeightSlot(uint32_t physicalSlot) const
    {
        return physicalSlot >= weightSlotBase ? physicalSlot - weightSlotBase : physicalSlot;
    }

    __aicore__ inline bool UsesSymmetricWeights() const { return desc[kSymW1] != 0; }

    struct Source {
        GM_ADDR data;
        GM_ADDR scale;
    };

    // GET receives the local symmetric address; MTE uses the translated peer address.
    __aicore__ inline Source WeightSource(GM_ADDR window, uint32_t matrix, uint32_t expert,
                                          uint64_t plane, int32_t peer = -1) const
    {
        const auto slot = uint64_t(expert % desc[kHomeExperts]);
        if (UsesSymmetricWeights()) {
            auto* data = reinterpret_cast<GM_ADDR>(desc[matrix ? kSymW2 : kSymW1]) + slot * plane;
            auto* scale = reinterpret_cast<GM_ADDR>(desc[matrix ? kSymS2 : kSymS1]) + slot * (plane / 32);
            if (peer >= 0) {
                data = reinterpret_cast<GM_ADDR>(aclshmem_ptr(data, peer));
                scale = reinterpret_cast<GM_ADDR>(aclshmem_ptr(scale, peer));
            }
            return {data, scale};
        }
        auto* data = window + desc[kBaseOffset] + desc[matrix ? kWeight2Offset : kWeight1Offset] + slot * 2 * plane;
        return {data, data + plane};
    }

    __aicore__ inline void ResetReady(uint32_t worker) const
    {
        if (!desc) return;
        for (uint32_t slot = desc[kHomeExperts]; slot < desc[kPhysicalExperts]; ++slot) {
            WriteGmByPassDCache(Line(0, slot, worker), int32_t{0});
            WriteGmByPassDCache(Line(1, slot, worker), int32_t{0});
        }
    }
    __aicore__ inline __gm__ int32_t* Line(uint32_t matrix, uint32_t slot, uint32_t worker) const
    {
        return reinterpret_cast<__gm__ int32_t*>(desc[kReady]) +
               ((matrix * desc[kPhysicalExperts] + slot) * desc[kAicWorkers] + worker) * kReadyLineInts;
    }
    __aicore__ inline bool IsReplicaSlot(uint32_t slot) const
    {
        return desc && slot >= desc[kHomeExperts];
    }
    __aicore__ inline uint32_t Wait(uint32_t matrix, uint32_t slot, uint32_t stripes) const
    {
        if (!IsReplicaSlot(slot)) return UINT32_MAX;
        uint32_t prefix = UINT32_MAX;
        for (uint32_t w = 0; w < desc[kAicWorkers]; ++w) {
            int32_t ready;
            do {
                ready = ReadGmByPassDCache(Line(matrix, slot, w));
            } while (ready < int32_t(stripes));
            if (uint32_t(ready) < prefix) prefix = uint32_t(ready);
        }
        DataSyncBarrier<MemDsbT::ALL>();
        return prefix;
    }
    __aicore__ inline void Move(GM_ADDR dst, GM_ADDR src, uint32_t bytes, uint32_t ub,
                                uint32_t worker, uint32_t workers, bool localSource = false,
                                uint32_t scratchBytes = 1024) const
    {
        // Keep every worker active on the short scale planes. The caller owns
        // at least scratchBytes of UB until both DMA pipes retire this stripe.
        const uint32_t perWorker = ((bytes + workers * 32 - 1) / (workers * 32)) * 32;
        const uint32_t chunk = perWorker < scratchBytes ? perWorker : scratchBytes;
        LocalTensor<uint8_t> tmp(TPosition::VECCALC, ub, chunk);
        GlobalTensor<uint8_t> input, output;
        input.SetGlobalBuffer(src);
        output.SetGlobalBuffer(dst);
        input.SetL2CacheHint(localSource ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                       : AscendC::CacheMode::CACHE_MODE_DISABLE);
        output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        for (uint32_t i = worker * chunk; i < bytes; i += workers * chunk) {
            const uint32_t count = bytes - i < chunk ? bytes - i : chunk;
            DataCopyExtParams cp{1, count, 0, 0, 0};
            DataCopyPad(tmp, input[i], cp, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(output[i], tmp, cp);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    // Negative W1 encodes an inbox descriptor. During forward the replica's
    // symmetric BF16 partial plane is idle. The MX bytes, E8M0 scales and a
    // cache line per producer fit in that plane; backward uses separate weights.
    __aicore__ inline bool OwnerPush() const { return desc && desc[kWeight1Offset] < 0; }

    __aicore__ inline GM_ADDR Inbox(GM_ADDR window, uint32_t matrix, uint32_t replica, uint64_t plane) const
    {
        const uint64_t offset = matrix ? desc[kWeight2Offset] : -desc[kWeight1Offset];
        return window + desc[kBaseOffset] + offset + uint64_t(replica) * 2 * plane;
    }

    __aicore__ inline __gm__ int32_t* InboxLine(GM_ADDR inbox, uint64_t plane, uint32_t worker) const
    {
        return reinterpret_cast<__gm__ int32_t*>(inbox + plane + plane / 32) + worker * kReadyLineInts;
    }

    __aicore__ inline void ResetInbox(GM_ADDR window, uint32_t h, uint32_t f) const
    {
        const uint32_t worker = GetBlockIdx() / 2;
        for (uint32_t m = 0; m < 2; ++m) {
            const uint64_t plane = uint64_t(h) * f * (m ? 1 : 2);
            for (uint32_t s = 0; s < desc[kPhysicalExperts] - desc[kHomeExperts]; ++s)
                WriteGmByPassDCache(InboxLine(Inbox(window, m, s, plane), plane, worker), int32_t(0));
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    __aicore__ inline void Push(GM_ADDR const* windows, uint32_t rank, uint32_t world,
                                uint32_t h, uint32_t f, GM_ADDR w1, GM_ADDR s1, GM_ADDR w2,
                                GM_ADDR s2, uint32_t ub) const
    {
        const uint32_t home = desc[kHomeExperts], slots = desc[kPhysicalExperts];
        const uint32_t worker = GetBlockIdx() / 2, workers = GetBlockNum();
        const auto map = reinterpret_cast<__gm__ int32_t*>(desc[kPhysicalMap]);
        PeerSlots targets;
        targets.Init(windows[rank] + desc[kBaseOffset], WindowLayout(world, h, f, home, slots - home), worker);
        uint32_t count = 0;
        for (uint32_t peer = 0; peer < world; ++peer) {
            for (uint32_t r = 0; r < slots - home; ++r) {
                const int32_t local = ReadGmByPassDCache(map + peer * slots + home + r) - int32_t(rank * home);
                if (local >= 0 && uint32_t(local) < home)
                    targets.Set(count++, (peer << 16) | (r << 8) | uint32_t(local));
            }
        }
        if (!count) return;
        PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0; m < 2; ++m) {
            const uint32_t rows = m ? h : f, depth = m ? f : h, halves = m ? 1 : 2;
            const uint64_t plane = uint64_t(rows) * depth * halves;
            for (uint32_t row = 0; row < rows; row += 256) {
                for (uint32_t i = 0; i < count; ++i) {
                    const auto dst = targets.Get(i);
                    const uint32_t peer = dst >> 16, r = (dst >> 8) & 255, expert = dst & 255;
                    MegaMoeTrainTimerPassiveScope transfer(timer, m ? MegaMoeTrainTimer::AIV_OWNER_W2_PUSH
                                                                    : MegaMoeTrainTimer::AIV_OWNER_W1_PUSH,
                                                            home + r, row, 256, 0, 256, 256, depth, depth, 0, peer);
                    const auto inbox = Inbox(windows[peer], m, r, plane);
                    for (uint32_t half = 0; half < halves; ++half) {
                        const uint64_t off = uint64_t(half * rows + row) * depth;
                        const uint64_t src = uint64_t(expert) * plane + off;
                        // These planes were copied from the quantizer into local tensors
                        // on this stream. Observe any local producer cache lines.
                        Move(inbox + off, (m ? w2 : w1) + src, 256 * depth, ub, worker, workers, true);
                        Move(inbox + plane + off / 32, (m ? s2 : s1) + src / 32, 8 * depth, ub, worker, workers, true);
                    }
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    DataSyncBarrier<MemDsbT::ALL>();
                    WriteGmByPassDCache(InboxLine(inbox, plane, worker), int32_t(row / 256 + 1));
                }
            }
        }
    }

    __aicore__ inline __gm__ uint64_t* ResidentLine(__gm__ uint64_t* cache, uint32_t matrix,
                                                       uint32_t replicaSlot, uint32_t replicas,
                                                       uint32_t worker, uint32_t workers) const
    {
        return cache + ((matrix * replicas + replicaSlot) * workers + worker) * kReplicaCacheLineWords;
    }

    __aicore__ inline uint64_t SourceEpoch(GM_ADDR ownerWindow, uint64_t base) const
    {
        auto* address = reinterpret_cast<__gm__ uint64_t*>(ownerWindow + base + desc[kPublicationOffset]);
        return ReadGmByPassDCache(address);
    }

    __aicore__ inline uint64_t ResidentKey(uint32_t expert, bool backward, uint32_t transferBytes) const
    {
        return (uint64_t(expert) << 32) | (uint64_t(backward) << 31) | transferBytes;
    }

    __aicore__ inline bool ResidentMatches(__gm__ uint64_t* line, uint64_t epoch, uint64_t key) const
    {
        return epoch && ReadGmByPassDCache(line) == epoch && ReadGmByPassDCache(line + 1) == key;
    }

    // The producer may advance past all staging waves when its active slots are resident.
    // Validate every slot before publishing anything to the fresh per-call ready plane.
    __aicore__ inline bool TryPublishForwardReady(GM_ADDR const* windows, uint64_t base, uint32_t rank,
                                                    uint32_t matrix, uint32_t rows, uint32_t transferBytes) const
    {
        auto* cache = reinterpret_cast<__gm__ uint64_t*>(desc[kReplicaCache]);
        if (!cache) return false;
        const uint32_t home = desc[kHomeExperts], slots = desc[kPhysicalExperts];
        const uint32_t worker = GetBlockIdx() / 2, workers = GetBlockNum();
        auto* map = reinterpret_cast<__gm__ int32_t*>(desc[kPhysicalMap]) + rank * slots;
        uint32_t firstActiveSlot = slots;
        for (uint32_t slot = home; slot < slots; ++slot) {
            const int expert = ReadGmByPassDCache(map + slot);
            if (expert < 0) continue;
            if (firstActiveSlot == slots) firstActiveSlot = slot;
            auto* line = ResidentLine(cache, matrix, slot - home, slots - home, worker, workers);
            const uint64_t epoch = SourceEpoch(windows[expert / home], base);
            if (!ResidentMatches(line, epoch, ResidentKey(expert, false, transferBytes)) ||
                ReadGmByPassDCache(line + 2) != rows) {
                return false;
            }
        }
        if (firstActiveSlot == slots) return true;
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::ALL>();
        for (uint32_t slot = firstActiveSlot; slot < slots; ++slot) {
            if (ReadGmByPassDCache(map + slot) >= 0) {
                WriteGmByPassDCache(Line(matrix, slot, worker), int32_t(rows / 256));
            }
        }
        return true;
    }

    __aicore__ inline void Pull(GM_ADDR const* windows, uint64_t base, uint32_t rank, uint32_t h, uint32_t f,
                                GM_ADDR w1, GM_ADDR s1, GM_ADDR w2, GM_ADDR s2, uint32_t ub, bool backward, uint32_t projection = 2,
                                uint32_t scratchBytes = 1024, uint32_t firstRow = 0,
                                uint32_t limitRow = UINT32_MAX) const
    {
        if (!desc) return;
        PipeBarrier<PIPE_ALL>();
        const uint32_t home = desc[kHomeExperts], slots = desc[kPhysicalExperts];
        const uint32_t worker = GetBlockIdx() / 2, workers = GetBlockNum();
        auto* map = reinterpret_cast<__gm__ int32_t*>(desc[kPhysicalMap]);
        auto* cache = reinterpret_cast<__gm__ uint64_t*>(desc[kReplicaCache]);
        for (uint32_t slot = home; slot < slots; ++slot) {
            const int expert = ReadGmByPassDCache(map + rank * slots + slot);
            if (expert < 0) continue;
            for (uint32_t pass = 0; pass < 2; ++pass) {
                const uint32_t m = backward ? 1 - pass : pass;
                if (projection < 2 && projection != m) continue;
                const uint32_t depth = backward ? (m ? h : 2 * f) : (m ? f : h);
                const uint32_t rows = backward ? (m ? f : h) : (m ? h : f);
                const uint32_t halves = !m && !backward ? 2 : 1;
                const uint64_t plane = uint64_t(halves) * rows * depth;
                const bool pushed = !backward && OwnerPush();
                // Inbox readiness is per sender lane. Match Push's byte ownership
                // when consuming a partially published stripe.
                const uint32_t transferBytes = pushed ? 1024 : scratchBytes;
                const auto inbox = pushed ? Inbox(windows[rank], m, slot - home, plane) : nullptr;
                const auto source = pushed ? Source{inbox, inbox + plane}
                                           : WeightSource(windows[expert / home], m, expert, plane, expert / home);
                const uint64_t offset = (slot - weightSlotBase) * plane;
                const auto data = (m ? w2 : w1) + offset;
                const auto scale = (m ? s2 : s1) + offset / 32;
                const uint32_t end = rows < limitRow ? rows : limitRow;
                uint32_t row = firstRow;
                uint64_t epoch = 0, key = 0;
                uint32_t prefix = 0;
                __gm__ uint64_t* resident = nullptr;
                if (cache && row < end) {
                    resident = ResidentLine(cache, m, slot - home, slots - home, worker, workers);
                    epoch = SourceEpoch(windows[expert / home], base);
                    key = ResidentKey(expert, backward, transferBytes);
                    if (ResidentMatches(resident, epoch, key)) {
                        prefix = static_cast<uint32_t>(ReadGmByPassDCache(resident + 2));
                    } else {
                        WriteGmByPassDCache(resident, uint64_t(0));
                    }
                    if (prefix > row) {
                        row = prefix < end ? prefix : end;
                        DataSyncBarrier<MemDsbT::ALL>();
                        WriteGmByPassDCache(Line(m, slot, worker), int32_t(row / 256));
                    }
                }
                for (; row < end; row += 256) {
                    if (pushed) {
                        while (ReadGmByPassDCache(InboxLine(inbox, plane, worker)) < int32_t(row / 256 + 1)) {}
                        DataSyncBarrier<MemDsbT::ALL>();
                    }
                    MegaMoeTrainTimerPassiveScope transfer(timer, m ? MegaMoeTrainTimer::AIV_REPLICA_W2
                                                                    : MegaMoeTrainTimer::AIV_REPLICA_W1,
                                                            slot, row, 256, 0, 256, 256, depth, depth);
                    for (uint32_t half = 0; half < halves; ++half) {
                        const uint64_t offset = uint64_t(half * rows + row) * depth;
                        Move(data + offset, source.data + offset, 256 * depth, ub, worker, workers, false, transferBytes);
                        Move(scale + offset / 32, source.scale + offset / 32, 8 * depth, ub, worker, workers, false, transferBytes);
                    }
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    DataSyncBarrier<MemDsbT::ALL>();
                    WriteGmByPassDCache(Line(m, slot, worker), int32_t(row / 256 + 1));
                }
                if (resident && epoch && end > prefix && firstRow <= prefix) {
                    WriteGmByPassDCache(resident + 1, key);
                    WriteGmByPassDCache(resident + 2, uint64_t(end));
                    WriteGmByPassDCache(resident, epoch);
                }
            }
        }
    }
};
}
#endif
