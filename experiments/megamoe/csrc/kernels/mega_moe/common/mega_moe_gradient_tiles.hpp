// Copyright (c) 2026, FlexBal contributors
// Tile publication and FP32 Owner SUM, adapted from FlexBal's mega_moe_gradient_pipe.h.
#pragma once
#include "mega_moe_peer_slots.hpp"

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

// The producer writes directly to its final local dW plane or its symmetric
// replica partial plane. A unique cache line releases that tile after FIX.
__aicore__ inline void PublishGradientTile(__gm__ uint64_t* flags, uint64_t epoch,
                                          uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    SetFlag<HardEvent::FIX_S>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

struct GradientTiles {
    GM_ADDR regions[kMaxWorld]{};
    __gm__ int32_t* map = nullptr;
    uint32_t rank = 0, world = 0, home = 0, slots = 0, hidden = 0, ffn = 0;
    uint64_t epochOffset = 0, activeOffset = 0, flagOffset = 0, partialOffset[2]{};
    uint64_t tileCount[2]{};
    uint32_t sharedHomes = 0;

    __aicore__ inline void Init(GM_ADDR physicalMap, uint64_t baseOffset, uint32_t homeCount,
                                GM_ADDR const* windows, uint32_t rankId, uint32_t ranks,
                                uint32_t physical, uint32_t h, uint32_t f, bool zeroCopyWeights = false)
    {
        if (physicalMap == nullptr) return;
        map = reinterpret_cast<__gm__ int32_t*>(physicalMap);
        rank = rankId;
        world = ranks;
        home = homeCount;
        slots = physical;
        hidden = h;
        ffn = f;
        const WindowLayout layout(world, h, f, home, slots - home, zeroCopyWeights);
        for (uint32_t p = 0; p < world; ++p) regions[p] = windows[p] + baseOffset;
        epochOffset = layout.epochOffset;
        activeOffset = layout.activeOffset;
        flagOffset = layout.tileReadyOffset;
        partialOffset[0] = layout.grad1Offset;
        partialOffset[1] = layout.grad2Offset;
        tileCount[0] = GradientTilesPerPlane(2 * f, h);
        tileCount[1] = GradientTilesPerPlane(h, f);
        const int32_t first = rank * home;
        for (uint32_t p = 0; p < world; ++p) {
            for (uint32_t s = home; s < slots; ++s) {
                const int32_t local = ReadGmByPassDCache(map + p * slots + s) - first;
                if (local >= 0 && static_cast<uint32_t>(local) < home) sharedHomes |= uint32_t(1) << local;
            }
        }
    }

    __aicore__ inline uint64_t Epoch() const
    {
        return ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset));
    }
    __aicore__ inline __gm__ uint32_t* Active(uint32_t peer) const
    {
        return reinterpret_cast<__gm__ uint32_t*>(regions[peer] + activeOffset);
    }
    __aicore__ inline __gm__ uint64_t* Flags(uint32_t peer, uint32_t slot, uint32_t matrix) const
    {
        const uint64_t first = slot * (tileCount[0] + tileCount[1]) + (matrix ? tileCount[0] : 0);
        return reinterpret_cast<__gm__ uint64_t*>(regions[peer] + flagOffset) + first * kEpochLineWords;
    }
    __aicore__ inline bool SharedHome(uint32_t expert) const
    {
        return (sharedHomes & (uint32_t(1) << expert)) != 0;
    }
    __aicore__ inline GM_ADDR Partial(uint32_t peer, uint32_t slot, uint32_t matrix) const
    {
        const uint64_t elements = uint64_t(hidden) * ffn * (matrix ? 1 : 2);
        return regions[peer] + partialOffset[matrix] + (slot - home) * elements * sizeof(bfloat16_t);
    }

    // P0-A's existing rank barrier publishes both the epoch and row-presence
    // bits. Only active slots have producers. The final P5/P6 barriers retire
    // all consumers before the next kernel may overwrite these regions.
    __aicore__ inline void Begin(GlobalTensor<int32_t> groups, bool cumulative, uint64_t capacity)
    {
        auto* generation = reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset);
        WriteGmByPassDCache(generation, Epoch() + uint64_t(1));
        uint64_t previous = 0;
        for (uint32_t e = 0; e < slots; ++e) {
            const uint64_t count = static_cast<uint32_t>(groups.GetValue(e));
            const uint64_t end = cumulative ? count : previous + count;
            WriteGmByPassDCache(Active(rank) + e, static_cast<uint32_t>(end > previous && previous < capacity));
            previous = end;
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    __aicore__ inline void Wait(uint32_t peer, uint32_t slot, uint32_t matrix, uint64_t tile, uint64_t epoch) const
    {
        auto* flag = Flags(peer, slot, matrix) + tile * kEpochLineWords;
        while (ReadGmByPassDCache(flag) != epoch) {}
    }

    // H/F are multiples of 256 for balanced BF16. A 16 x 256 strip
    // therefore has neither column padding nor a strided UB tail.
    static constexpr uint32_t stripRows = 16;
    // This phase binds raw UB after P1 has drained. No TPipe owns the event pool.
    template <HardEvent event>
    __aicore__ static inline void Fence()
    {
        SetFlag<event>(EVENT_ID0);
        WaitFlag<event>(EVENT_ID0);
    }

    __aicore__ inline void Load(LocalTensor<bfloat16_t> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        GlobalTensor<bfloat16_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(plane) + start);
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{stripRows, kGradTileN * 2, (stride - kGradTileN) * 2, 0, 0};
        DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(ub, gm, cp, pad);
        Fence<HardEvent::MTE2_V>();
    }
    __aicore__ inline void Store(LocalTensor<bfloat16_t> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        GlobalTensor<bfloat16_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(plane) + start);
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{stripRows, kGradTileN * 2, 0, (stride - kGradTileN) * 2, 0};
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(gm, ub, cp);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }

    struct Contributors {
        PeerSlots ids;
        uint32_t offsets[kMaxHomeExperts + 1]{};
        uint32_t localRows = 0;
    };

    __aicore__ inline void Collect(Contributors& table) const
    {
        uint32_t next = 0;
        for (uint32_t e = 0; e < home; ++e) {
            if (SharedHome(e)) {
                if (ReadGmByPassDCache(Active(rank) + e)) table.localRows |= uint32_t(1) << e;
                for (uint32_t p = 0; p < world; ++p) {
                    for (uint32_t s = home; s < slots; ++s) {
                        if (ReadGmByPassDCache(map + p * slots + s) == static_cast<int32_t>(rank * home + e) &&
                            ReadGmByPassDCache(Active(p) + s)) {
                            table.ids.Set(next++, p * slots + s);
                        }
                    }
                }
            }
            table.offsets[e + 1] = next;
        }
    }

    __aicore__ inline bool TileReady(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                     uint64_t tile, uint64_t epoch) const
    {
        const uint64_t index = tile * kEpochLineWords;
        if (local && ReadGmByPassDCache(Flags(rank, e, matrix) + index) != epoch) return false;
        for (uint32_t i = table.offsets[e]; i < table.offsets[e + 1]; ++i) {
            const uint32_t id = table.ids.Get(i);
            if (ReadGmByPassDCache(Flags(id / slots, id % slots, matrix) + index) != epoch) return false;
        }
        return true;
    }

    __aicore__ inline void SumTile(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                   GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t n = stripRows * kGradTileN;
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, n);
        LocalTensor<float> tmp(TPosition::VECCALC, n * sizeof(bfloat16_t), n);
        LocalTensor<float> sum(TPosition::VECCALC, n * (sizeof(bfloat16_t) + sizeof(float)), n);
        for (uint32_t j = 0; j < kGradTileM; j += stripRows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            if (local) {
                Load(value, output, start, cols);
                Cast(sum, value, RoundMode::CAST_NONE, n);
            } else {
                Duplicate(sum, 0.0f, n);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t i = table.offsets[e]; i < table.offsets[e + 1]; ++i) {
                const uint32_t id = table.ids.Get(i);
                Load(value, Partial(id / slots, id % slots, matrix), start, cols);
                Cast(tmp, value, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, tmp, n);
                PipeBarrier<PIPE_V>();
            }
            Cast(value, sum, RoundMode::CAST_RINT, n);
            Store(value, output, start, cols);
        }
        // The output belongs to this worker until the final write retires.
        Fence<HardEvent::MTE3_S>();
    }

    struct OwnerQueue {
        uint32_t expert, matrix, cols;
        uint64_t head, limit;
        uint32_t completed;
        bool local;
        GM_ADDR output;
    };

    __aicore__ inline void Reduce(uint32_t worker, uint32_t workers, GM_ADDR dw1, GM_ADDR dw2,
                                  bool dw2First, MegaMoeTrainTimerDevice* timer) const
    {
        if (!sharedHomes) return;
        Contributors table;
        table.ids.Init(regions[rank], WindowLayout(world, hidden, ffn, home, slots - home), worker);
        Collect(table);
        const uint64_t epoch = Epoch();
        OwnerQueue queues[2 * kMaxHomeExperts];
        uint32_t count = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1 - pass : pass;
            const uint32_t cols = m ? ffn : hidden;
            const uint32_t rows = m ? hidden : 2 * ffn;
            if (worker >= tileCount[m]) continue;
            for (uint32_t e = 0; e < home; ++e) {
                const bool local = (table.localRows & (uint32_t(1) << e)) != 0;
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * rows * cols * sizeof(bfloat16_t);
                queues[count++] = {e, m, cols, worker, tileCount[m], 0, local, output};
            }
        }
        // Retain static tile ownership and the exact contributor summation order.
        // A stalled tile never blocks progress of another expert or projection.
        uint32_t pending = count, next = 0;
        while (pending != 0) {
            bool progressed = false;
            for (uint32_t scan = 0; scan < count; ++scan) {
                const uint32_t index = (next + scan) % count;
                auto& q = queues[index];
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint64_t tile = q.head + uint64_t(i) * workers;
                    if (tile >= q.limit) break;
                    if ((q.completed & (1U << i)) || !TileReady(table, q.expert, q.local, q.matrix, tile, epoch))
                        continue;
                    const uint32_t nc = q.cols / kGradTileN;
                    const uint32_t row = (tile / nc) * kGradTileM, col = (tile % nc) * kGradTileN;
                    DataSyncBarrier<MemDsbT::ALL>();
                    const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                                : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
                    {
                        MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN, 0);
                        SumTile(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols);
                    }
                    q.completed |= 1U << i;
                    while (q.completed & 1U) {
                        q.completed >>= 1U;
                        q.head += workers;
                    }
                    if (q.head >= q.limit) --pending;
                    next = (index + 1) % count;
                    progressed = true;
                    break;
                }
                if (progressed) break;
            }
            if (!progressed) {
                const auto start = GetSystemCycle();
                while (GetSystemCycle() - start < 100) {}
            }
        }
    }
};
}  // namespace MegaMoeBalance
#endif
