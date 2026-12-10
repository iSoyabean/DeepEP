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
    bool prefetchRemote = false, fp32 = false, packedPartials = false;

    __aicore__ inline void Init(GM_ADDR physicalMap, uint64_t baseOffset, uint32_t homeCount,
                                GM_ADDR const* windows, uint32_t rankId, uint32_t ranks,
                                uint32_t physical, uint32_t h, uint32_t f, bool prefetch, bool fp32Gradient, bool transposed)
    {
        if (physicalMap == nullptr) return;
        map = reinterpret_cast<__gm__ int32_t*>(physicalMap);
        rank = rankId;
        world = ranks;
        home = homeCount;
        slots = physical;
        hidden = h;
        ffn = f;
        prefetchRemote = prefetch;
        fp32 = fp32Gradient;
        packedPartials = fp32 && !transposed && h % 256 == 0 && f % 256 == 0;
        const WindowLayout layout(world, h, f, home, slots - home);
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
        return regions[peer] + partialOffset[matrix] + (slot - home) * elements * ElementBytes();
    }

    __aicore__ inline uint32_t ElementBytes() const { return fp32 ? sizeof(float) : sizeof(bfloat16_t); }

    // Phase 0 publishes both the epoch and row-presence bits. Wait for that
    // publication before reading remote Active; the earlier epoch store only
    // identifies this invocation. The final fence retires all readers.
    __aicore__ inline void Begin(GlobalTensor<int32_t> groups, bool cumulative, uint64_t capacity, uint64_t epoch)
    {
        auto* generation = reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset);
        WriteGmByPassDCache(generation, epoch);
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

    static constexpr uint32_t vectorRows = 32;
    static constexpr uint32_t vectorElements = vectorRows * kGradTileN;
    // This phase binds raw UB after P1 has drained. No TPipe owns the event pool.
    template <HardEvent event>
    __aicore__ static inline void Fence()
    {
        SetFlag<event>(EVENT_ID0);
        WaitFlag<event>(EVENT_ID0);
    }

    template <uint32_t Rows, typename Element>
    __aicore__ inline void CopyToUb(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, (stride - kGradTileN) * bytes, 0, 0};
        DataCopyPadExtParams<Element> pad{false, 0, 0, 0};
        DataCopyPad(ub, gm, cp, pad);
    }
    template <uint32_t Rows, typename Element>
    __aicore__ inline void Load(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        Fence<HardEvent::V_MTE2>();
        CopyToUb<Rows>(ub, plane, start, stride);
        Fence<HardEvent::MTE2_V>();
    }
    template <uint32_t Rows, typename Element>
    __aicore__ inline void Store(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, 0, (stride - kGradTileN) * bytes, 0};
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

    template <class AcquireActive>
    __aicore__ inline void Collect(Contributors& table, const AcquireActive& acquireActive) const
    {
        uint32_t next = 0;
        for (uint32_t e = 0; e < home; ++e) {
            if (SharedHome(e)) {
                if (ReadGmByPassDCache(Active(rank) + e)) table.localRows |= uint32_t(1) << e;
                for (uint32_t p = 0; p < world; ++p) {
                    for (uint32_t s = home; s < slots; ++s) {
                        if (ReadGmByPassDCache(map + p * slots + s) != static_cast<int32_t>(rank * home + e)) continue;
                        acquireActive(p);
                        if (ReadGmByPassDCache(Active(p) + s)) {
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

    template <uint32_t Rows, bool Prefetch>
    __aicore__ inline void SumTileStrips(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                         GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t n = Rows * kGradTileN;
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, n);
        LocalTensor<float> tmp(TPosition::VECCALC, n * sizeof(bfloat16_t), n);
        LocalTensor<float> sum(TPosition::VECCALC, n * (sizeof(bfloat16_t) + sizeof(float)), n);
        LocalTensor<bfloat16_t> nextValue(TPosition::VECCALC, n * (sizeof(bfloat16_t) + 2 * sizeof(float)), n);
        const uint32_t first = table.offsets[e], end = table.offsets[e + 1];
        const auto remote = [&](uint32_t i) __aicore__ {
            const uint32_t id = table.ids.Get(i);
            return Partial(id / slots, id % slots, matrix);
        };
        const auto accumulate = [&](LocalTensor<bfloat16_t> input) __aicore__ {
            for (uint32_t i = 0; i < n; i += vectorElements)
                Cast(tmp[i], input[i], RoundMode::CAST_NONE, vectorElements);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < n; i += vectorElements)
                Add(sum[i], sum[i], tmp[i], vectorElements);
            PipeBarrier<PIPE_V>();
        };
        for (uint32_t j = 0; j < kGradTileM; j += Rows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            if (local) {
                Load<Rows>(value, output, start, cols);
                for (uint32_t i = 0; i < n; i += vectorElements)
                    Cast(sum[i], value[i], RoundMode::CAST_NONE, vectorElements);
            } else {
                for (uint32_t i = 0; i < n; i += vectorElements)
                    Duplicate(sum[i], 0.0f, vectorElements);
            }
            PipeBarrier<PIPE_V>();
            if (Prefetch && end - first > 1) {
                Fence<HardEvent::V_MTE2>();
                CopyToUb<Rows>(value, remote(first), start, cols);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                for (uint32_t i = first; i < end; ++i) {
                    const bool alternate = (i - first) & 1U;
                    WaitFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID1 : EVENT_ID0);
                    if (i + 1 < end) {
                        if (i != first) Fence<HardEvent::V_MTE2>();
                        CopyToUb<Rows>(alternate ? value : nextValue, remote(i + 1), start, cols);
                        SetFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID0 : EVENT_ID1);
                    }
                    // The next copy can overlap this cast/add. Addition still
                    // follows the original rank/slot order.
                    accumulate(alternate ? nextValue : value);
                }
            } else {
                for (uint32_t i = first; i < end; ++i) {
                    Load<Rows>(value, remote(i), start, cols);
                    accumulate(value);
                }
            }
            for (uint32_t i = 0; i < n; i += vectorElements)
                Cast(value[i], sum[i], RoundMode::CAST_RINT, vectorElements);
            Store<Rows>(value, output, start, cols);
        }
        // The output belongs to this worker until the final write retires.
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void SumFp32Tile(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                       GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        LocalTensor<float> sum(TPosition::VECCALC, 0, vectorElements);
        LocalTensor<float> value(TPosition::VECCALC, vectorElements * sizeof(float), vectorElements);
        for (uint32_t j = 0; j < kGradTileM; j += vectorRows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            if (local) Load<vectorRows>(sum, output, start, cols);
            else Duplicate(sum, 0.0f, vectorElements);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = table.offsets[e]; i < table.offsets[e + 1]; ++i) {
                const uint32_t id = table.ids.Get(i);
                GM_ADDR partial = Partial(id / slots, id % slots, matrix);
                if (packedPartials) {
                    const uint64_t block = uint64_t(row / 256) * (cols / 256) + col / 256;
                    const uint64_t packedStart = block * 256 * 256 + (row % 256 + j) * 256;
                    GlobalTensor<float> source;
                    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial) + packedStart);
                    source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    Fence<HardEvent::V_MTE2>();
                    DataCopy(value, source, vectorElements);
                    Fence<HardEvent::MTE2_V>();
                } else {
                    Load<vectorRows>(value, partial, start, cols);
                }
                Add(sum, sum, value, vectorElements);
                PipeBarrier<PIPE_V>();
            }
            Store<vectorRows>(sum, output, start, cols);
        }
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void SumTile(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                   GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        // The Ascend 950 prefetch path uses 192 KiB of UB with 64-row transfers.
        if (fp32) {
            SumFp32Tile(table, e, local, matrix, output, row, col, cols);
        } else if (prefetchRemote) {
            SumTileStrips<2 * vectorRows, true>(table, e, local, matrix, output, row, col, cols);
        } else {
            SumTileStrips<vectorRows, false>(table, e, local, matrix, output, row, col, cols);
        }
    }

    struct OwnerQueue {
        uint32_t expert, matrix, cols;
        uint64_t head, limit;
        uint32_t completed;
        bool local;
        GM_ADDR output;
    };

    struct OwnerDrain {
        Contributors table;
        OwnerQueue queues[2 * kMaxHomeExperts];
        uint64_t epoch;
        uint32_t count = 0, pending = 0, next = 0;
    };

    enum class DrainPart : uint32_t { All, Leading, Trailing };

    template <class AcquireActive>
    __aicore__ inline void StartDrain(OwnerDrain& drain, uint32_t worker, uint32_t workers, GM_ADDR dw1, GM_ADDR dw2,
                                     bool dw2First, const AcquireActive& acquireActive, DrainPart part = DrainPart::All) const
    {
        if (!sharedHomes) return;
        auto& table = drain.table;
        table.ids.Init(regions[rank], WindowLayout(world, hidden, ffn, home, slots - home), worker + (part == DrainPart::Trailing ? workers : 0));
        Collect(table, acquireActive);
        drain.epoch = Epoch();
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1 - pass : pass;
            const uint32_t cols = m ? ffn : hidden;
            const uint32_t rows = m ? hidden : 2 * ffn;
            // Reserve a disjoint tail for the sister lane after it has delivered
            // dX/dP and finished unpermute. The split is a whole worker round.
            const uint64_t cut = ((tileCount[m] / workers) * 3 / 4) * workers;
            const uint64_t begin = worker + (part == DrainPart::Trailing ? cut : 0);
            const uint64_t end = part == DrainPart::Leading ? cut : tileCount[m];
            if (begin >= end) continue;
            for (uint32_t e = 0; e < home; ++e) {
                const bool local = (table.localRows & (uint32_t(1) << e)) != 0;
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * rows * cols * ElementBytes();
                drain.queues[drain.count++] = {e, m, cols, begin, end, 0, local, output};
            }
        }
        // Retain static tile ownership and the exact contributor summation order.
        // A stalled tile never blocks progress of another expert or projection.
        drain.pending = drain.count;
    }

    __aicore__ inline void DrainReady(OwnerDrain& drain, uint32_t workers, bool wait,
                                      MegaMoeTrainTimerDevice* timer) const
    {
        const auto& table = drain.table;
        const auto epoch = drain.epoch;
        const uint32_t count = drain.count;
        auto& pending = drain.pending;
        auto& next = drain.next;
        while (pending != 0) {
            bool progressed = false;
            for (uint32_t scan = 0; scan < count; ++scan) {
                const uint32_t index = (next + scan) % count;
                auto& q = drain.queues[index];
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
                if (!wait) return;
                const auto start = GetSystemCycle();
                while (GetSystemCycle() - start < 100) {}
            }
        }
    }
};
}  // namespace MegaMoeBalance
#endif
