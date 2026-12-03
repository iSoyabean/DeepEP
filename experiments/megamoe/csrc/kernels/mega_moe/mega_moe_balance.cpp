// Copyright (c) 2026, FlexBal contributors
// Correctness-first SHMEM weight publication and owner gradient reduction.

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "common/mega_moe_peer_slots.hpp"

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "common/moonep_placement.hpp"
#include "common/moonep_rank_barrier.hpp"
#include "mc2_common/mc2_moe_context.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

__aicore__ inline void Load(LocalTensor<bfloat16_t> scratch, GM_ADDR source, uint32_t count)
{
    GlobalTensor<bfloat16_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(source));
    input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopyExtParams copy{1, count * uint32_t(sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
    DataCopyPad(scratch, input, copy, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

__aicore__ inline void Store(LocalTensor<bfloat16_t> scratch, GM_ADDR destination, uint32_t count)
{
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(destination));
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams copy{1, count * uint32_t(sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPad(output, scratch, copy);
    // Complete the read of this UB before the next load reuses it.
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

__aicore__ inline void Copy(LocalTensor<bfloat16_t> scratch, GM_ADDR source, GM_ADDR destination,
                             uint64_t elements, uint32_t lane, uint32_t workers)
{
    for (uint64_t begin = uint64_t(lane) * kCopyElements; begin < elements;
         begin += uint64_t(workers) * kCopyElements) {
        const uint32_t count = elements - begin < kCopyElements ? elements - begin : kCopyElements;
        Load(scratch, source + begin * 2, count);
        Store(scratch, destination + begin * 2, count);
    }
}

__aicore__ inline void Reduce(LocalTensor<bfloat16_t> scratch, LocalTensor<float> temporary,
                               LocalTensor<float> accumulator, GM_ADDR source, GM_ADDR destination,
                               GM_ADDR const* regions, GM_ADDR mapping, uint64_t gradientOffset,
                               uint64_t planeElements, const KernelConfig& cfg, uint32_t lane, uint32_t workers)
{
    auto* physical = reinterpret_cast<__gm__ int32_t*>(mapping);
    const uint32_t physicalExperts = cfg.home + cfg.replicas;
    // Each peer can contribute at most one entry per replica slot.
    // Scan once per logical expert, then reuse the ordered list for every tile.
    PeerSlots contributors;
    contributors.Init(regions[cfg.rank], WindowLayout(cfg.world, cfg.hidden, cfg.ffn, cfg.home, cfg.replicas), lane);
    for (uint32_t expert = 0; expert < cfg.home; ++expert) {
        const int32_t logical = cfg.rank * cfg.home + expert;
        uint32_t countContributors = 0;
        for (uint32_t peer = 0; peer < cfg.world; ++peer) {
            for (uint32_t slot = 0; slot < cfg.replicas; ++slot) {
                if (ReadGmByPassDCache(physical + peer * physicalExperts + cfg.home + slot) == logical) {
                    contributors.Set(countContributors++, peer * cfg.replicas + slot);
                }
            }
        }
        for (uint64_t begin = uint64_t(lane) * kCopyElements; begin < planeElements;
             begin += uint64_t(workers) * kCopyElements) {
            const uint32_t count = planeElements - begin < kCopyElements ? planeElements - begin : kCopyElements;
            const uint64_t localElement = uint64_t(expert) * planeElements + begin;
            Load(scratch, source + localElement * 2, count);
            if (countContributors != 0) {
                Cast(accumulator, scratch, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                for (uint32_t i = 0; i < countContributors; ++i) {
                    const uint32_t index = contributors.Get(i);
                    const uint32_t peer = index / cfg.replicas, slot = index % cfg.replicas;
                    Load(scratch, regions[peer] + gradientOffset + (uint64_t(slot) * planeElements + begin) * 2,
                         count);
                    Cast(temporary, scratch, RoundMode::CAST_NONE, count);
                    PipeBarrier<PIPE_V>();
                    Add(accumulator, accumulator, temporary, count);
                    PipeBarrier<PIPE_V>();
                }
                Cast(scratch, accumulator, RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
            }
            Store(scratch, destination + localElement * 2, count);
        }
    }
}

}  // namespace MegaMoeBalance
#endif

using namespace AscendC;

__mix__(1, 2) __global__ __aicore__ void mega_moe_balance(
    GM_ADDR context, GM_ADDR first, GM_ADDR second, GM_ADDR mapping, GM_ADDR output1, GM_ADDR output2,
    MegaMoeBalance::KernelConfig cfg, bool reduce)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    if constexpr (g_coreType == AIV) {
        using namespace MegaMoeBalance;
        auto* ctx = reinterpret_cast<__gm__ Mc2Aclnn::Bf16MoeContext*>(context);
        GM_ADDR regions[kMaxWorld];
        for (uint32_t peer = 0; peer < cfg.world; ++peer) {
            regions[peer] = reinterpret_cast<GM_ADDR>(ctx->epHcclBuffer[peer]) + cfg.baseOffset;
        }
        const uint32_t lane = GetBlockIdx(), workers = GetBlockNum() * 2;
        const WindowLayout layout(cfg.world, cfg.hidden, cfg.ffn, cfg.home, cfg.replicas);
        const auto barrier = [&]() __aicore__ {
            CrossRankBarrier(regions, layout.counterOffset, cfg.rank, cfg.world, lane, workers);
        };
        // Every preceding local kernel has finished on this stream. This
        // collective also retires peer consumers before payload replacement.
        barrier();
        TPipe pipe;
        TBuf<TPosition::VECCALC> b, t, a;
        pipe.InitBuffer(b, kCopyElements * 2);
        pipe.InitBuffer(t, kCopyElements * 4);
        pipe.InitBuffer(a, kCopyElements * 4);
        auto scratch = b.Get<bfloat16_t>();
        if (reduce) {
            Copy(scratch, first + uint64_t(cfg.home) * layout.weight1Elements * 2,
                 regions[cfg.rank] + layout.grad1Offset, uint64_t(cfg.replicas) * layout.weight1Elements, lane,
                 workers);
            Copy(scratch, second + uint64_t(cfg.home) * layout.weight2Elements * 2,
                 regions[cfg.rank] + layout.grad2Offset, uint64_t(cfg.replicas) * layout.weight2Elements, lane,
                 workers);
        } else if (mapping) {
            // Every lane sees the same map. Publish each selected owner plane once even
            // when several destinations pull it. Other ranks take both fences as usual.
            uint32_t selected = 0;
            auto* map = reinterpret_cast<__gm__ int32_t*>(mapping);
            const uint32_t slots = cfg.home + cfg.replicas;
            for (uint32_t peer = 0; peer < cfg.world; ++peer) {
                for (uint32_t slot = cfg.home; slot < slots; ++slot) {
                    const int32_t expert = ReadGmByPassDCache(map + peer * slots + slot);
                    const int32_t local = expert - static_cast<int32_t>(cfg.rank * cfg.home);
                    if (local >= 0 && local < static_cast<int32_t>(cfg.home)) selected |= 1U << local;
                }
            }
            for (uint32_t expert = 0; expert < cfg.home; ++expert) {
                if (!(selected & (1U << expert))) continue;
                const uint64_t w1 = expert * layout.weight1Elements * 2, w2 = expert * layout.weight2Elements * 2;
                Copy(scratch, first + w1, regions[cfg.rank] + layout.weight1Offset + w1, layout.weight1Elements, lane, workers);
                Copy(scratch, second + w2, regions[cfg.rank] + layout.weight2Offset + w2, layout.weight2Elements, lane, workers);
            }
        } else {
            Copy(scratch, first, regions[cfg.rank] + layout.weight1Offset,
                 uint64_t(cfg.home) * layout.weight1Elements, lane, workers);
            Copy(scratch, second, regions[cfg.rank] + layout.weight2Offset,
                 uint64_t(cfg.home) * layout.weight2Elements, lane, workers);
        }
        // Publication is collective, so owner pulls never observe partial DMA.
        barrier();
        if (reduce) {
            Reduce(scratch, t.Get<float>(), a.Get<float>(), first, output1, regions, mapping, layout.grad1Offset,
                   layout.weight1Elements, cfg, lane, workers);
            Reduce(scratch, t.Get<float>(), a.Get<float>(), second, output2, regions, mapping, layout.grad2Offset,
                   layout.weight2Elements, cfg, lane, workers);
            // No rank can reuse its replica scratch until every owner is done reading it.
            barrier();
        } else if (mapping && output1 && output2) {
            // Pull this rank's active replica slots from peer home mirrors into
            // the shared reusable replica weight buffer [replicas, ...].
            auto* map = reinterpret_cast<__gm__ int32_t*>(mapping);
            const uint32_t slots = cfg.home + cfg.replicas;
            for (uint32_t slot = 0; slot < cfg.replicas; ++slot) {
                const int32_t logical = ReadGmByPassDCache(map + cfg.rank * slots + cfg.home + slot);
                if (logical < 0) continue;
                const uint32_t owner = static_cast<uint32_t>(logical) / cfg.home;
                const uint32_t expert = static_cast<uint32_t>(logical) % cfg.home;
                const uint64_t srcW1 = uint64_t(expert) * layout.weight1Elements * 2;
                const uint64_t srcW2 = uint64_t(expert) * layout.weight2Elements * 2;
                const uint64_t dstW1 = uint64_t(slot) * layout.weight1Elements * 2;
                const uint64_t dstW2 = uint64_t(slot) * layout.weight2Elements * 2;
                Copy(scratch, regions[owner] + layout.weight1Offset + srcW1, output1 + dstW1,
                     layout.weight1Elements, lane, workers);
                Copy(scratch, regions[owner] + layout.weight2Offset + srcW2, output2 + dstW2,
                     layout.weight2Elements, lane, workers);
            }
            // No rank can overwrite its SHMEM home mirror until all peers finish pulling.
            barrier();
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
    }
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_balance_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* first, uint8_t* second, uint8_t* mapping,
    uint8_t* output1, uint8_t* output2, const MegaMoeBalance::KernelConfig* config, bool reduce)
{
    mega_moe_balance<<<block_dim, nullptr, stream>>>(context, first, second, mapping, output1, output2, *config,
                                                    reduce);
}

__mix__(1, 2) __global__ __aicore__ void mega_moe_moonep_placement(
    GM_ADDR countsAddress, GM_ADDR destinationsAddress, GM_ADDR copiesAddress, int32_t home, int32_t capacity)
{
#if defined(__NPU_DEVICE__)
    if constexpr (g_coreType == AIV) {
        if (GetBlockIdx() != 0) return;
        InitSocState();
        constexpr int maxExperts = 8 * MegaMoeBalance::kMaxHomeExperts;
        int counts[maxExperts], destinations[maxExperts * 8], copies[maxExperts];
        const int experts = home * 8;
        for (int e = 0; e < experts; ++e) {
            counts[e] = ReadGmByPassDCache(reinterpret_cast<__gm__ int*>(countsAddress) + e);
        }
        const bool valid = MegaMoeBalance::PlaceMoonEp(counts, home, capacity, destinations, copies);
        for (int i = 0; i < experts * 8; ++i) {
            WriteGmByPassDCache(reinterpret_cast<__gm__ int*>(destinationsAddress) + i,
                                valid ? destinations[i] : -1);
        }
        for (int i = 0; i < experts; ++i) {
            WriteGmByPassDCache(reinterpret_cast<__gm__ int*>(copiesAddress) + i, valid ? copies[i] : -2);
        }
    }
#endif
}

extern "C" __attribute__((visibility("default"))) void moonep_placement_do(
    void* stream, uint8_t* counts, uint8_t* destinations, uint8_t* copies, int32_t home, int32_t capacity)
{
    mega_moe_moonep_placement<<<1, nullptr, stream>>>(counts, destinations, copies, home, capacity);
}
