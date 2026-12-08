// Copyright (c) 2026, FlexBal contributors
// Correctness-first SHMEM weight publication and owner gradient reduction.

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "common/mega_moe_balance_layout.hpp"

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "common/moonep_placement.hpp"
#include "common/w8a8_admission.hpp"
#include "common/moonep_rank_barrier.hpp"
#include "mc2_common/mc2_moe_context.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

__aicore__ inline void Load(LocalTensor<bfloat16_t> scratch, GM_ADDR source, uint32_t count)
{
    GlobalTensor<bfloat16_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(source));
    input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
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
    output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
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
        if (!Admitted(cfg.admission, cfg.world)) return;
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
        if (cfg.readyToClear) {
            auto* ready = reinterpret_cast<__gm__ int32_t*>(cfg.readyToClear);
            // Each replica producer uses only the first word of its line.
            for (uint32_t line = lane; line < cfg.readyLines; line += workers)
                WriteGmByPassDCache(ready + line * kReadyLineInts, int32_t{0});
            DataSyncBarrier<MemDsbT::ALL>();
        }
        // Every preceding local kernel has finished on this stream. This
        // collective also retires peer consumers before payload replacement.
        barrier();
        const uint32_t slots = cfg.home + cfg.replicas;
        const uint32_t mapBytes = cfg.world * slots * uint32_t(sizeof(int32_t));
        TPipe pipe;
        TBuf<TPosition::VECCALC> b;
        const uint32_t copyBytes = kCopyElements * sizeof(bfloat16_t);
        pipe.InitBuffer(b, mapBytes > copyBytes ? Align(mapBytes, 32) : copyBytes);
        auto scratch = b.Get<bfloat16_t>();
        // Read the immutable placement table once per lane before scanning
        // replica slots. Hot publication still needs the map and both fences.
        auto map = scratch.ReinterpretCast<int32_t>();
        GlobalTensor<int32_t> sourceMap;
        sourceMap.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mapping));
        sourceMap.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(map, sourceMap, DataCopyExtParams{1, mapBytes, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        uint32_t selected = 0;
        for (uint32_t peer = 0; peer < cfg.world; ++peer) {
            for (uint32_t slot = cfg.home; slot < slots; ++slot) {
                const int32_t expert = map.GetValue(peer * slots + slot);
                const int32_t local = expert - static_cast<int32_t>(cfg.rank * cfg.home);
                if (local >= 0 && local < static_cast<int32_t>(cfg.home)) selected |= 1U << local;
            }
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        auto* publication = reinterpret_cast<__gm__ uint64_t*>(regions[cfg.rank] + layout.publicationOffset);
        uint32_t resident = 0;
        if (cfg.publicationEpoch && ReadGmByPassDCache(publication) == cfg.publicationEpoch) {
            resident = static_cast<uint32_t>(ReadGmByPassDCache(publication + 1));
        }
        const uint32_t missing = selected & ~resident;
        for (uint32_t expert = 0; expert < cfg.home; ++expert) {
            if (!(missing & (1U << expert))) continue;
            const auto publish = [&](GM_ADDR data, GM_ADDR scales, uint64_t plane, uint64_t offset) __aicore__ {
                const uint64_t begin = expert * plane;
                GM_ADDR target = regions[cfg.rank] + offset + begin * 2;
                Copy(scratch, data + begin, target, plane / 2, lane, workers);
                Copy(scratch, scales + begin / 32, target + plane, plane / 64, lane, workers);
            };
            publish(first, output1, layout.weight1Elements, layout.weight1Offset);
            publish(second, output2, layout.weight2Elements, layout.weight2Offset);
        }
        // Join local copiers before publishing the new epoch. The existing
        // rank barrier makes both the payload and the epoch visible to peers.
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        if (lane == 0) {
            WriteGmByPassDCache(publication + 1, uint64_t(resident | selected));
            WriteGmByPassDCache(publication, cfg.publicationEpoch);
        }
        barrier();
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
