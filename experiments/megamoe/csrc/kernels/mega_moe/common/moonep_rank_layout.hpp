#pragma once
#include "mega_moe_balance_layout.hpp"
namespace MegaMoeBalance {
// Per-rank histogram and its own arrival/counter lines. The pure-vector planner
// must not advance the epochs of the mixed-core weight/gradient kernels.
constexpr uint32_t kRankBlocks = 32;
// Per-lane device cycle stamps for opt-in Timer builds. Status follows the Timer data.
#define DEEPEP_RANK_MARKS(X) \
    X(ENTRY) \
    X(HIST_BEGIN) \
    X(HIST_CORE) \
    X(HIST_JOIN) \
    X(HIST_PUBLISH) \
    X(PUBLISH_LOCAL) \
    X(PUBLISH_SIGNAL) \
    X(PUBLISH_PEER) \
    X(PUBLISH_JOIN) \
    X(GATHER_DMA) \
    X(INIT_TRANSFERS) \
    X(GATHER_JOIN) \
    X(OWNER_LOAD) \
    X(OWNER_JOIN) \
    X(DEST_QUOTA) \
    X(QUOTA_JOIN) \
    X(EXPERT_ALLOC) \
    X(ALLOC_JOIN) \
    X(REPLICA_MAP) \
    X(SOURCE_QUOTA) \
    X(SOURCE_PREFIX) \
    X(PREFIX_JOIN) \
    X(CURSOR_TOTAL) \
    X(TOTAL_JOIN) \
    X(CURSOR_PREFIX) \
    X(CURSOR_JOIN) \
    X(ROUTE_IDS) \
    X(RETIRE_LOCAL) \
    X(RETIRE_SIGNAL) \
    X(RETIRE_PEER) \
    X(RETIRE_JOIN)
enum RankMark {
#define DEEPEP_RANK_ENUM(name) name,
    DEEPEP_RANK_MARKS(DEEPEP_RANK_ENUM)
#undef DEEPEP_RANK_ENUM
    kRankMarkCount
};
constexpr int kRankTimerInts = 2 * kRankBlocks * kRankMarkCount;

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr int RankExpertStride(int world, int home)
{
    return (world * home + 7) / 8 * 8;
}

struct RankWindow {
    uint32_t counters, counts, admission, bytes;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr RankWindow(uint32_t world, uint32_t home)
        : counters(world * 64),
          counts(counters + kRankBlocks * 64),
          admission(Align(counts + RankExpertStride(world, world == kMoonEpWorld ? kMaxHomeExperts : home) *
                                    sizeof(int32_t), 64)),
          bytes(admission + 64) {}
};

constexpr uint32_t kRankWindowBytes = RankWindow(kMoonEpWorld, kMaxHomeExperts).bytes;

struct RankWorkspace {
    int sources, prefix, balance, transfers, alloc, boundaries, slots, coreCounts, status, size;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr RankWorkspace(int experts, int world)
        : sources(0), prefix(world * experts), balance(prefix + experts),
          transfers(Align(balance + world, 8)), alloc(Align(transfers + world * world, 8)),
          boundaries(alloc + world * experts), slots(boundaries + world * experts),
          coreCounts(slots + world * experts), status(coreCounts + 56 * (experts + 8)),
          size(status + world) {}
};
} // namespace MegaMoeBalance
