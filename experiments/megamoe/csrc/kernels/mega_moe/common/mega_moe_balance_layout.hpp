// Copyright (c) 2026, FlexBal contributors
// Shared host/device layout for the opt-in BF16 replica executor.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_BALANCE_HD __host_aicore__
#else
#define MEGAMOE_BALANCE_HD
#endif

namespace MegaMoeBalance {

constexpr uint32_t kMaxWorld = 128;
constexpr uint32_t kMoonEpWorld = 8;
constexpr uint32_t kMaxHomeExperts = 32;
constexpr uint32_t kMaxReplicaSlots = 32;
constexpr uint32_t kMaxVectorCores = 256;
constexpr uint32_t kReadyLineInts = 16;
constexpr uint32_t kForwardDescriptorWords = 16;
constexpr uint32_t kReplicaCacheLineWords = 8;
constexpr uint32_t kCopyElements = 4096;

MEGAMOE_BALANCE_HD constexpr bool SupportsWorldSize(int64_t world)
{
    return world >= 2 && world <= kMaxWorld;
}

// Serial-number comparison, including UINT32_MAX -> 0. Every rank executes
// the same barrier sequence; a rank cannot complete the next barrier before
// all peers have entered it. Consequently live epochs differ by at most one,
// far below the half-range required by this unsigned, wrap-safe comparison.
MEGAMOE_BALANCE_HD constexpr bool EpochReached(uint32_t observed, uint32_t expected)
{
    return uint32_t(observed - expected) < (uint32_t(1) << 31);
}

MEGAMOE_BALANCE_HD constexpr uint64_t Align(uint64_t value, uint64_t alignment = 512)
{
    return (value + alignment - 1) / alignment * alignment;
}

// Offsets are relative to the appended balance region, not the original
// communication window. Its counters never alias the upstream count table.
constexpr uint32_t kGradTileM = 128, kGradTileN = 256;
constexpr uint32_t kEpochLineWords = 64 / sizeof(uint64_t);

MEGAMOE_BALANCE_HD constexpr uint64_t GradientTilesPerPlane(uint32_t rows, uint32_t cols)
{
    return uint64_t((rows + kGradTileM - 1) / kGradTileM) * ((cols + kGradTileN - 1) / kGradTileN);
}
MEGAMOE_BALANCE_HD constexpr uint64_t GradientTileIndex(uint32_t row, uint32_t col, uint32_t cols)
{
    return uint64_t(row / kGradTileM) * ((cols + kGradTileN - 1) / kGradTileN) + col / kGradTileN;
}

struct WindowLayout {
    uint64_t counterOffset;
    uint64_t epochOffset, activeOffset, tileReadyOffset;
    uint64_t publicationOffset, workerListsOffset, listStride, controlBytes;
    uint64_t weight1Offset, weight2Offset, grad1Offset, grad2Offset;
    uint64_t weight1Elements, weight2Elements;
    uint64_t totalBytes;

    MEGAMOE_BALANCE_HD constexpr WindowLayout(uint32_t world, uint32_t hidden, uint32_t ffn, uint32_t home,
                                             uint32_t replicas)
        : counterOffset(Align(uint64_t(world) * 64)),
          epochOffset(counterOffset + uint64_t(kMaxVectorCores) * 64),
          activeOffset(epochOffset + (replicas ? 64 : 0)),
          tileReadyOffset(activeOffset + (replicas ? Align((home + replicas) * sizeof(uint32_t), 64) : 0)),
          publicationOffset(replicas ? Align(tileReadyOffset + uint64_t(home + replicas) * 64 *
                            (GradientTilesPerPlane(2 * ffn, hidden) + GradientTilesPerPlane(hidden, ffn))) : epochOffset),
          workerListsOffset(publicationOffset + 64),
          listStride(world > kMoonEpWorld ? Align(uint64_t(world) * replicas * sizeof(uint32_t), 64) : 0),
          controlBytes(Align(workerListsOffset + kMaxVectorCores * listStride)),
          weight1Offset(controlBytes),
          weight2Offset(weight1Offset + Align(uint64_t(home) * 2 * ffn * hidden * 2)),
          grad1Offset(weight2Offset + Align(uint64_t(home) * hidden * ffn * 2)),
          // A buffer can receive FP32 or BF16 dW destinations on each call.
          grad2Offset(grad1Offset + Align(uint64_t(replicas) * 2 * ffn * hidden * sizeof(float))),
          weight1Elements(uint64_t(2) * ffn * hidden),
          weight2Elements(uint64_t(hidden) * ffn),
          totalBytes(grad2Offset + Align(uint64_t(replicas) * hidden * ffn * sizeof(float)))
    {
    }
};

// A by-value kernel argument. Ready uses [2, physical, aic, 16]
// int32 words; the first word in each 64-byte producer line is its ready bit.
enum ForwardDescriptorWord : uint32_t {
    kBaseOffset = 0,
    kWeight1Offset = 1,
    kWeight2Offset = 2,
    kPhysicalMap = 3,
    kReady = 4,
    kHomeExperts = 5,
    kPhysicalExperts = 6,
    kAicWorkers = 7,
    kReplicaCache = 8,
    kPublicationOffset = 9,
    kStagedUdmaPull = 10,
    kSymW1 = 11,
    kSymS1 = 12,
    kSymW2 = 13,
    kSymS2 = 14,
    kForwardWeightSlotBase = 15,
};

struct ReplicaDescriptor {
    int64_t words[kForwardDescriptorWords]{};

    MEGAMOE_BALANCE_HD explicit operator bool() const { return words[kReady] != 0; }
    MEGAMOE_BALANCE_HD int64_t operator[](uint32_t i) const { return words[i]; }
};

struct KernelConfig {
    uint64_t baseOffset;
    uint32_t rank, world, hidden, ffn, home, replicas;
    uint64_t publicationEpoch{};
};

}  // namespace MegaMoeBalance
#undef MEGAMOE_BALANCE_HD
