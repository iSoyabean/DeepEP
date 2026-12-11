// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_DZ_READY_HD __host_aicore__
#else
#define MEGAMOE_DZ_READY_HD
#endif

namespace MegaMoeTrainW8A8 {

struct ProducerReadyLines {
    uint32_t count;
    int32_t required;

    MEGAMOE_DZ_READY_HD constexpr bool Reached(int32_t value) const { return value >= required; }
};

MEGAMOE_DZ_READY_HD constexpr bool AggregatesDzDone(bool flexbalFastPath, uint32_t stripes)
{
    return flexbalFastPath && stripes != 0;
}

MEGAMOE_DZ_READY_HD constexpr ProducerReadyLines DzDoneLines(bool aggregated, uint32_t vectorWorkers)
{
    return aggregated ? ProducerReadyLines{1, static_cast<int32_t>(vectorWorkers)} : ProducerReadyLines{vectorWorkers, 1};
}

MEGAMOE_DZ_READY_HD constexpr ProducerReadyLines Dw2DyReadyLines(int64_t launchedBlocks)
{
    // GetBlockNum widens the uint32_t launch dimension to int64_t.
    return {static_cast<uint32_t>(launchedBlocks), 1};
}

MEGAMOE_DZ_READY_HD constexpr bool WaitDzAtCube(uint32_t expert)
{
    return expert == 0;
}

MEGAMOE_DZ_READY_HD constexpr ProducerReadyLines Dw2DzDoneLines(uint32_t expert, bool aggregated, uint32_t vectorWorkers)
{
    return WaitDzAtCube(expert) ? DzDoneLines(aggregated, vectorWorkers) : ProducerReadyLines{0, 1};
}

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_DZ_READY_HD
