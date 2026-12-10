// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGA_MOE_UDMA_QP_HD __host_aicore__
#else
#define MEGA_MOE_UDMA_QP_HD
#endif

namespace MegaMoeImpl {
MEGA_MOE_UDMA_QP_HD constexpr uint32_t TrainingUdmaQueueForOwner(
    uint32_t owner, uint32_t rank, uint32_t world, uint32_t ranksPerNode, uint32_t workers)
{
    if (workers != 32U || ranksPerNode != 8U || world < 32U || world % ranksPerNode != 0U) {
        return owner;
    }
    // The 24:8 policy puts narrow-plane queues in slot 3 of each quartet.
    // Rotate the owner across ranks while keeping the physical QPs fixed.
    return (owner & ~3U) | ((owner + 3U - rank % 4U) % 4U);
}
}  // namespace MegaMoeImpl

#undef MEGA_MOE_UDMA_QP_HD
