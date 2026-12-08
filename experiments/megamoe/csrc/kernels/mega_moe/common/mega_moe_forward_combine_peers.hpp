// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGA_MOE_COMBINE_PEERS_HD __host_aicore__
#else
#define MEGA_MOE_COMBINE_PEERS_HD
#endif

namespace MegaMoeImpl {

struct ForwardCombinePendingPeers {
    static constexpr uint32_t kWordBits = 64U;
    static constexpr uint32_t kMaxPeers = 2U * kWordBits;
    uint64_t words[2]{};

    MEGA_MOE_COMBINE_PEERS_HD static constexpr bool CanDefer(uint32_t world)
    {
        return world != 0U && world <= kMaxPeers;
    }

    // The sender selects the word count for the known EP size and supplies a validated peer.
    template <bool Wide>
    MEGA_MOE_COMBINE_PEERS_HD constexpr void Mark(uint32_t peer)
    {
        if constexpr (Wide) {
            words[peer / kWordBits] |= 1ULL << (peer % kWordBits);
        } else {
            words[0] |= 1ULL << peer;
        }
    }

    template <bool Wide>
    MEGA_MOE_COMBINE_PEERS_HD constexpr bool Empty() const
    {
        if constexpr (Wide) {
            return (words[0] | words[1]) == 0ULL;
        } else {
            return words[0] == 0ULL;
        }
    }
};

}  // namespace MegaMoeImpl

#undef MEGA_MOE_COMBINE_PEERS_HD
