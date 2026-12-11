// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include "mega_moe_balance_layout.hpp"

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_PAD_PREFIX_HD __host_aicore__
#else
#define MEGAMOE_PAD_PREFIX_HD
#endif

namespace MegaMoeTrainW8A8 {

constexpr uint32_t kMaxCachedExperts = 32;
constexpr uint64_t kPadPrefixBytes = MegaMoeBalance::Align(
    (2 * MegaMoeBalance::kMaxHomeExperts + 1) * sizeof(uint32_t));

MEGAMOE_PAD_PREFIX_HD constexpr uint64_t PadPrefixBytes(bool balanced, uint32_t experts)
{
    return balanced && experts > kMaxCachedExperts ? kPadPrefixBytes : 0;
}

template <class ReadOffset, class WritePrefix>
MEGAMOE_PAD_PREFIX_HD inline void WritePadPrefix(uint32_t experts, ReadOffset read, WritePrefix write)
{
    uint32_t previous = read(0);
    uint32_t padded = 0;
    write(0, padded);
    for (uint32_t e = 1; e <= experts; ++e) {
        const uint32_t next = read(e);
        const uint32_t rows = next - previous;
        padded += (rows + 63U) / 64U * 64U;
        write(e, padded);
        previous = next;
    }
}

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_PAD_PREFIX_HD
