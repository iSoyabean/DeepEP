// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "kernel_operator.h"
#include "mega_moe_balance_layout.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

// The planner publishes one decision per rank before releasing the consumer stream.
__aicore__ inline bool Admitted(uint64_t address, uint32_t world)
{
    if (!address) return true;
    auto* status = reinterpret_cast<__gm__ int32_t*>(address);
    for (uint32_t rank = 0; rank < world; ++rank)
        if (ReadGmByPassDCache(status + rank) < 0) return false;
    return true;
}

}  // namespace MegaMoeBalance
