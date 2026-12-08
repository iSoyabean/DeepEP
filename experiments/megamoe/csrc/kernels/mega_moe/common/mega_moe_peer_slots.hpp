// Per-worker lists of replica transfers in deterministic peer/slot order.
#pragma once
#include "mega_moe_balance_layout.hpp"

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"

namespace MegaMoeBalance {
class PeerSlots {
public:
    __aicore__ inline void Init(GM_ADDR region, const WindowLayout& layout, uint32_t worker)
    {
        if (layout.listStride)
            scratch_ = reinterpret_cast<__gm__ uint32_t*>(region + layout.workerListsOffset + worker * layout.listStride);
    }

    __aicore__ inline void Set(uint32_t index, uint32_t value)
    {
        if (scratch_) AscendC::WriteGmByPassDCache(scratch_ + index, value);
        else local_[index] = value;
    }

    __aicore__ inline uint32_t Get(uint32_t index) const
    {
        return scratch_ ? AscendC::ReadGmByPassDCache(scratch_ + index) : local_[index];
    }

private:
    uint32_t local_[kMoonEpWorld * kMaxReplicaSlots];
    __gm__ uint32_t* scratch_ = nullptr;
};
}  // namespace MegaMoeBalance
#endif
