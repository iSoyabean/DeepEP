#pragma once

#include <cstdlib>
#include <string_view>
#ifdef DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER
#include <atomic>
#endif
#include "shmem.h"

namespace deepep::megamoe::bench {
#ifdef DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER
// Autograd can issue backward on a worker thread in the same rank process.
inline std::atomic_bool enabled{false};
#endif

inline void AlignLaunch(aclrtStream stream, bool training = true)
{
    const char* value = training ? std::getenv("DEEPEP_MEGAMOE_LAUNCH_BARRIER") : nullptr;
    bool align = value != nullptr && (std::string_view(value) == "1" || std::string_view(value) == "ON");
#ifdef DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER
    align = align || enabled.load(std::memory_order_relaxed);
#endif
    if (align) aclshmemx_barrier_all_on_stream(stream);
}
}  // namespace deepep::megamoe::bench
