#pragma once
#include "mega_moe_balance_layout.hpp"
namespace MegaMoeBalance {
using namespace AscendC;
// Balance owns separate peer-arrival lines and one counter line per AIV.
// Accept a peer that has already entered the following barrier: requiring
// equality loses the preceding signal when empty work makes barriers adjacent.
// All ranks must execute publication/reduction calls in the same order.
struct NoBarrierTrace {
    __aicore__ inline void operator()(int) const {}
};
template <typename Trace = NoBarrierTrace>
__aicore__ inline void CrossRankBarrier(GM_ADDR const* regions, uint64_t counterOffset, uint32_t rank,
                                       uint32_t world, uint32_t lane, uint32_t workers, Trace trace = {})
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    trace(0);
    auto* arrivals = reinterpret_cast<__gm__ uint32_t*>(regions[rank]);
    auto* counter = reinterpret_cast<__gm__ uint32_t*>(regions[rank] + counterOffset) + lane * kReadyLineInts;
    const uint32_t next = ReadGmByPassDCache(counter) + 1U;
    if (lane >= world) trace(1);
    for (uint32_t peer = lane; peer < world; peer += workers) {
        auto* remote = reinterpret_cast<__gm__ uint32_t*>(regions[peer]) + rank * kReadyLineInts;
        WriteGmByPassDCache(remote, next);
        trace(1);
    }
    // Every lane publishes to all its peers before waiting. A wait on an
    // earlier peer cannot withhold a signal for a later one on the same lane.
    for (uint32_t peer = lane; peer < world; peer += workers) {
        while (!EpochReached(ReadGmByPassDCache(arrivals + peer * kReadyLineInts), next)) {
        }
    }
    trace(2);
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    WriteGmByPassDCache(counter, next);
    trace(3);
}

}
