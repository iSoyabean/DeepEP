// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"

namespace {

enum Action { Enter, WriteActive, PublishPhase0, PublishTile, Collect, TryDrain, Retire };

// Model two ranks after the Owner has published all of its gradient inputs.
// The helper has no input or weight dependency into that Owner. Phase 0 and
// the tile are separate signals and each generation reuses the same window.
struct RaceCounts {
    int omitted = 0;
    int waitedForEmpty = 0;
    int completed = 0;
};

RaceCounts CheckSchedules(bool oldActive, bool nextActive, bool needAcquire, bool hasReplica)
{
    constexpr uint64_t epoch = 17;
    std::array<Action, 7> order{Enter, WriteActive, PublishPhase0, PublishTile, Collect, TryDrain, Retire};
    RaceCounts answer;
    do {
        const auto position = [&](Action action) { return std::find(order.begin(), order.end(), action); };
        if (position(Enter) > position(WriteActive) || position(WriteActive) > position(PublishPhase0) ||
            position(PublishPhase0) > position(PublishTile) || position(Collect) > position(TryDrain) ||
            position(Retire) != order.end() - 1) continue;
        uint64_t activeEpoch = epoch - 1, phase0 = epoch - 1, tile = epoch - 1;
        bool active = oldActive, collected = false, remote = false, drained = false;
        for (Action action : order) {
            switch (action) {
                case Enter: activeEpoch = epoch; break;
                case WriteActive: active = nextActive; break;
                case PublishPhase0: phase0 = epoch; break;
                case PublishTile: if (nextActive) tile = epoch; break;
                case Collect:
                    if (hasReplica && needAcquire && phase0 != epoch) break;
                    collected = true;
                    remote = hasReplica && active;
                    break;
                case TryDrain:
                    drained = collected && (!remote || tile == epoch);
                    break;
                case Retire:
                    assert(phase0 <= activeEpoch);
                    break;
            }
        }
        // A blocked Collect and a tile wait both continue at the same point
        // after the helper publishes. All events before Retire have executed.
        if (!collected) remote = hasReplica && active;
        if (!drained && (!remote || tile == epoch)) drained = true;
        answer.omitted += drained && hasReplica && nextActive && !remote;
        answer.waitedForEmpty += !drained && remote && !nextActive;
        answer.completed += drained;
    } while (std::next_permutation(order.begin(), order.end()));
    return answer;
}

}  // namespace

int main()
{
    assert(CheckSchedules(false, true, false, true).omitted > 0);
    assert(CheckSchedules(true, false, false, true).waitedForEmpty > 0);
    assert(CheckSchedules(true, false, false, false).waitedForEmpty == 0);
    for (bool before : {false, true}) {
        for (bool after : {false, true}) {
            const auto result = CheckSchedules(before, after, true, true);
            assert(result.completed == 15);
            assert(result.omitted == 0 && result.waitedForEmpty == 0);
        }
    }
    static_assert(MegaMoeBalance::kMaxWorld == 128);
}
