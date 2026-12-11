// Copyright (c) 2026, FlexBal contributors
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>

#include "kernels/mega_moe/common/mega_moe_w8a8_dz_ready.hpp"

namespace {
using namespace MegaMoeTrainW8A8;
using Flags = std::array<int32_t, 72>;

bool ReachAll(ProducerReadyLines lines, const Flags& observed)
{
    for (uint32_t i = 0; i < lines.count; ++i) {
        if (!lines.Reached(observed[i])) return false;
    }
    return true;
}

bool Dw2Ready(uint32_t expert, bool aggregate, int64_t launchedBlocks, const Flags& dy, const Flags& dz)
{
    const auto dyLines = Dw2DyReadyLines(launchedBlocks);
    return ReachAll(dyLines, dy) && ReachAll(Dw2DzDoneLines(expert, aggregate, 2 * dyLines.count), dz);
}

bool ContinueBorrow(uint32_t expert, bool aggregate, uint32_t workers, const Flags& dy, const Flags& dz,
                    uint32_t& cursor)
{
    const auto lines = Dw2DzDoneLines(expert, aggregate, 2 * workers);
    while (cursor < workers + lines.count) {
        const bool isDz = cursor >= workers;
        if (isDz ? !lines.Reached(dz[cursor - workers]) : dy[cursor] < 1) return false;
        ++cursor;
    }
    return true;
}

void Check(uint32_t workers, bool fastPath, uint32_t stripes)
{
    const int64_t launchedBlocks = workers;
    const auto dyLines = Dw2DyReadyLines(launchedBlocks);
    assert(dyLines.count == workers && dyLines.required == 1);
    const auto vectors = 2 * workers;
    const auto aggregate = AggregatesDzDone(fastPath, stripes);
    const auto lines = DzDoneLines(aggregate, vectors);
    assert(lines.count == (aggregate ? 1U : vectors));
    assert(lines.required == (aggregate ? static_cast<int32_t>(vectors) : 1));

    Flags dy{}, dz{};
    dy.fill(1);
    // In the aggregated layout only line 0 is ever written. In the ordinary
    // layout a long-complete line 0 does not cover the absent final producer.
    const uint32_t finalDzLine = aggregate ? 0U : vectors - 1;
    for (uint32_t i = 0; i < lines.count; ++i) dz[i] = lines.required;
    dz[finalDzLine] = lines.required - 1;
    assert(!Dw2Ready(0, aggregate, launchedBlocks, dy, dz));
    uint32_t cursor = 0;
    assert(!ContinueBorrow(0, aggregate, workers, dy, dz, cursor));
    assert(cursor == workers + finalDzLine);
    // The poll must remain on the missing line across retries.
    assert(!ContinueBorrow(0, aggregate, workers, dy, dz, cursor));
    assert(cursor == workers + finalDzLine);
    assert(ReachAll(Dw2DzDoneLines(8, aggregate, vectors), dz));
    assert(Dw2Ready(8, aggregate, launchedBlocks, dy, dz));

    dz[finalDzLine] = lines.required;
    assert(Dw2Ready(0, aggregate, launchedBlocks, dy, dz));
    assert(ContinueBorrow(0, aggregate, workers, dy, dz, cursor));
    assert(cursor == workers + lines.count);

    dy[workers - 1] = 0;
    for (uint32_t expert : {0U, 1U, 8U, 31U, 63U}) {
        cursor = 0;
        assert(!Dw2Ready(expert, aggregate, launchedBlocks, dy, dz));
        assert(!ContinueBorrow(expert, aggregate, workers, dy, dz, cursor));
        assert(cursor == workers - 1);
    }
}

}  // namespace

int main()
{
    static_assert(WaitDzAtCube(0) && !WaitDzAtCube(1) && !WaitDzAtCube(8));
    for (uint32_t workers : {1U, 28U, 32U, 36U}) {
        // None/unaligned F, F1536, Pangu F1792 and F2560. The flag layout
        // uses the local worker count and never assumes a group size or rank.
        for (uint32_t stripes : {0U, 6U, 7U, 10U}) {
            Check(workers, false, stripes);
            Check(workers, true, stripes);
        }
    }
    std::cout << "Aggregated and per-lane dZ readiness passed for blocking and borrowed dW2\n";
}
