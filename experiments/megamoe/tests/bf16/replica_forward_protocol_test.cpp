// Copyright (c) 2026, DeepEP contributors.

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_replica_forward.hpp"

using namespace MegaMoeReplicaForward;

// Randomize worker progress and check the payload at the instant the final
// worker releases a stripe, including both separated Gate and Up bands.
static void CheckCopyProgress(uint32_t workers, uint32_t first, uint32_t hidden, uint32_t ffn)
{
    constexpr uint32_t slots = 5, home = 2;
    const int32_t map[slots] = {0, 1, 7, -1, 4};
    std::mt19937 rng(20261201U + first + workers);
    for (uint32_t matrix = 0; matrix < 2; ++matrix) {
        std::vector<CopyCursor> cursors;
        for (uint32_t worker = 0; worker < workers; ++worker)
            cursors.emplace_back(slots, first, worker, workers, hidden, ffn, matrix);
        const auto columns = matrix ? hidden : ffn, depth = matrix ? ffn : hidden;
        const uint32_t stripes = (columns + kStripeColumns - 1) / kStripeColumns;
        using Segment = std::pair<uint64_t, uint32_t>;
        std::vector<std::vector<Segment>> writes(slots * stripes);
        std::vector<uint32_t> arrivals(slots * stripes);
        while (std::any_of(cursors.begin(), cursors.end(), [](const auto& c) { return c.Pending(); })) {
            auto& c = cursors[rng() % workers];
            if (!c.Pending()) continue;
            const auto slot = c.Slot();
            if (slot < home || map[slot] < 0) { c.AdvanceMatrix(); continue; }
            const auto key = slot * stripes + c.stripe;
            if (c.Count()) {
                assert(c.Count() <= kCopyElements);
                writes[key].emplace_back(c.Offset(), c.Count());
                c.AdvanceChunk();
            }
            if (c.Count()) continue;
            if (++arrivals[key] == workers) {
                auto& segments = writes[key];
                std::sort(segments.begin(), segments.end());
                size_t i = 0;
                for (uint32_t half = 0; half < (matrix ? 1U : 2U); ++half) {
                    uint64_t begin = (uint64_t(half) * columns + c.stripe * kStripeColumns) * depth;
                    const uint64_t end = begin + uint64_t(std::min(kStripeColumns, columns - c.stripe * kStripeColumns)) * depth;
                    while (begin < end) {
                        assert(i < segments.size() && segments[i].first == begin);
                        begin += segments[i++].second;
                    }
                    assert(begin == end);
                }
                assert(i == segments.size());
            }
            c.AdvanceStripe();
        }
        for (uint32_t slot = 0; slot < slots; ++slot)
            for (uint32_t stripe = 0; stripe < stripes; ++stripe)
                assert(arrivals[slot * stripes + stripe] == ((slot >= home && map[slot] >= 0) ? workers : 0U));
    }
}

int main()
{
    static_assert(CopyUbBase(7168) == 60 * 1024);
    static_assert(ScratchFits(7168, 8, 64));
    static_assert(ScratchFits(7168, 32, 4) && ScratchFits(7168, 64, 2));
    static_assert(!ScratchFits(7168, 384, 64));
    static_assert(!ScratchFits(7168, 512, 64));  // MetadataUbBase subtraction must not wrap open the gate.
    static_assert(MegaMoeBF16Impl::Wave::ScratchFits(29952, 8, 64));
    static_assert(!ScratchFits(29952, 8, 64));   // Original buffers fit, but the extra copy buffer does not.
    for (uint32_t workers : {1U, 2U, 7U, 36U}) {
        for (uint32_t first : {0U, 2U, 4U}) {
            CheckCopyProgress(workers, first, 256, 256);
            CheckCopyProgress(workers, first, 7168, 2048);
            CheckCopyProgress(workers, first, 257, 263);  // Uneven chunk tail for the generic cursor.
        }
    }
    for (uint32_t workers : {1U, 7U, 24U, 32U}) {
        for (uint32_t bytes : {32U, 17U * 32U, 768U * 256U * 2U, 7168U * 256U * 2U}) {
            uint32_t cursor = 0, minimum = bytes, maximum = 0;
            for (uint32_t worker = 0; worker < workers; ++worker) {
                const auto slice = SplitWeightGet(bytes, worker, workers);
                assert(slice.offset == cursor && slice.bytes % 32U == 0U);
                cursor += slice.bytes;
                minimum = std::min(minimum, slice.bytes);
                maximum = std::max(maximum, slice.bytes);
            }
            assert(cursor == bytes && maximum - minimum <= 32U);
        }
    }
    CopyCursor empty(0, 0, 0, 0, 0, 0, 0);
    assert(!empty.Pending());
    std::cout << "PASS replica copy: disjoint coverage, publication, rotation and bounded progress\n";
}
