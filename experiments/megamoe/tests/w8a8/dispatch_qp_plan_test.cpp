// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
#include "w8a8_dispatch_qp_plan.hpp"
#include "kernels/mega_moe/stage/mega_moe_staged_wave_backward.hpp"

namespace {
using deepep::megamoe::BuildDispatchQpPlan;
using Wave = MegaMoeImpl::StagedBackwardWavePlan<256>;

constexpr uint32_t kRanksPerNode = 8;
constexpr uint32_t kFfn = 2560;

std::vector<int64_t> Cabinet11Weights(uint32_t workers)
{
    std::vector<int64_t> weights(workers);
    for (uint32_t i = 0; i < workers; ++i) weights[i] = i % 2 ? 1 : 3;
    return weights;
}

void CheckMapping(const std::vector<int64_t>& weights, const std::vector<int32_t>& expectedLanes)
{
    const auto qpPlan = BuildDispatchQpPlan(weights);
    const auto workers = weights.size();
    assert(qpPlan.size() == 2U * workers + 1U);
    assert(qpPlan[workers] == 0);
    std::vector<bool> seen(workers);
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const auto lane = static_cast<uint32_t>(qpPlan[worker]);
        assert(lane < workers && !seen[lane]);
        seen[lane] = true;
        if (!expectedLanes.empty()) assert(qpPlan[worker] == expectedLanes[worker]);
        assert(qpPlan[workers + lane + 1U] - qpPlan[workers + lane] == weights[worker]);
    }
}

struct PeerEnds {
    explicit PeerEnds(uint32_t world) : ends(world + 1U) {}
    std::vector<uint32_t> ends;
    uint32_t Get(uint32_t peer) const { return ends[peer + 1U]; }
};

struct RowCounts {
    std::array<uint32_t, 2> remote{};
    uint32_t mixedTiles = 0;
};

RowCounts CheckExpert(const PeerEnds& peerEnds, const std::vector<int32_t>& qpPlan, uint32_t workers,
                      uint32_t rank, uint32_t& precedingTiles)
{
    const uint32_t nodeFirst = rank / kRanksPerNode * kRanksPerNode;
    const uint32_t localBegin = peerEnds.ends[nodeFirst];
    const uint32_t localEnd = peerEnds.ends[nodeFirst + kRanksPerNode];
    const uint32_t rows = peerEnds.ends.back();
    const Wave geometry(rows, kFfn, workers, 0, 0);
    const auto world = static_cast<uint32_t>(peerEnds.ends.size() - 1U);
    const uint32_t chunk = geometry.SelectChunkTiles(peerEnds, world, 1, 0, kRanksPerNode);
    const Wave wave(rows, kFfn, workers, peerEnds.ends[rank], precedingTiles, chunk);
    precedingTiles += wave.tiles;

    RowCounts counts;
    std::vector<bool> visited(rows), mixed(wave.tiles);
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const uint32_t lane = qpPlan[worker];
        wave.ForEach<true>(lane, [&](uint32_t row, uint32_t extent, uint32_t member, uint32_t owners) {
            assert(member < owners && lane >= member && lane - member + owners <= workers);
            const uint32_t teamFirst = lane - member;
            const uint32_t prefix = qpPlan[workers + teamFirst];
            const uint32_t before = qpPlan[workers + lane] - prefix;
            const uint32_t after = qpPlan[workers + lane + 1U] - prefix;
            const uint32_t total = qpPlan[workers + teamFirst + owners] - prefix;
            assert(before < after && after <= total);

            const uint32_t end = row + extent;
            const auto mark = [&](uint32_t first, uint32_t last, bool remote) {
                assert(row <= first && first <= last && last <= end && end <= rows);
                for (uint32_t i = first; i < last; ++i) {
                    assert(!visited[i] && remote == (i < localBegin || i >= localEnd));
                    visited[i] = true;
                    if (remote) ++counts.remote[worker % 2];
                }
            };
            // Reproduce the three canonical ranges consumed by the device dispatch.
            const auto markRemote = [&](uint32_t first, uint32_t count) {
                mark(first + count * before / total, first + count * after / total, true);
            };
            if (localBegin == localEnd || end <= localBegin || row >= localEnd) {
                markRemote(row, extent);
                return;
            }
            const uint32_t localFirst = std::max(row, localBegin);
            const uint32_t localLast = std::min(end, localEnd);
            mixed[row / Wave::tileM] = row != localFirst || localLast != end;
            const auto band = MegaMoeImpl::GetBalancedTokenRange(localLast - localFirst, member, owners);
            markRemote(row, localFirst - row);
            mark(localFirst + band.start, localFirst + band.start + band.count, false);
            markRemote(localLast, end - localLast);
        });
    }
    assert(std::all_of(visited.begin(), visited.end(), [](bool value) { return value; }));
    assert(counts.remote[0] + counts.remote[1] == rows - (localEnd - localBegin));
    counts.mixedTiles = static_cast<uint32_t>(std::count(mixed.begin(), mixed.end(), true));
    return counts;
}

void CheckWaveCoverage(uint32_t world, uint32_t workers, uint32_t experts)
{
    const auto weights = Cabinet11Weights(workers);
    const auto qpPlan = BuildDispatchQpPlan(weights);
    for (uint32_t worker = 0; worker < workers; ++worker)
        assert(qpPlan[worker] == static_cast<int32_t>(worker));
    const uint32_t rowsPerPeer = 32768U / (experts * world);
    PeerEnds balanced(world);
    for (uint32_t peer = 0; peer < world; ++peer)
        balanced.ends[peer + 1U] = (peer + 1U) * rowsPerPeer;

    for (uint32_t rank = 0; rank < world; ++rank) {
        uint32_t precedingTiles = 0;
        RowCounts group;
        for (uint32_t expert = 0; expert < experts; ++expert) {
            const auto counts = CheckExpert(balanced, qpPlan, workers, rank, precedingTiles);
            assert(!counts.mixedTiles);
            for (uint32_t i = 0; i < 2; ++i) group.remote[i] += counts.remote[i];
        }
        assert(group.remote[0] + group.remote[1] == 32768U * (world - kRanksPerNode) / world);
        assert(group.remote[0] > 2U * group.remote[1]);
        if (world == 64 && workers == 32 && experts == 4 && rank == 56) {
            // Captured whole-model rank 56 has four 8192-row experts with this map.
            assert(group.remote[0] == 21309U && group.remote[1] == 7363U);
        }
    }
}
}  // namespace

int main()
{
    assert(BuildDispatchQpPlan({}).empty());
    assert(BuildDispatchQpPlan({1}).empty());
    assert(BuildDispatchQpPlan({3, 3, 3, 3}).empty());
    CheckMapping({3, 1, 3, 1}, {0, 1, 2, 3});
    CheckMapping({3, 3, 1, 1}, {0, 2, 1, 3});
    CheckMapping({6, 3, 2, 1, 4}, {0, 4, 3, 1, 2});
    for (uint32_t world : {64U, 128U}) {
        for (uint32_t workers : {28U, 32U, 36U}) {
            for (uint32_t experts : {4U, 8U}) CheckWaveCoverage(world, workers, experts);

            uint32_t precedingTiles = 3;
            PeerEnds ragged(world);
            for (uint32_t peer = 0; peer < world; ++peer)
                ragged.ends[peer + 1U] = ragged.ends[peer] + (peer % 5 ? (peer * 31U % 131U + 1U) : 0U);
            auto weights = Cabinet11Weights(workers);
            weights[0] = 7;
            weights[1] = 2;
            const auto qpPlan = BuildDispatchQpPlan(weights);
            const auto mixed = CheckExpert(ragged, qpPlan, workers, 35, precedingTiles);
            assert(mixed.mixedTiles > 0);

            PeerEnds absentLocal(world);
            for (uint32_t peer = 0; peer < world; ++peer)
                absentLocal.ends[peer + 1U] = absentLocal.ends[peer] + (peer / kRanksPerNode == 4 ? 0U : 29U);
            const auto remoteOnly = CheckExpert(absentLocal, qpPlan, workers, 35, precedingTiles);
            assert(!remoteOnly.mixedTiles);
        }
    }

    std::cout << "PASS QP mapping and EP64/EP128 Wave row coverage\n";
}
