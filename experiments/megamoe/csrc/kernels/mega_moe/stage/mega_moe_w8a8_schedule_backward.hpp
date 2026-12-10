// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ordinary full-K tile pipeline. Include inside MegaMoeTrainW8A8.
#pragma once

// Per-producer cache lines. GM tile outputs are disjoint and remain valid
// until the invocation drains, so a monotonic sequence needs no tile ACK.
enum PipelineFlag : uint32_t {
    G1_SEQUENCE = 0,
    ACTIVATION_DONE = 1,
    G2_SEQUENCE = 2,
    DB_SEQUENCE = 3,
    DZ_DONE = 4,
    DX_SEQUENCE = 5,
    WGRAD_READY = 6,
    DW_DONE = 7,
    DX_DP_RETURNED = 8,
    DISPATCH_ROW_READY = 9,
    DISPATCH_EXPERT_DONE = 10,
    D_WGRAD_READY = 11,
    SHARED_CUBE,
    SHARED_VECTOR,
    REPLAY_READY,
    SOURCE_PEERS_READY
};

__aicore__ inline uint64_t FusedTrain::FlagAddress(uint32_t section, uint32_t e, uint32_t worker) const
{
    // The two handshakes each need one line per Cube. Give the source-ready
    // handoff the unused second half of the per-Vector DX_DP_RETURNED section.
    if (section == SOURCE_PEERS_READY) {
        section = DX_DP_RETURNED;
        worker += GetBlockNum();
    }
    if (section >= SHARED_CUBE) {
        const uint64_t base = RowFlagCount() + uint64_t(a.experts) * (11 * VCores() + DzStripes());
        return a.pipeline + (base + (section - SHARED_CUBE) * GetBlockNum() + worker) * 64;
    }
    const uint64_t index = section == DISPATCH_ROW_READY ? uint64_t(e) * ((a.capacity + 255) / 256) + worker
                                                         : uint64_t(RowFlagCount()) +
                                                               (uint64_t(section == DISPATCH_EXPERT_DONE ? 9
                                                                         : section == D_WGRAD_READY      ? 10
                                                                                                         : section) *
                                                                    a.experts +
                                                                e) *
                                                                   VCores() +
                                                               worker;
    return a.pipeline + index * 64;
}

__aicore__ inline void FusedTrain::PublishFlag(uint32_t section, uint32_t e, uint32_t worker, uint32_t value)
{
    if constexpr (g_coreType == AIC) {
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
    } else {
        SyncFunc<HardEvent::MTE3_S>();
    }
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    MegaMoeTrainTimerFlagScope publication(timer_, true, section, e, worker, value);
#endif
    if (section == DZ_DONE && a.flexbalFastPath && DzStripes()) {
        // The striped dW1 path uses its own readiness lines. All remaining
        // consumers of DZ_DONE require every AIV producer to have retired.
        auto* ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, 0));
        AscendC::AtomicAdd(ready, int32_t(1));
        return;
    }
    WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker)), int32_t(value));
}

__aicore__ inline void FusedTrain::WaitFlagValue(uint32_t section, uint32_t e, uint32_t worker, uint32_t value)
{
    auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker));
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    // Already-ready dependencies have zero blocking time and need no interval.
    if (ReadGmByPassDCache(ptr) >= int32_t(value)) return;
    MegaMoeTrainTimerFlagScope dependency(timer_, false, section, e, worker, value);
#endif
    while (ReadGmByPassDCache(ptr) < int32_t(value)) {
        const uint64_t begin = GetSystemCycle();
        while (GetSystemCycle() - begin < 64) {
        }
    }
}

__aicore__ inline void FusedTrain::WaitWorkers(uint32_t section, uint32_t e, uint32_t count, uint32_t value)
{
    if (section == DZ_DONE && a.flexbalFastPath && DzStripes()) {
        WaitFlagValue(section, e, 0, count);
        return;
    }
    for (uint32_t worker = 0; worker < count; ++worker) WaitFlagValue(section, e, worker, value);
}

// Owner AIV0 lanes produce both dX and dP in the fused MTE path. Publish the
// same phase-1 signal as RankFence after all of those writes retire. AIV1 can
// continue owner SUM and joins all peers at the final storage-reuse fence.
__aicore__ inline void FusedTrain::FenceReturnedDxDp()
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::ALL>();
    PublishFlag(DX_DP_RETURNED, 0, worker, 1);
    WaitWorkers(DX_DP_RETURNED, 0, workers);
    for (uint32_t rank = worker; rank < a.world; rank += workers) {
        auto* send = reinterpret_cast<__gm__ int32_t*>(Peer(rank, uint64_t(a.world + a.rank) * 64));
        WriteGmByPassDCache(send, int32_t(a.generation));
    }
    for (uint32_t rank = 0; rank < a.world; ++rank) {
        auto* received = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(a.world + rank) * 64));
        while (ReadGmByPassDCache(received) < int32_t(a.generation)) {}
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

__aicore__ inline bool FusedTrain::PeerwiseSourceReady() const
{
#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t stages = MegaMoeTransport::BackwardDispatch | MegaMoeTransport::BackwardRedispatch;
    return a.shared.w1 && a.saveMode == kSaveMxFp8 && a.replaySourceX && !a.dispatchBf16 &&
           a.world <= 128 && (a.udmaStages & stages) == stages;
#else
    return false;
#endif
}

__aicore__ inline void FusedTrain::WaitReplaySource(uint32_t rank)
{
    if (rank == a.rank || !PeerwiseSourceReady()) return;
    auto& cached = sourceReady_[rank / 32];
    const uint32_t bit = 1U << (rank % 32);
    if (cached & bit) return;
    auto* signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(rank) * 64));
    while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
    }
    cached |= bit;
}

__aicore__ inline bool FusedTrain::UsesReplayRowReady(uint32_t expert) const
{
    return PeerwiseSourceReady() && (Rows(expert) + 255) / 256 <= 2 * VCores();
}

__aicore__ inline uint64_t FusedTrain::ReplayRowsReadyAddress(uint32_t expert, uint32_t group) const
{
    // Both counter bands are idle in saved-Gate/Up backward.
    return FlagAddress(group < VCores() ? G1_SEQUENCE : ACTIVATION_DONE, expert, group % VCores());
}

__aicore__ inline void FusedTrain::PublishReplayRows(uint32_t expert, uint32_t first, uint32_t count)
{
    if (!UsesReplayRowReady(expert)) return;
    while (count) {
        const uint32_t available = 256 - first % 256;
        const uint32_t rows = count < available ? count : available;
        auto* counter = reinterpret_cast<__gm__ int32_t*>(ReplayRowsReadyAddress(expert, first / 256));
        AscendC::AtomicAdd(counter, static_cast<int32_t>(rows));
        first += rows;
        count -= rows;
    }
}

__aicore__ inline void FusedTrain::WaitReplayRows(uint32_t expert, uint32_t group, uint32_t count)
{
    auto* counter = reinterpret_cast<__gm__ int32_t*>(ReplayRowsReadyAddress(expert, group));
    while (ReadGmByPassDCache(counter) < static_cast<int32_t>(count)) {
        const uint64_t begin = GetSystemCycle();
        while (GetSystemCycle() - begin < 64) {
        }
    }
}

// All Vector lanes finish publishing source dY/X and send their usual notifications.
// Only AIV1 subsequently reads peer payloads. An AIV0 may start local activation
// immediately after notifying, without participating in the AIV1 completion check.
__aicore__ inline void FusedTrain::SourceFenceForSharedReplay()
{
    MegaMoeTrainTimerWaitScope wait(timer_, MegaMoeTrainTimer::AIV_SYNC_WAIT);
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    for (uint32_t rank = VCore(); rank < a.world; rank += VCores()) {
        auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(rank, uint64_t(a.rank) * 64));
        WriteGmByPassDCache(signal, int32_t(a.generation));
    }
    if (VCore() % 2 == 0 || PeerwiseSourceReady()) return;
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    for (uint32_t rank = worker; rank < a.world; rank += workers) {
        auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(rank) * 64));
        while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
        }
    }
    PublishFlag(SOURCE_PEERS_READY, 0, worker, 1);
    WaitWorkers(SOURCE_PEERS_READY, 0, workers);
}

#include "stage/mega_moe_w8a8_dispatch_backward.hpp"

// In saved mode this cache line is free: the expert-complete flag is used only by recompute.
// A single aligned store publishes the peer-derived visit order to all three stages.
__aicore__ inline void FusedTrain::PrepareWavePlans()
{
    for (uint32_t e = VCore(); e < a.experts; e += VCores()) {
        const uint32_t m = Rows(e);
        if (!m) continue;
        const WavePlan geometry(m, a.ffn, GetBlockNum(), 0, 0);
        const uint32_t chunk = geometry.SelectChunkTiles(ExpertPeerEnds{*this, e}, a.world, 1, 0, a.ranksPerNode);
        const uint32_t selfBegin = SourceRow(e, a.rank);
        WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(FlagAddress(DISPATCH_EXPERT_DONE, e, 0)),
                            (uint64_t(selfBegin) << 32) | chunk);
    }
}

__aicore__ inline FusedTrain::WavePlan FusedTrain::LoadWavePlan(uint32_t e, uint32_t rows,
                                                                uint32_t precedingTiles) const
{
    auto slot = reinterpret_cast<__gm__ uint64_t*>(FlagAddress(DISPATCH_EXPERT_DONE, e, 0));
    uint64_t value;
    do {
        value = ReadGmByPassDCache(slot);
    } while (!value);
    return WavePlan(rows, a.ffn, GetBlockNum(), static_cast<uint32_t>(value >> 32), precedingTiles,
                    static_cast<uint32_t>(value));
}

template <class Visit>
__aicore__ inline void FusedTrain::ForEachExpertPeerRange(uint32_t expert, uint32_t worker, uint32_t workers,
                                                          const Visit& visit) const
{
    MegaMoeImpl::VisitReplayPeerRanges(
        a.world, worker, workers, [&](uint32_t source) __aicore__ { return SourceRow(expert, source); }, visit);
}

__aicore__ inline void FusedTrain::DispatchTiles()
{
    const uint32_t worker = VCore() / 2;
    const uint32_t workers = GetBlockNum();
    const uint32_t parts = (workers + a.world - 1U) / a.world;
    uint32_t ping = 0;
    SyncFunc<HardEvent::MTE3_MTE2>();
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
#ifdef DEEPEP_MEGAMOE_UDMA
    const auto qpPlan = a.dispatchQpPlan;
    const uint32_t lane = qpPlan ? uint32_t(I32(qpPlan, BackwardUdmaQueue())) : worker;
#endif
    uint32_t precedingTiles = 0;
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t m = Rows(e);
        if (a.saveMode == kSaveMxFp8) {
            if (!m) continue;
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t base = Begin(e);
            const auto transfer = [&](uint32_t row, uint32_t first, uint32_t count, bool remote) __aicore__ {
                if (timer_) timer_->SetWave(plan.WaveId(row));
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, first, count);
                DispatchDy(e, first, count, ping, remote);
                AscendC::AtomicAdd(
                    reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / plan.tileM)),
                    static_cast<int32_t>(count));
            };
            const auto transferBand = [&](uint32_t row, uint32_t first, uint32_t count, uint32_t member,
                                          uint32_t owners) __aicore__ {
                const auto band = MegaMoeImpl::GetBalancedTokenRange(count, member, owners);
                if (!band.count) return;
                first += band.start;
                const uint32_t last = first + band.count - 1U;
                const bool remote = uint32_t(I32(a.maps, uint64_t(base + first) * a.mapStride)) != a.rank ||
                                    uint32_t(I32(a.maps, uint64_t(base + last) * a.mapStride)) != a.rank;
                transfer(row, first, band.count, remote);
            };
#ifdef DEEPEP_MEGAMOE_UDMA
            if (qpPlan) {
                const uint32_t nodeFirst = a.rank / a.ranksPerNode * a.ranksPerNode;
                const uint32_t localBegin = SourceRow(e, nodeFirst);
                const uint32_t localEnd = SourceRow(e, nodeFirst + a.ranksPerNode);
                plan.ForEach<true>(lane, [&](uint32_t row, uint32_t rows, uint32_t member, uint32_t owners) __aicore__ {
                    const uint32_t teamFirst = lane - member;
                    const uint32_t prefix = uint32_t(I32(qpPlan, workers + teamFirst));
                    const uint32_t before = uint32_t(I32(qpPlan, workers + lane)) - prefix;
                    const uint32_t after = uint32_t(I32(qpPlan, workers + lane + 1U)) - prefix;
                    const uint32_t total = uint32_t(I32(qpPlan, workers + teamFirst + owners)) - prefix;
                    const auto transferRemote = [&](uint32_t first, uint32_t count) __aicore__ {
                        const uint32_t from = count * before / total;
                        const uint32_t to = count * after / total;
                        if (to > from) transfer(row, first + from, to - from, true);
                    };
                    const uint32_t end = row + rows;
                    if (localBegin == localEnd || end <= localBegin || row >= localEnd) {
                        transferRemote(row, rows);
                        return;
                    }
                    const uint32_t localFirst = row > localBegin ? row : localBegin;
                    const uint32_t localLast = end < localEnd ? end : localEnd;
                    transferRemote(row, localFirst - row);
                    transferBand(row, localFirst, localLast - localFirst, member, owners);
                    transferRemote(localLast, end - localLast);
                });
            } else
#endif
            if (a.world <= workers) {
                // Keep a source-local span per lane when each peer has dedicated AIVs.
                // Within that span service the same canonical tile order as dHp.
                for (uint32_t task = worker; task < a.world * parts; task += workers) {
                    const uint32_t source = task / parts;
                    const uint32_t begin = SourceRow(e, source), end = SourceRow(e, source + 1U);
                    const auto band = MegaMoeImpl::GetBalancedTokenRange(end - begin, task % parts, parts);
                    if (!band.count) continue;
                    const uint32_t first = begin + band.start, last = first + band.count;
                    const uint32_t firstTile = first / plan.tileM, lastTile = (last - 1U) / plan.tileM;
                    if (firstTile == lastTile) {
                        transfer(firstTile * plan.tileM, first, band.count, source != a.rank);
                        continue;
                    }
                    for (uint32_t visit = 0; visit < plan.tiles; ++visit) {
                        const uint32_t tile = (plan.pivot + plan.TileOffset(visit)) % plan.tiles;
                        if (tile < firstTile || tile > lastTile) continue;
                        const uint32_t row = tile * plan.tileM;
                        const uint32_t from = row > first ? row : first;
                        const uint32_t to = last - row < plan.tileM ? last : row + plan.tileM;
                        transfer(row, from, to - from, source != a.rank);
                    }
                }
            } else {
                plan.ForEach(worker, [&](uint32_t row, uint32_t rows, uint32_t member, uint32_t owners) __aicore__ {
                    transferBand(row, row, rows, member, owners);
                });
            }
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else {
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, m);
            ForEachExpertPeerRange(e, worker, workers, [&](uint32_t source, uint32_t first, uint32_t last) __aicore__ {
                DispatchDy(e, first, last - first, ping, source != a.rank);
            });
            PublishFlag(DISPATCH_EXPERT_DONE, e, worker, 1);
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

__aicore__ inline void FusedTrain::ReplayBeforeDispatch()
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    for (uint32_t e = 0; e < a.experts; ++e) {
        const uint32_t rows = Rows(e);
        if (rows) {
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, rows, UINT32_MAX, 256,
                                                256, 0, 0, 0x2000);
            ReplaySourceRows(worker, workers, e, true);
        }
        // Each producer advances through experts, including those with no rows.
        PublishFlag(REPLAY_READY, 0, worker, e + 1);
    }
    WaitWorkers(REPLAY_READY, 0, workers, a.experts);
}

__aicore__ inline void FusedTrain::RecomputeGateUp(bool waitForReplay)
{
    for (uint32_t e = 0; e < a.experts; ++e) {
        const uint32_t start = Begin(e), m = Rows(e);
        Scheduler scheduler(Catlass::GemmCoord{m, a.ffn, a.hidden}, Catlass::MatrixCoord{256U, 256U});
        const uint32_t jobs = scheduler.GetCoreLoops();
        if (GetBlockIdx() >= jobs) continue;
        if (waitForReplay) WaitWorkers(REPLAY_READY, 0, GetBlockNum(), e + 1);
        uint32_t sequence = 0;
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_RECOMPUTE, e, 0, m);
        for (uint32_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
            const auto coord = scheduler.GetBlockCoord(job);

            for (uint32_t half = 0; half < 2; ++half) {
                cubeGemm->Run(
                    MakeParams(Addr(a.xq + uint64_t(start) * a.hidden),
                               Addr(a.w1 + (uint64_t(e) * 2 * a.ffn + half * a.ffn) * a.hidden),
                               Addr(a.sx + uint64_t(start) * (a.hidden / 32)),
                               Addr(a.s1 + (uint64_t(e) * 2 * a.ffn + half * a.ffn) * (a.hidden / 32)),
                               Addr((half ? a.up : a.gate) + uint64_t(start) * a.ffn * 2), m, a.ffn, a.hidden),
                    job, coord.m(), coord.n());
            }
            PublishFlag(G1_SEQUENCE, e, GetBlockIdx(), ++sequence);
        }
    }
}

__aicore__ inline void FusedTrain::ComputeOutputTiles(bool backward)
{
    for (uint32_t e = 0; e < a.experts; ++e) ComputeOutputExpert(backward, e);
}

__aicore__ inline uint32_t FusedTrain::FirstDxDw2Job(uint32_t expert, bool dx) const
{
    if (!a.balanceMap) return dx ? DxStart(expert) : Dw2Start(expert);
    const uint32_t block = GetBlockIdx();
    if (!a.flexbalFastPath || (a.udmaStages && !UsesReplicaSchedule()) || GetBlockNum() != 32 ||
        a.hidden != 7168 || a.ffn != 2560) {
        return block;
    }
    // For this H/F, dW2 has 24 leftover jobs per expert. Offset the dX
    // assignment and rotate both by expert slot to distribute the remainder.
    return (block + (expert % 4U) * 8U + (dx ? 8U : 0U)) % 32U;
}

__aicore__ inline void FusedTrain::ComputeOutputExpert(bool backward, uint32_t e)
{
    WaitWorkers(backward ? DZ_DONE : ACTIVATION_DONE, e, backward ? VCores() : GetBlockNum());
    const uint32_t m = Rows(e), start = Begin(e), k = backward ? 2 * a.ffn : a.ffn;
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DX, e, 0, m);
    const uint64_t qa = (backward ? a.dzq : a.bq) + uint64_t(start) * k;
    const uint64_t sa = (backward ? a.sz : a.sb) + uint64_t(start) * (k / 32);
    const uint64_t stride = uint64_t(a.hidden) * k;
    const uint64_t qb = backward ? DgradExpert(e, 0, a.w1b, stride) : a.w2 + e * stride;
    const uint64_t sb = backward ? DgradExpert(e, 1, a.s1b, stride / 32) : a.s2 + e * (stride / 32);
    const auto params = MakeParams(Addr(qa), Addr(qb), Addr(sa), Addr(sb),
                                   Addr(a.packedY + uint64_t(start) * a.hidden * 2), m, a.hidden, k);
    Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
    const uint32_t totalJobs = scheduler.GetCoreLoops();
    uint32_t sequence = 0;
    const bool wholeRows = backward && UsesWholeDxRows();
    const bool split = wholeRows && UsesUdmaDxHalves();
    const bool replicaWeights = backward && replica_.IsReplicaSlot(e);
    uint32_t pendingJobs[8];
    uint32_t pendCnt = 0;
    // Half-row UDMA and replica weight waits need per-tile publication.
    const uint32_t dxBatch = split || replicaWeights ? 1U : Total() > 8192U ? 8U : 4U;
    const auto flushDx = [&]() __aicore__ {
        if (!pendCnt) return;
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
        for (uint32_t i = 0; i < pendCnt; ++i) {
            const auto coord = scheduler.GetBlockCoord(pendingJobs[i]);
            const uint32_t counter = 1 + (split && coord.n() >= kDxHalfTiles);
            auto* counters = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, coord.m()));
#ifdef DEEPEP_MEGAMOE_TIMER
            MegaMoeTrainTimerPassiveScope ready(split ? timer_ : nullptr, MegaMoeTrainTimer::AIC_BW_DX, e,
                                                coord.m() * 256, scheduler.GetActualBlockShape(coord).m(),
                                                coord.n() * 256, 256, 256, 0, 256, 0x4234);
#endif
            AscendC::AtomicAdd(counters + counter, int32_t(1));
        }
        pendCnt = 0;
    };
    const uint32_t firstDxJob = backward ? FirstDxDw2Job(e, true) : GetBlockIdx();
    for (uint32_t job = firstDxJob; job < totalJobs; job += GetBlockNum()) {
        if (replicaWeights) replica_.Wait(0, e, scheduler.GetBlockCoord(job).n() + 1);
        const uint32_t nextJob = job + GetBlockNum();
        cubeGemm->Run(params, job, 0xffffffffU, 0, 0xffffffffU, false, false, true);
        if (!replicaWeights && nextJob < totalJobs) {
            cubeGemm->PrefetchNext(params, nextJob, 0xffffffffU, 0, false, true, true);
        }
        if (wholeRows) {
            pendingJobs[pendCnt++] = job;
            if (pendCnt >= dxBatch) flushDx();
            continue;
        }
        // AIV senders still consume the original job stream and read its retirement flag.
        PublishFlag(backward ? DX_SEQUENCE : G2_SEQUENCE, e, firstDxJob, ++sequence);
    }
    if (backward) flushDx();
}

__aicore__ inline bool FusedTrain::SendNextDxTile(uint32_t& visit, uint32_t& sequence, bool wait)
{
    const uint32_t worker = VCore() / 2;
    while (visit < a.experts) {
        const uint32_t expert = BackwardExpert(visit);
        Scheduler scheduler(Catlass::GemmCoord{Rows(expert), a.hidden, 2 * a.ffn}, Catlass::MatrixCoord{256U, 256U});
        const uint32_t job = worker + sequence * GetBlockNum();
        if (job >= scheduler.GetCoreLoops()) {
            ++visit;
            sequence = 0;
            continue;
        }
        if (wait) {
            WaitFlagValue(DX_SEQUENCE, expert, worker, sequence + 1);
        } else if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(DX_SEQUENCE, expert, worker))) <=
                   static_cast<int32_t>(sequence)) {
            return false;
        }
        const auto coord = scheduler.GetBlockCoord(job);
        const auto shape = scheduler.GetActualBlockShape(coord);
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, coord.m() * 256,
                                            shape.m(), coord.n() * 256);
        SendTile(expert, coord.m() * 256, coord.n() * 256, shape.m(), shape.n());
        ++sequence;
        return true;
    }
    return false;
}

__aicore__ inline bool FusedTrain::SendNextDxRowGroup(uint32_t& visit, uint32_t& sequence, bool wait)
{
    const uint32_t worker = VCore() / 2;
    while (visit < a.experts) {
        const uint32_t expert = BackwardExpert(visit);
        const uint32_t row = sequence * 256, m = Rows(expert);
        if (row >= m) {
            ++visit;
            sequence = 0;
            continue;
        }
        const uint32_t rows = m - row < 256 ? m - row : 256;
        const auto band = MegaMoeImpl::GetBalancedTokenRange(rows, worker, GetBlockNum());
        if (band.count) {
            auto* counters = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, expert, sequence));
            if (UsesUdmaDxHalves()) {
                while (true) {
                    const bool lower = ReadGmByPassDCache(counters + 1) >= int32_t(kDxHalfTiles);
                    const bool upper = ReadGmByPassDCache(counters + 2) >= int32_t(kDxHalfTiles);
                    if (lower && upper) {
                        const uint32_t col = dxSentHalf_ == 1 ? kDxHalfColumns : 0;
                        const uint32_t width = dxSentHalf_ ? kDxHalfColumns : a.hidden;
                        SendDxRows(expert, row + band.start, band.count, col, width, wait);
                        dxSentHalf_ = 0;
                        break;
                    }
                    if (!dxSentHalf_ && (lower || upper)) {
                        const uint32_t col = lower ? 0 : kDxHalfColumns;
                        SendDxRows(expert, row + band.start, band.count, col, kDxHalfColumns, wait);
                        dxSentHalf_ = lower ? 1 : 2;
                        return true;
                    }
                    if (!wait) return false;
                }
            } else {
                const int32_t columns = (a.hidden + 255) / 256;
                while (ReadGmByPassDCache(counters + 1) < columns) {
                    if (!wait) return false;
                }
                SendDxRows(expert, row + band.start, band.count, 0, a.hidden, wait);
            }
        }
        ++sequence;
        return true;
    }
    return false;
}

__aicore__ inline Gemm::Params FusedTrain::MakeDw2Params(uint32_t e, uint32_t k) const
{
    const uint32_t before = PadBegin(e);
    return MakeParams(Addr(a.dt + uint64_t(before) * a.hidden), Addr(a.bt + uint64_t(before) * a.ffn),
                      Addr(a.sdt + uint64_t(before / 32) * a.hidden), Addr(a.sbt + uint64_t(before / 32) * a.ffn),
                      GradientOutput(e, 1), a.hidden, a.ffn, k);
}

__aicore__ inline bool FusedTrain::CanBorrowDw2(uint32_t visit)
{
    // The token-axis dY and Hp planes are immutable after every producer publishes.
    // This Cube owns the same output tiles when it resumes dW2 in the normal phase.
    const uint32_t jobs = ((a.hidden + 255) / 256) * ((a.ffn + 255) / 256);
    const uint32_t workers = GetBlockNum();
    while (dw2DonorVisit_ < visit) {
        const uint32_t donor = BackwardExpert(dw2DonorVisit_);
        if (dw2Job_ < jobs) {
            const uint32_t dependencies = workers + (WaitDzAtCube(donor) ? VCores() : 0U);
            while (dw2Producers_ < dependencies) {
                const bool needDz = dw2Producers_ >= workers;
                const uint32_t producer = needDz ? dw2Producers_ - workers : dw2Producers_;
                auto ready = reinterpret_cast<__gm__ int32_t*>(
                    FlagAddress(needDz ? DZ_DONE : D_WGRAD_READY, donor, producer));
                if (ReadGmByPassDCache(ready) < 1) return false;
                ++dw2Producers_;
            }
            if (Rows(donor)) return true;
        }
        ++dw2DonorVisit_;
        dw2Job_ = FirstDxDw2Job(BackwardExpert(dw2DonorVisit_), false);
        dw2Producers_ = 0;
    }
    return false;
}

__aicore__ inline bool FusedTrain::CanBorrowSharedGradient()
{
    if (!borrowShared_ || sharedGradientJob_ == MegaMoeSharedBF16::kSharedMxGradientJobs) return false;
    while (sharedProducersReady_ < GetBlockNum()) {
        auto* flag = reinterpret_cast<__gm__ int32_t*>(FlagAddress(SHARED_VECTOR, 0, sharedProducersReady_));
        if (ReadGmByPassDCache(flag) < static_cast<int32_t>(kSharedComplete)) return false;
        ++sharedProducersReady_;
    }
    return true;
}

__aicore__ inline void FusedTrain::RunSharedGradient()
{
    // Shared and routed tiles use the same L1 and event credits. Retire the
    // preceding routed tile before the full shared projection resets MMAD.
    PipeBarrier<PIPE_ALL>();
    const uint32_t job = sharedGradientJob_;
    // After each dW1, skip its paired dX projection if the row stream did it.
    sharedGradientJob_ += job % 2 ? 2 : 1;
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_MX_GRAD, 0, job, 1);
    MegaMoeSharedBF16::BackwardMxProjection(a.shared, *cubeGemm, job);
    if (sharedGradientJob_ == MegaMoeSharedBF16::kSharedMxGradientJobs)
        PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), kSharedComplete);
}

__aicore__ inline void FusedTrain::WaitDhpInput(uint32_t visit, uint32_t row, uint32_t rows)
{
    const uint32_t e = BackwardExpert(visit);
    auto ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / WavePlan::tileM));
    for (;;) {
        bool runShared = false;
        {
            MegaMoeTrainTimerPassiveScope wait(timer_, MegaMoeTrainTimer::AIC_BW_DHP_WAIT, e, row, rows);
            while (ReadGmByPassDCache(ready) < static_cast<int32_t>(rows)) {
                if (CanBorrowDw2(visit)) break;
                runShared = CanBorrowSharedGradient();
                if (runShared) break;
                const uint64_t start = GetSystemCycle();
                while (GetSystemCycle() - start < 64) {
                }
            }
        }
        if (ReadGmByPassDCache(ready) >= static_cast<int32_t>(rows)) return;
        if (runShared) {
            RunSharedGradient();
            continue;
        }
        const uint32_t donor = BackwardExpert(dw2DonorVisit_);
        const uint32_t k = (Rows(donor) + 63) / 64 * 64;
        const auto params = MakeDw2Params(donor, k);
        Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
        const auto coord = WeightBlockCoord(params.problemShape, dw2Job_), shape = scheduler.GetActualBlockShape(coord);
        MegaMoeTrainTimerPassiveScope tile(timer_, MegaMoeTrainTimer::AIC_BW_DW2, donor, coord.m() * 256, shape.m(),
                                           coord.n() * 256, 256, 256, k, shape.n());
        RunGradientJob(params, dw2Job_, donor, 1);
        if (a.balanceMap) {
            SetFlag<HardEvent::FIX_S>(7);
            WaitFlag<HardEvent::FIX_S>(7);
        }
        dw2Job_ += GetBlockNum();
    }
}

__aicore__ inline void FusedTrain::ComputeDBTiles()
{
    const uint32_t workers = GetBlockNum();
    dw2Job_ = FirstDxDw2Job(BackwardExpert(0), false);
    uint32_t precedingTiles = 0;
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t m = Rows(e);
        if (!m) continue;
        const uint64_t stride = uint64_t(a.ffn) * a.hidden;
        const auto params = MakeParams(Addr(DqData(e)), Addr(DgradExpert(e, 2, a.w2b, stride)), Addr(DqScale(e)),
                                       Addr(DgradExpert(e, 3, a.s2b, stride / 32)),
                                       Addr(a.db + uint64_t(Begin(e)) * a.ffn * 2), m, a.ffn, a.hidden);
        uint32_t sequence = 0;
        if (a.saveMode == kSaveMxFp8) {
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t cols = (a.ffn + 255) / 256;
            const uint32_t start = uint64_t(precedingTiles) * cols % workers;
            const bool replicaWeights = replica_.IsReplicaSlot(e);
            uint32_t publishedSeq = 0U;
            plan.ForEachDhpRowWithNext(
                GetBlockIdx(), cols, start,
                [&](uint32_t row, uint32_t rows, uint32_t firstCol, uint32_t, bool hasNext, uint32_t nextRow,
                    uint32_t nextCol) __aicore__ {
                    if (timer_) timer_->SetWave(plan.WaveId(row));
                     if (!replicaWeights) cubeGemm->PrefetchNext(params, 0, row / plan.tileM, firstCol, false, true);
                     WaitDhpInput(visit, row, rows);
                    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DHP, e, row, rows,
                                                        firstCol * 256);
                    for (uint32_t n = firstCol; n < cols; n += workers) {
                         if (replicaWeights) replica_.Wait(1, e, n + 1);
                        cubeGemm->Run(params, 0, row / plan.tileM, n, 0xffffffffU, false, false, true);
                         if (!replicaWeights && n + workers < cols) {
                            cubeGemm->PrefetchNext(params, 0, row / plan.tileM, n + workers, false, true, true);
                         } else if (!replicaWeights && hasNext) {
                            const uint32_t nextRows = m - nextRow < plan.tileM ? m - nextRow : plan.tileM;
                            const bool nextReady =
                                ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                                    FlagAddress(DISPATCH_ROW_READY, e, nextRow / WavePlan::tileM))) >=
                                static_cast<int32_t>(nextRows);
                            cubeGemm->PrefetchNext(params, 0, nextRow / plan.tileM, nextCol, false, true, nextReady);
                        }
                        ++sequence;
                         const uint32_t publishBatch = a.balanceMap ? 2U : 3U;
                         if (sequence == 1U || (sequence - publishedSeq) >= publishBatch) {
                            PublishFlag(DB_SEQUENCE, e, GetBlockIdx(), sequence);
                            publishedSeq = sequence;
                        }
                    }
                });
            if (sequence != publishedSeq) PublishFlag(DB_SEQUENCE, e, GetBlockIdx(), sequence);
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else {
            {
                MegaMoeTrainTimerPassiveScope wait(timer_, MegaMoeTrainTimer::AIC_BW_DHP_WAIT, e, 0, m);
                WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
            }
            Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
            const uint32_t jobs = scheduler.GetCoreLoops();
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DHP, e, 0,
                                                GetBlockIdx() < jobs ? m : 0);
            for (uint32_t job = GetBlockIdx(); job < jobs; job += workers) {
                if (a.balanceMap) replica_.Wait(1, e, scheduler.GetBlockCoord(job).n() + 1);
                cubeGemm->Run(params, job);
                PublishFlag(DB_SEQUENCE, e, GetBlockIdx(), ++sequence);
            }
        }
    }
}

__aicore__ inline void FusedTrain::ConsumeGradientTile(uint32_t e, uint32_t row, uint32_t rows, uint32_t col,
                                                       uint32_t columns)
{
    if (!rows) return;
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SWIGLU_GRAD, e, row, rows, col, 128);
    GradientTile(e, row, col, rows, columns);
    // GradientTile already drained MTE3_V(EVENT_ID4/5); dGate/dUp in [0,128K) are untouched by Store.
    // Final MTE3_S below retires both feature and token stores before DzStripeReady/DZ_DONE.
    LocalTensor<bfloat16_t> dGate{TPosition::VECIN, 0, 32768};
    LocalTensor<bfloat16_t> dUp{TPosition::VECIN, 65536, 32768};
    TokenQuantUb(dGate, columns, a.zt, a.szt, 2 * a.ffn, e, row, col, rows, columns);
    TokenQuantUb(dUp, columns, a.zt, a.szt, 2 * a.ffn, e, row, col + a.ffn, rows, columns);
    SyncFunc<HardEvent::MTE3_S>();
    if (DzStripes()) AscendC::AtomicAdd(DzStripeReady(e, col / 256), static_cast<int32_t>(rows));
}

__aicore__ inline void FusedTrain::ConsumeGradientTiles(uint32_t& combineExpert, uint32_t& combineSequence,
                                                        bool replayPerExpert)
{
    const bool prepareDyOnReplayLane = UsesReplicaSchedule() && (!UsesWholeDxRows() || UsesBackwardUdma());
    const bool retireEmptyWithoutWait = replayPerExpert && prepareDyOnReplayLane && a.balanceMap && a.flexbalFastPath &&
                                        a.shared.mxDy.data && !a.dispatchBf16;
    const uint32_t worker = VCore() / 2, sub = VCore() % 2, workers = GetBlockNum();
    uint32_t precedingTiles = 0;
    ReplayWindow prefetched;
#ifdef DEEPEP_MEGAMOE_UDMA
    const bool primeExpert =
        sub && replayPerExpert && !a.dispatchBf16 && (a.udmaStages & MegaMoeTransport::BackwardRedispatch);
#endif
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t m = Rows(e);
        if (retireEmptyWithoutWait && m == 0) {
            {
                MegaMoeTrainTimerPassiveScope retire(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, 1,
                                                     UINT32_MAX, 0, 0, 0, 0, 0x2065);
                // An empty slot has no replay or gradient payload. Still
                // advance this lane's flags, including the terminal dP fence.
                PublishFlag(DZ_DONE, e, VCore(), 1);
                if (sub == 0) {
                    PublishFlag(WGRAD_READY, e, worker, 1);
                } else {
                    PublishFlag(REPLAY_READY, 0, worker, visit + 1);
                    PublishFlag(D_WGRAD_READY, e, worker, 1);
                }
            }
            if (OwnsDxCombine()) SendNextDx(combineExpert, combineSequence, false);
            continue;
        }
        uint32_t sequence = 0;
        ReplayWindow window = prefetched;
        prefetched = {};
#ifdef DEEPEP_MEGAMOE_UDMA
        const bool early = primeExpert && m;
#else
        constexpr bool early = false;
#endif
        const auto publishReplay = [&](uint32_t replayVisit, uint32_t expert, uint32_t rows) __aicore__ {
            MegaMoeTrainTimerPassiveScope ready(early ? timer_ : nullptr, MegaMoeTrainTimer::AIV_BW_DISPATCH, expert, 0, rows,
                                                UINT32_MAX, 256, 256, 0, 0, 0x2052);
            PublishFlag(REPLAY_READY, 0, worker, replayVisit + 1);
        };
#ifdef DEEPEP_MEGAMOE_UDMA
        const auto finishReplay = [&](uint32_t replayVisit, uint32_t expert, ReplayWindow& read) __aicore__ {
            {
                MegaMoeTrainTimerPassiveScope retire(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, expert, read.first,
                                                      read.end - read.first, UINT32_MAX, 256, 256, 0, 0, 0x2051,
                                                      read.source);
                aclshmemx_udma_qp_quiet(read.source, BackwardUdmaQueue());
            }
            read.pending = false;
            PublishReplayRows(expert, read.first, read.end - read.first);
            if (!read.more) publishReplay(replayVisit, expert, Rows(expert));
        };
        const auto finishWindow = [&]() __aicore__ {
            finishReplay(visit, e, window);
            // Preserve sends normally checked after each replay batch, once its GET no longer owns the QP.
            for (uint32_t i = 0; i < window.deferredDxChecks && combineExpert < visit; ++i) {
                if (!SendNextDx(combineExpert, combineSequence, false)) break;
            }
        };
        if (early && !window.started) {
            ReplaySourceRows<true>(worker, workers, e, true, visit, &combineExpert, &combineSequence, &window);
            if (!window.pending && !window.more) publishReplay(visit, e, m);
        }
#endif
        const auto consume = [&](uint32_t row, uint32_t extent, uint32_t col, uint32_t columns) __aicore__ {
#ifdef DEEPEP_MEGAMOE_UDMA
            const bool overlapNext = prefetched.pending;
            if (window.pending && ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                                      FlagAddress(DB_SEQUENCE, e, worker))) < static_cast<int32_t>(sequence + 1))
                finishWindow();
#endif
            WaitFlagValue(DB_SEQUENCE, e, worker, ++sequence);
            const uint32_t remaining = extent > sub * 128 ? extent - sub * 128 : 0;
            ConsumeGradientTile(e, row + sub * 128, remaining < 128 ? remaining : 128, col, columns);
#ifdef DEEPEP_MEGAMOE_UDMA
            if (window.pending) finishWindow();
            // Follow the visit order while addressing each expert's canonical GM rows.
            const uint32_t nextVisit = visit + 1;
            if (nextVisit < a.experts) {
                const uint32_t nextExpert = BackwardExpert(nextVisit);
                if (overlapNext) finishReplay(nextVisit, nextExpert, prefetched);
                if (early && !window.more && !prefetched.started && PeerwiseSourceReady() && Rows(nextExpert)) {
                    prefetched.started = true;
                    ReplaySourceRows<true>(worker, workers, nextExpert, true, nextVisit, nullptr, nullptr, &prefetched);
                    if (!prefetched.pending && !prefetched.more) publishReplay(nextVisit, nextExpert, Rows(nextExpert));
                }
            }
#endif
        };
        if (a.saveMode == kSaveMxFp8 && m) {
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t cols = (a.ffn + 255) / 256;
            plan.ForEachDhpRow(worker, cols, uint64_t(precedingTiles) * cols % workers,
                               [&](uint32_t row, uint32_t extent, uint32_t firstCol, uint32_t) __aicore__ {
                                   if (timer_) timer_->SetWave(plan.WaveId(row));
                                   for (uint32_t n = firstCol; n < cols; n += workers) {
                                       const uint32_t width = a.ffn - n * 256;
                                       consume(row, extent, n * 256, width < 256 ? width : 256);
                                   }
                                   if (sub && combineExpert < visit && OwnsDxCombine()) {
                                       if (timer_) timer_->SetWave(-1);
                                       SendNextDx(combineExpert, combineSequence, false);
                                   }
                               });
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else if (m) {
            Scheduler scheduler(Catlass::GemmCoord{m, a.ffn, a.hidden}, Catlass::MatrixCoord{256U, 256U});
            for (uint32_t job = worker; job < scheduler.GetCoreLoops(); job += workers) {
                const auto c = scheduler.GetBlockCoord(job), shape = scheduler.GetActualBlockShape(c);
                consume(c.m() * 256, shape.m(), c.n() * 256, shape.n());
            }
        }
        PublishFlag(DZ_DONE, e, VCore(), 1);
        // SwiGLUGrad reads the saved activation and p. Only token-axis X
        // quantization needs the incoming BF16 rows from every replay producer.
        if (sub == 0) {
            if (replayPerExpert) {
                // The column-tile Combine lane can use the replay window to return dX.
                // AIV1 prepares token-axis dY after publishing its replay in this path.
                if (!prepareDyOnReplayLane) PrepareDExpert(e);
                if (!UsesReplayRowReady(e)) WaitWorkers(REPLAY_READY, 0, workers, visit + 1);
            }
            PrepareXExpert(e, false);
        } else {
            if (replayPerExpert) {
#ifdef DEEPEP_MEGAMOE_UDMA
                if (window.pending) finishWindow();  // No gradient tile on this lane.
#endif
                if (m && (!early || window.more)) {
                    MegaMoeTrainTimerPassiveScope replay(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, m,
                                                         UINT32_MAX, 256, 256, 0, 0, 0x2000);
                    ReplaySourceRows(worker, workers, e, true, visit, &combineExpert, &combineSequence, early ? &window : nullptr);
                }
                if (!early || window.more) publishReplay(visit, e, m);
                if (prepareDyOnReplayLane) PrepareDExpert(e);
            } else {
                PrepareDExpert(e);
            }
        }
        // Try one ready unit between experts; the blocking tail resumes at the same cursor.
        if (OwnsDxCombine()) SendNextDx(combineExpert, combineSequence, false);
    }
}

__aicore__ inline void FusedTrain::PrepareDExpert(uint32_t e)
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum(), m = Rows(e);
    if (a.saveMode == kSaveNone) {
        WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
    } else {
        for (uint32_t row = 0; row < m; row += 256) {
            const uint32_t rows = m - row < 256 ? m - row : 256;
            WaitFlagValue(DISPATCH_ROW_READY, e, row / 256, rows);
        }
    }
    if (a.dispatchBf16)
        TokenQuantRange(a.deff, a.dt, a.sdt, a.hidden, worker, workers, e);
    else
        RequantizeToken(0, 0, a.dt, a.sdt, a.hidden, worker, workers, e, true);
    // X preparation does not consume dZ. In the split path, let the Cube wait
    // for both producer sets so this lane can finish X and start the next expert.
    if (!WaitDzAtCube(e)) WaitWorkers(DZ_DONE, e, VCores());
    PublishFlag(D_WGRAD_READY, e, worker, 1);
}

// Prioritize the partial dW1s that unblock an owner. The same cursor is used
// for borrowed Cube tiles and the final drain, so no tile runs twice.
__aicore__ inline void FusedTrain::SelectDw1Expert()
{
    if (!a.balanceMap) return;
    for (;;) {
        if (dw1Expert_ == a.experts) {
            if (!priorityDw1_) return;
            priorityDw1_ = false;
            dw1Expert_ = 0;
        }
        const bool shared = dw1Expert_ >= a.experts / 2 || gradientTiles_.SharedHome(dw1Expert_);
        if (shared == priorityDw1_) return;
        ++dw1Expert_;
    }
}

__aicore__ inline uint32_t FusedTrain::FirstDw1Job() const
{
    if (!a.balanceMap) return Dw1Start(dw1Expert_);
    const uint32_t block = GetBlockIdx();
    const uint32_t tiles = ((2U * a.ffn + 255U) / 256U) * ((a.hidden + 255U) / 256U);
    if (!a.balanceMap || !a.flexbalFastPath || priorityDw1_ || dw1Expert_ >= a.experts / 2 ||
        GetBlockNum() != 32 || tiles % 32 != 16) {
        return block;
    }
    // For this tile remainder, half the Cubes receive one extra job per
    // expert. Assign it to the half with the smaller preceding K workload.
    uint32_t extraK[2]{};
    for (uint32_t e = 0; e < dw1Expert_; ++e) {
        if (!gradientTiles_.SharedHome(e)) {
            extraK[extraK[0] > extraK[1]] += (Rows(e) + 63U) / 64U;
        }
    }
    return extraK[0] > extraK[1] ? (block ^ 16U) : block;
}

// Cursor state is private to each Cube. Ready flags are immutable until the
// invocation drains; remember validated producers rather than rescanning them.
__aicore__ inline bool FusedTrain::CanRunReadyDw1Tile()
{
    while (dw1Expert_ < a.experts) {
        const uint32_t rows = Rows(dw1Expert_);
        if (rows) {
            Scheduler scheduler(Catlass::GemmCoord{2 * a.ffn, a.hidden, (rows + 63) / 64 * 64},
                                Catlass::MatrixCoord{256U, 256U});
            if (dw1Job_ < scheduler.GetCoreLoops()) {
                if (DzStripes()) {
                    const uint32_t stripe =
                        WeightBlockCoord(Catlass::GemmCoord{2 * a.ffn, a.hidden, (rows + 63) / 64 * 64}, dw1Job_).m() %
                        DzStripes();
                    if (ReadGmByPassDCache(DzStripeReady(dw1Expert_, stripe)) < static_cast<int32_t>(rows))
                        return false;
                } else {
                    while (dw1GradReady_ < VCores()) {
                        if (ReadGmByPassDCache(
                                reinterpret_cast<__gm__ int32_t*>(FlagAddress(DZ_DONE, dw1Expert_, dw1GradReady_))) < 1)
                            return false;
                        ++dw1GradReady_;
                    }
                }
                while (dw1XReady_ < GetBlockNum()) {
                    if (ReadGmByPassDCache(
                            reinterpret_cast<__gm__ int32_t*>(FlagAddress(WGRAD_READY, dw1Expert_, dw1XReady_))) < 1)
                        return false;
                    ++dw1XReady_;
                }
                return true;
            }
        }
        ++dw1Expert_;
        SelectDw1Expert();
        dw1Job_ = FirstDw1Job();
        dw1GradReady_ = 0;
        dw1XReady_ = 0;
    }
    return false;
}

__aicore__ inline Gemm::Params FusedTrain::MakeDw1Params(uint32_t expert, uint32_t k) const
{
    const uint32_t before = PadBegin(expert);
    return MakeParams(Addr(a.zt + uint64_t(before) * 2 * a.ffn), Addr(a.xt + uint64_t(before) * a.hidden),
                      Addr(a.szt + uint64_t(before / 32) * 2 * a.ffn), Addr(a.sxt + uint64_t(before / 32) * a.hidden),
                      GradientOutput(expert, 0), 2 * a.ffn, a.hidden, k);
}

__aicore__ inline void FusedTrain::RunReadyDw1Tile()
{
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    MegaMoeTrainTimerRestoreTask restoreBorrower(timer_);
#endif
    const uint32_t e = dw1Expert_, k = (Rows(e) + 63) / 64 * 64;
    uint32_t row = 0, column = 0, rows = 0, columns = 0;
    if (timer_ != nullptr) {
        Scheduler scheduler(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, Catlass::MatrixCoord{256U, 256U});
        const auto coord = WeightBlockCoord(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, dw1Job_);
        const auto shape = scheduler.GetActualBlockShape(coord);
        row = coord.m() * 256;
        column = coord.n() * 256;
        rows = shape.m();
        columns = shape.n();
    }
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, e, row, rows, column, 256, 256, k,
                                        columns);

    const auto dw1Params = MakeDw1Params(e, k);
    RunGradientJob(dw1Params, dw1Job_, e, 0);
    if (a.balanceMap) {
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
    }
    const uint32_t nextDw1Job = dw1Job_ + GetBlockNum();
    const uint32_t dw1TotalJobs = ((2U * a.ffn + 255U) / 256U) * ((a.hidden + 255U) / 256U);
    if (!a.transposeWeightGrad && nextDw1Job < dw1TotalJobs) {
        bool nextReady = true;
        if (DzStripes()) {
            const uint32_t nextStripe = WeightBlockCoord(
                Catlass::GemmCoord{2U * a.ffn, a.hidden, k}, nextDw1Job).m() % DzStripes();
            nextReady = ReadGmByPassDCache(DzStripeReady(e, nextStripe)) >= static_cast<int32_t>(Rows(e));
        }
        if (nextReady) {
            cubeGemm->PrefetchNext(dw1Params, nextDw1Job, 0xffffffffU, 0, true, true, true);
        }
    }

    dw1Job_ = nextDw1Job;
}

__aicore__ inline void FusedTrain::WaitDw2InputsWithDw1(uint32_t e)
{
    const auto waitProducers = [&](uint32_t flag, uint32_t workers) __aicore__ {
        for (uint32_t worker = 0; worker < workers; ++worker) {
            auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(flag, e, worker));
            while (ReadGmByPassDCache(ptr) < 1) {
                if (CanRunReadyDw1Tile()) {
                    RunReadyDw1Tile();
                } else {
                    const uint64_t begin = GetSystemCycle();
                    while (GetSystemCycle() - begin < 64) {
                    }
                }
            }
        }
    };
    waitProducers(D_WGRAD_READY, GetBlockNum());
    if (WaitDzAtCube(e)) waitProducers(DZ_DONE, VCores());
}

__aicore__ inline void FusedTrain::ComputeEarlyDw2()
{
    // Every Cube observes both the retired dB readers and dq/sd -> dt/sdt
    // transfers before writing dX. The split path checks the two flags separately.
    // dW2 reads separate dt/sdt: no extra all-Cube retirement fence is needed
    // when this expert's dq/sd band becomes BF16 packedY. Other bands persist.
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t rows = Rows(e);
        if (rows) {
            WaitDw2InputsWithDw1(e);
            const uint32_t k = (rows + 63) / 64 * 64;
            const uint32_t firstJob = FirstDxDw2Job(e, false);
            const bool partial = visit == dw2DonorVisit_ && dw2Job_ != firstJob;
            const uint32_t jobs = ((a.hidden + 255) / 256) * ((a.ffn + 255) / 256);
            if (visit >= dw2DonorVisit_ && (!partial || dw2Job_ < jobs)) {
                const auto params = MakeDw2Params(e, k);
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW2, e, 0, a.hidden,
                                                    static_cast<uint32_t>(-1), 256, 256, k, a.ffn);
                const uint32_t first = partial ? dw2Job_ : firstJob;
                if (!a.balanceMap) {
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER || DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD
                    cubeGemm->RunWeightRange(params, first, a.transposeWeightGrad, a.fp32WeightGrad);
#else
                    for (uint32_t job = first; job < jobs; job += GetBlockNum())
                        cubeGemm->RunWeight(params, a.transposeWeightGrad, a.fp32WeightGrad, job);
#endif
                } else {
                    for (uint32_t job = first; job < jobs; job += GetBlockNum()) RunGradientJob(params, job, e, 1);
                }
            }
        }
        // Publishing dW2 alone leaves the owner waiting for dW1 behind every
        // local dX. Service ready replica or shared-home dW1 jobs using the
        // same cursor as the opportunistic borrower and final weight phase.
        if (a.balanceMap && a.shared.mxDy.data && a.saveMode == kSaveMxFp8 && a.replaySourceX &&
            UsesReplicaSchedule() && rows && (e >= a.experts / 2 || gradientTiles_.SharedHome(e))) {
            while (priorityDw1_) {
                if (!CanRunReadyDw1Tile() || !priorityDw1_) break;
                RunReadyDw1Tile();
            }
        }
        ComputeOutputExpert(true, e);
    }
}

__aicore__ inline void FusedTrain::PrepareXExpert(uint32_t e, bool forward)
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    if (forward) {
        WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
    }

    if (a.replayRows && a.dispatchBf16) {
        TokenQuantRange(a.replayRows, a.xt, a.sxt, a.hidden, worker, workers, e);
    } else if (!a.tokenXProvided) {
        // Original three-tensor callback supplies only H-axis X.
        RequantizeToken(a.xq, a.sx, a.xt, a.sxt, a.hidden, worker, workers, e, false,
                        !forward && UsesReplayRowReady(e));
    }
    // Includes MTE3 completion, including empty/idle workers. Existing flag
    // space is per expert; backward entry clears forward's control state.
    PublishFlag(WGRAD_READY, e, worker, 1);
}

__aicore__ inline void FusedTrain::ComputeWgrad()
{
    // dX has already waited for every producer's dZ. Drain the remaining
    // disjoint output tiles in expert order, waiting once for X and once for FIX.
    for (; dw1Expert_ < a.experts; ++dw1Expert_, SelectDw1Expert(), dw1Job_ = FirstDw1Job()) {
        const uint32_t rows = Rows(dw1Expert_);
        if (!rows) continue;
        const uint32_t k = (rows + 63U) / 64U * 64U;
        Scheduler scheduler(Catlass::GemmCoord{2U * a.ffn, a.hidden, k}, Catlass::MatrixCoord{256U, 256U});
        if (dw1Job_ >= scheduler.GetCoreLoops()) continue;
        WaitWorkers(WGRAD_READY, dw1Expert_, GetBlockNum());
        const auto params = MakeDw1Params(dw1Expert_, k);
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, dw1Expert_, 0U, 2U * a.ffn);
        if (a.balanceMap && a.flexbalFastPath && !priorityDw1_ && !a.fp32WeightGrad &&
            dw1Expert_ < a.experts / 2 && !gradientTiles_.SharedHome(dw1Expert_)) {
            // Local tiles need only the FIX retirement at the end of the expert.
            // Keep the same tile order while reusing the GEMM views for the range.
            cubeGemm->RunWeightRange(params, dw1Job_, a.transposeWeightGrad, a.fp32WeightGrad);
        } else
#if DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD
        if (!a.balanceMap) {
            cubeGemm->RunWeightRange(params, dw1Job_, a.transposeWeightGrad, a.fp32WeightGrad);
            dw1Job_ = scheduler.GetCoreLoops();
        } else
#endif
        {
            for (; dw1Job_ < scheduler.GetCoreLoops(); dw1Job_ += GetBlockNum())
                RunGradientJob(params, dw1Job_, dw1Expert_, 0);
        }
    }
    SetFlag<HardEvent::FIX_S>(7);
    WaitFlag<HardEvent::FIX_S>(7);
    PublishFlag(DW_DONE, 0, GetBlockIdx(), 1);
}

__aicore__ inline void FusedTrain::ComputeSharedDhp()
{
    const auto& s = a.shared;
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS);
    if (s.recompute) MegaMoeSharedBF16::Projections(s, *cubeResource_);
    auto* ready = reinterpret_cast<__gm__ int32_t*>(s.waveFlags);
    if (!s.mxDy.data) {
        MegaMoeSharedBF16::Matmul<Row, Row, true, true>(*cubeResource_, s.dy, s.w2, s.dh, s.m, s.f, s.h, ready);
        return;
    }

    KernelGemm gemm(*cubeResource_);
    const auto params = MakeParams(Addr(s.mxDy.data), Addr(s.mxW2T.data), Addr(s.mxDy.scale),
                                   Addr(s.mxW2T.scale), Addr(s.dh), s.m, s.f, s.h);
    const uint32_t cols = (s.f + 255) / 256;
    const uint32_t total = ((s.m + 255) / 256) * cols;
    uint32_t readyGroup = UINT32_MAX;
    for (uint32_t job = GetBlockIdx(); job < total; job += GetBlockNum()) {
        const uint32_t row = job / cols;
        const uint32_t left = s.m - row * 256, rows = left < 256 ? left : 256;
        if (s.useRoutedQuantizedInput && row != readyGroup) {
            const uint32_t producerRows = s.m / VCores();
            const uint32_t first = row * 256 / producerRows;
            const uint32_t last = (row * 256 + rows - 1) / producerRows;
            MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedDyReady(row), last - first + 1);
            readyGroup = row;
        }
        MegaMoeTrainTimerPassiveScope actual(timer_, MegaMoeTrainTimer::AIC_BW_DHP, 0, row * 256,
                                            rows, job % cols, 256, 256, 0, 0, 0x4120);
        gemm.Run(params, job, row, job % cols);
        SyncFunc<HardEvent::FIX_S>();
        AscendC::AtomicAdd(ready + row * MegaMoeImpl::INT_CACHELINE, 1);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FusedTrain::PrepareSharedGradientInputs()
{
    const auto& s = a.shared;
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    if (s.quantizeBackwardTokens) {
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SHARED_TOKEN_QUANT, 0, 0, s.m);
        // The shared dHp uses H-axis dY, so this work can run while the
        // Cubes compute dHp. The final SHARED_VECTOR value publishes the token operands.
        TokenQuantRows(s.x, s.mxXToken.data, s.mxXToken.scale, s.h, worker, workers, s.m, 0, 0);
        PipeBarrier<PIPE_ALL>();
        TokenQuantRows(s.dy, s.mxDyToken.data, s.mxDyToken.scale, s.h, worker, workers, s.m, 0, 0);
        PipeBarrier<PIPE_ALL>();
    }
    const uint32_t groupRows = s.mxDy.data ? MegaMoeImpl::kMxSharedBackwardRows : MegaMoeImpl::kBf16SharedDownRows;
    const uint32_t groups = (s.m + groupRows - 1) / groupRows, columns = (s.f + 255) / 256;
    auto* dhp = reinterpret_cast<__gm__ int32_t*>(s.waveFlags);
    auto* dz = dhp + groups * MegaMoeImpl::INT_CACHELINE;
    const uint64_t size = uint64_t(s.m) * s.f;
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SHARED_SWIGLU);
    for (uint32_t group = 0; group < groups; ++group) {
        MegaMoeImpl::WaitUntilGmFlagAtLeast(dhp + group * MegaMoeImpl::INT_CACHELINE, columns);
        const uint64_t begin = uint64_t(group) * groupRows * s.f;
        const uint64_t end = begin + uint64_t(groupRows) * s.f;
        const uint64_t groupEnd = end < size ? end : size;
        const uint32_t blocks = (groupEnd - begin + 1023) / 1024;
        const uint64_t ownBegin = begin + uint64_t(blocks * worker / workers) * 1024;
        const uint64_t roundedEnd = begin + uint64_t(blocks * (worker + 1) / workers) * 1024;
        const uint64_t ownEnd = roundedEnd < groupEnd ? roundedEnd : groupEnd;
        if (ownBegin < ownEnd) {
            const uint32_t rows = (groupEnd - begin) / s.f;
            MegaMoeTrainTimerPassiveScope activation(timer_, MegaMoeTrainTimer::AIV_BW_SWIGLU_GRAD, 0,
                                                    group * groupRows, rows, UINT32_MAX, groupRows, 256, 0, 0, 0x4100);
            if (s.mxDy.data) {
                if ((ownEnd - ownBegin) % 256U == 0U && s.f % 32U == 0U) {
                    MegaMoeSharedBF16::ActivationBackwardAndQuantize(s, ownBegin, ownEnd);
                } else {
                    MegaMoeSharedBF16::Activation<true, true>(s, 0, 1, ownEnd, ownBegin);
                }
            } else {
                MegaMoeSharedBF16::Activation<true>(s, ownBegin / 1024, 1, ownEnd);
            }
        }
        SyncFunc<HardEvent::MTE3_S>();
        AscendC::AtomicAdd(dz + group * MegaMoeImpl::INT_CACHELINE, 1);
    }
    if (s.mxDy.data) {
        // Token-axis scales can span producers. Feature-axis dX can already consume ready rows.
        MegaMoeImpl::WaitUntilGmFlagAtLeast(dz + (groups - 1) * MegaMoeImpl::INT_CACHELINE, workers);
        TokenQuantRows(s.activation, s.mxActivationToken.data, s.mxActivationToken.scale, s.f, worker, workers, s.m, 0, 0);
        const uint32_t pad = (s.m + 63) / 64 * 64;
        for (uint32_t i = 0; i < 2; ++i) {
            auto dst = MegaMoeSharedBF16::Offset(s.mxDzToken, uint64_t(i) * s.f * pad);
            TokenQuantRows(s.dz + uint64_t(i) * size * 2, dst.data, dst.scale, s.f, worker, workers, s.m, 0, 0);
        }
    }
    PublishFlag(SHARED_VECTOR, 0, worker, a.balanceMap ? kSharedComplete : 1);
}

__aicore__ inline void FusedTrain::ComputeStreamedSharedGradients(KernelGemm* sharedGemm)
{
    const auto& s = a.shared;
    const uint32_t workers = GetBlockNum(), core = GetBlockIdx();
    const uint32_t groupRows = s.mxDy.data ? MegaMoeImpl::kMxSharedBackwardRows : MegaMoeImpl::kBf16SharedDownRows;
    const uint32_t groups = (s.m + groupRows - 1) / groupRows, columns = (s.h + 255) / 256;
    auto* ready = reinterpret_cast<__gm__ int32_t*>(s.waveFlags) + groups * MegaMoeImpl::INT_CACHELINE;
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_GRADS);
    if (s.mxDy.data) {
        const auto dz0 = s.mxDz;
        const auto wt0 = s.mxW1T;
        const auto p0 = MakeParams(Addr(dz0.data), Addr(wt0.data), Addr(dz0.scale), Addr(wt0.scale),
                                   Addr(s.dxGate), s.m, s.h, s.f);
        const auto dz1 = MegaMoeSharedBF16::Offset(s.mxDz, uint64_t(s.m) * s.f);
        const auto wt1 = MegaMoeSharedBF16::Offset(s.mxW1T, uint64_t(s.h) * s.f);
        const auto p1 = MakeParams(Addr(dz1.data), Addr(wt1.data), Addr(dz1.scale), Addr(wt1.scale),
                                   Addr(s.dxUp), s.m, s.h, s.f);
        const uint32_t sideTiles = groups * columns;
        const uint32_t totalDxTiles = 2U * sideTiles;
        const bool swizzleSide1 = groups >= 4U;
        auto mapDx = [&](uint32_t side, uint32_t rem) __aicore__ -> WeightTileCoord {
            if (side && swizzleSide1) {
                return SwizzleWeightTile(rem, groups, columns, 4U, false, false);
            }
            return {rem / columns, rem % columns};
        };
        uint32_t waitedRow = 0U;
        for (uint32_t job = core; job < totalDxTiles; job += workers) {
            const uint32_t side = job >= sideTiles ? 1U : 0U;
            const uint32_t rem = side ? (job - sideTiles) : job;
            const auto c = mapDx(side, rem);
            const uint32_t row = c.m;
            const uint32_t col = c.n;
            const auto& cur = side ? p1 : p0;
            if (row + 1U > waitedRow) {
                sharedGemm->PrefetchNext(cur, rem, row, col, false, true);
                for (uint32_t r = waitedRow; r <= row; ++r) {
                    MegaMoeImpl::WaitUntilGmFlagAtLeast(ready + r * MegaMoeImpl::INT_CACHELINE, workers);
                }
                waitedRow = row + 1U;
            }
            const uint32_t left = s.m - row * 256, rows = left < 256 ? left : 256;
            MegaMoeTrainTimerPassiveScope group(timer_, MegaMoeTrainTimer::AIC_BW_DX, 0, row * 256, rows, col,
                                                256, 256, 0, 0, 0x4110 + side);
            sharedGemm->Run(cur, rem, row, col, 0xffffffffU, false, false, true);
            const uint32_t next = job + workers;
            if (next < totalDxTiles) {
                const uint32_t nside = next >= sideTiles ? 1U : 0U;
                const uint32_t nrem = nside ? (next - sideTiles) : next;
                const auto nc = mapDx(nside, nrem);
                sharedGemm->PrefetchNext(nside ? p1 : p0, nrem, nc.m, nc.n, false, true,
                                         (nc.m + 1U) <= waitedRow);
            }
        }
    } else {
        for (uint32_t side = 0; side < 2; ++side) {
            MegaMoeSharedBF16::Matmul<Row, Row, true, false, true>(
                *cubeResource_, s.dz + uint64_t(side) * s.m * s.f * 2,
                s.w1 + uint64_t(side) * s.f * s.h * 2, side ? s.dxUp : s.dxGate, s.m, s.h, s.f, ready, workers);
        }
    }
    // Physical MTE uses the routed dHp waits to execute the three full-K shared dW projections.
    if (borrowShared_) return;
    if (a.balanceMap) {
        for (uint32_t lane = 0; lane < workers; ++lane) WaitFlagValue(SHARED_VECTOR, 0, lane, kSharedComplete);
    } else {
        WaitWorkers(SHARED_VECTOR, 0, workers);
    }
    // Weight gradients still reduce the complete token axis.
    if (s.mxDy.data) {
        MegaMoeSharedBF16::BackwardGradientsWithGemm<true>(s, *sharedGemm, nullptr);
    } else {
        MegaMoeSharedBF16::BackwardGradients<true>(s, *cubeResource_, nullptr);
    }
}

__aicore__ inline void FusedTrain::BackwardPipeline()
{
    if (a.shared.useRoutedQuantizedInput) {
        const auto data = reinterpret_cast<uint64_t>(Peer(a.rank, peer.xq));
        a.shared.mxDy = {data, data + uint64_t(a.maxTokens) * a.hidden};
    }
    if (a.balanceMap) {
        GM_ADDR windows[MegaMoeBalance::kMaxWorld];
        for (uint32_t rank = 0; rank < a.world; ++rank) windows[rank] = Peer(rank, 0);
        replica_.Bind(a.replica);
        replica_.weightSlotBase = a.dgradSlotBase;
        replica_.timer = timer_;
        if constexpr (g_coreType == AIV) {
            if (VCore() % 2) replica_.ResetReady(VCore() / 2);
            DataSyncBarrier<MemDsbT::ALL>();
        }
        SyncAll<false>();
        const bool prefetchOwner = a.shared.mxDy.data && a.saveMode == kSaveMxFp8 && a.replaySourceX &&
                                   UsesReplicaSchedule();
        gradientTiles_.Init(Addr(a.balanceMap), a.balanceOffset, a.experts / 2, windows, a.rank, a.world,
                            a.experts, a.hidden, a.ffn, prefetchOwner, a.fp32WeightGrad, a.transposeWeightGrad);
        if constexpr (g_coreType == AIV) {
            if (VCore() == 0) {
                GlobalTensor<int32_t> ends;
                ends.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.offsets) + 1);
                gradientTiles_.Begin(ends, true, a.capacity, a.balanceEpoch);
            }
        }
    }
    const bool shared = a.shared.w1 != 0;
    const bool replayByExpert = shared && a.saveMode == kSaveMxFp8 && a.replaySourceX;
    if (a.balanceMap && replayByExpert && a.shared.mxDy.data && UsesReplicaSchedule() &&
        Begin(a.experts / 2) < Total()) firstBackwardExpert_ = a.experts / 2;
    // Physical FlexBal slots use the legacy recompute replay handshake.
    const bool replayBeforeDispatch = a.saveMode == kSaveNone && a.replaySourceX && !a.balanceMap;
    const bool replayAfterDispatch = !replayBeforeDispatch && (a.replayRows || (a.balanceMap && a.replaySourceX));
    const bool startRecomputeEarly = a.saveMode == kSaveNone && !shared && !replayAfterDispatch;
    if constexpr (g_coreType == AIV) {
        const uint64_t flags = RowFlagCount() + uint64_t(a.experts) * (11 * VCores() + DzStripes());
        const uint32_t counterRows = a.shared.mxDy.data ? MegaMoeImpl::kMxSharedBackwardRows
                                                       : MegaMoeImpl::kBf16SharedDownRows;
        const uint64_t sharedCounters = a.balanceMap && shared
            ? (a.shared.useRoutedQuantizedInput ? 3ULL : 2ULL) * ((a.shared.m + counterRows - 1) / counterRows)
            : 0;
        Zero(a.pipeline, (flags + ((shared || replayBeforeDispatch) ? 3 * GetBlockNum() : 0) + sharedCounters) * 64);
    }
    // Once cleared, each shared producer publishes only its own cache line.
    if (shared) MegaMoeSharedBF16::Fence();
    if constexpr (g_coreType == AIV) {
        if (startRecomputeEarly) VectorPublish();
        {
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_GATHER);
            PublishDy();
        }
        if (replayByExpert) {
            SourceFenceForSharedReplay();
        } else {
            RankFence(0);
        }
        const bool splitReplicaWeights =
            a.balanceMap && replayByExpert && UsesReplicaSchedule();
        const auto pullWeights = [&](uint32_t matrix) __aicore__ {
            GM_ADDR windows[MegaMoeBalance::kMaxWorld];
            for (uint32_t r = 0; r < a.world; ++r) windows[r] = Peer(r, 0);
            if (splitReplicaWeights && PeerwiseSourceReady()) {
                // Publication on the peer's caller stream precedes its phase-0 signal.
                // This check runs on both lanes, each with its own generation cache.
                const uint32_t home = a.experts / 2;
                for (uint32_t slot = home; slot < a.experts; ++slot) {
                    const int32_t expert = I32(a.balanceMap, uint64_t(a.rank) * a.experts + slot);
                    if (expert >= 0) WaitReplaySource(static_cast<uint32_t>(expert) / home);
                }
            }
            replica_.Pull(windows, a.balanceOffset, a.rank, a.hidden, a.ffn, Addr(a.w1b), Addr(a.s1b),
                          Addr(a.w2b), Addr(a.s2b), 0, true, matrix, 16384);
        };
        // dHp needs W2.T and dY. Let its dispatch lane start as soon as W2
        // is visible. W1.T is only needed by dX, after shared grad preparation.
        if (a.balanceMap && VCore() % 2) pullWeights(splitReplicaWeights ? 1 : 2);
        if (a.saveMode == kSaveMxFp8) PrepareWavePlans();
        const uint32_t worker = VCore() / 2;
        if (VCore() % 2) {
            if (replayBeforeDispatch) {
                ReplayBeforeDispatch();
                DispatchTiles();
            } else {
                if (shared) DispatchTiles();
                if (!replayByExpert &&
                    (a.replaySourceX || (a.replayRows && (a.saveMode == kSaveNone || !a.dispatchBf16)))) {
                    PrepareRawRows(worker, GetBlockNum());
                }
                if (shared && !replayByExpert) PublishFlag(REPLAY_READY, 0, worker, 1);
            }
        } else if (shared) {
            PrepareSharedGradientInputs();
            if (splitReplicaWeights) {
                if (!PeerwiseSourceReady()) WaitWorkers(SOURCE_PEERS_READY, 0, GetBlockNum());
                pullWeights(0);
            }
        }
        if (!shared && !startRecomputeEarly) VectorPublish();
        if (!shared && !replayBeforeDispatch && VCore() % 2) DispatchTiles();
        if (shared && replayAfterDispatch && !replayByExpert)
            WaitWorkers(REPLAY_READY, 0, GetBlockNum());
        uint32_t combineExpert = 0, combineSequence = 0;
        ConsumeGradientTiles(combineExpert, combineSequence, replayByExpert);
        const bool splitOwner = a.balanceMap && gradientTiles_.sharedHomes;
        const bool ownerLane = splitOwner && !OwnsDxCombine();
        // In the fused MTE path both lanes have already published every dZ/X/dY
        // input needed by the Cubes. Assign dP to the dX lane on owner ranks so
        // its sister can continuously service newly published gradient tiles.
        const bool earlyOwner = splitOwner && replayByExpert && UsesReplicaSchedule();
        // Every DZ/X/dY consumer has published its per-expert readiness on this
        // lane. Owner dW2 depends only on the participating FIX tiles and epoch;
        // its sister lane can still be returning dX across the fabric.
        using DrainPart = MegaMoeBalance::GradientTiles::DrainPart;
        const bool assistOwner = earlyOwner && a.fp32WeightGrad &&
                                 VCores() <= MegaMoeBalance::kMaxVectorCores &&
                                 gradientTiles_.tileCount[1] >= 8 * GetBlockNum();
        MegaMoeBalance::GradientTiles::OwnerDrain drain;
        if (ownerLane) {
            gradientTiles_.StartDrain(drain, VCore() / 2, GetBlockNum(), Addr(a.dw1), Addr(a.dw2), true,
                                      assistOwner ? DrainPart::Leading : DrainPart::All);
            // Return to dP and the rank handshake as soon as every queue stalls.
            gradientTiles_.DrainReady(drain, GetBlockNum(), earlyOwner, timer_);
        }
        if (OwnsDxCombine()) {
            while (SendNextDx(combineExpert, combineSequence, true)) {
            }
#ifdef DEEPEP_MEGAMOE_UDMA
            RetireDxPut();
#endif
        }
        // Each Vector lane publishes DZ_DONE in expert order. The final
        // publication proves every dHp tile is available for the existing
        // reduction, while a different lane can still be sending dX.
        const bool splitDxAndDp = a.saveMode == kSaveMxFp8;
        if (earlyOwner ? OwnsDxCombine() : (!splitDxAndDp || !OwnsDxCombine())) {
            WaitWorkers(DZ_DONE, BackwardExpert(a.experts - 1), VCores());
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DP_REDUCE);
            // The other AIV can reduce and return dP while the sending lane drains dX.
            ComputeDp(splitDxAndDp ? VCore() / 2 : VCore(), splitDxAndDp ? GetBlockNum() : VCores());
        }

        for (uint32_t e = 0; e < a.experts; ++e)
            // A replicated empty home is initialized by SumTile from zero.
            // A separate late zero would race the early owner dW2 write.
            if (!Rows(e) && (!a.balanceMap || (e < a.experts / 2 && !gradientTiles_.SharedHome(e)))) {
                const uint64_t dw2Bytes = uint64_t(a.hidden) * a.ffn * WeightGradBytes();
                Zero(a.dw1 + 2 * e * dw2Bytes, 2 * dw2Bytes);
                Zero(a.dw2 + e * dw2Bytes, dw2Bytes);
            }

        if (earlyOwner) {
            if (!ownerLane) FenceReturnedDxDp();
        } else {
            RankFence(1);
        }
        if (ownerLane) {
            if (!earlyOwner) gradientTiles_.DrainReady(drain, GetBlockNum(), true, timer_);
        } else {
            if (shared) {
                for (uint32_t i = 0; i < GetBlockNum(); ++i) WaitFlagValue(SHARED_CUBE, 0, i, kSharedComplete);
            }
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_UNPERMUTE);
            if (splitOwner)
                CombinePipelined(true, VCore() / 2, GetBlockNum());
            else
                Combine(true);
        }
        // The final fence protects both scratch and published partials.
        // No helper may delay delivery of the dX/dP payloads to its peers.
        if (assistOwner && !ownerLane) {
            gradientTiles_.StartDrain(drain, VCore() / 2, GetBlockNum(), Addr(a.dw1), Addr(a.dw2), true,
                                      DrainPart::Trailing);
            gradientTiles_.DrainReady(drain, GetBlockNum(), true, timer_);
        }
        RankFence(2);
        WaitWorkers(DW_DONE, 0, GetBlockNum());
        VectorPublish();
    } else {
        borrowShared_ = shared && replayByExpert && a.shared.mxDy.data && a.balanceMap && UsesReplicaSchedule();
        const bool sharedUsesPersistentGemm =
            shared && a.shared.mxDy.data && !a.shared.recompute && a.saveMode == kSaveMxFp8;
        if (shared && !sharedUsesPersistentGemm) {
            ComputeSharedDhp();
            if (a.shared.mxDy.data) {
                // The local dHp GEMM has released its hard events before these gradients use them.
                KernelGemm sharedGemm(*cubeResource_);
                ComputeStreamedSharedGradients(&sharedGemm);
            } else {
                ComputeStreamedSharedGradients(nullptr);
            }
            if (!borrowShared_) PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), kSharedComplete);
        }
        KernelGemm persistentGemm(*cubeResource_);
        cubeGemm = &persistentGemm;
        if (sharedUsesPersistentGemm) {
            {
                const auto& s = a.shared;
                MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS);
                auto* ready = reinterpret_cast<__gm__ int32_t*>(s.waveFlags);
                const auto params = MakeParams(Addr(s.mxDy.data), Addr(s.mxW2T.data), Addr(s.mxDy.scale),
                                               Addr(s.mxW2T.scale), Addr(s.dh), s.m, s.f, s.h);
                const uint32_t cols = (s.f + 255) / 256;
                const uint32_t total = ((s.m + 255) / 256) * cols;
                uint32_t pRow[4];
                uint32_t pCnt = 0U;
                uint32_t readyGroup = UINT32_MAX;
                const uint32_t batchLim = total <= 96U ? 2U : 4U;
                auto flushDhp = [&]() __aicore__ {
                    if (pCnt == 0U) return;
                    SyncFunc<HardEvent::FIX_S>();
                    for (uint32_t k = 0U; k < pCnt; ++k) {
                        AscendC::AtomicAdd(ready + pRow[k] * MegaMoeImpl::INT_CACHELINE, 1);
                    }
                    pCnt = 0U;
                };
                for (uint32_t job = GetBlockIdx(); job < total; job += GetBlockNum()) {
                    const uint32_t row = job / cols;
                    const uint32_t left = s.m - row * 256, rows = left < 256 ? left : 256;
                    const uint32_t next = job + GetBlockNum();
                    if (s.useRoutedQuantizedInput && row != readyGroup) {
                        flushDhp();
                        const uint32_t producerRows = s.m / VCores();
                        const uint32_t first = row * 256 / producerRows;
                        const uint32_t last = (row * 256 + rows - 1) / producerRows;
                        MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedDyReady(row), last - first + 1);
                        readyGroup = row;
                    }
                    MegaMoeTrainTimerPassiveScope actual(timer_, MegaMoeTrainTimer::AIC_BW_DHP, 0, row * 256,
                                                        rows, job % cols, 256, 256, 0, 0, 0x4120);
                    cubeGemm->Run(params, job, row, job % cols, 0xffffffffU, false, false, true);
                    if (next < total) {
                        cubeGemm->PrefetchNext(params, next, next / cols, next % cols, false, true,
                                               !s.useRoutedQuantizedInput || next / cols == readyGroup);
                    }
                    pRow[pCnt++] = row;
                    if (pCnt >= batchLim) flushDhp();
                }
                flushDhp();
            }
            ComputeStreamedSharedGradients(&persistentGemm);
            if (!borrowShared_) PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), kSharedComplete);
        }
        if (!shared)
            CubeWait();
        else if (replayAfterDispatch && a.saveMode == kSaveNone)
            WaitWorkers(REPLAY_READY, 0, GetBlockNum());
        // Same scheduler/owner for recompute and dB; the dB sequence proves
        // the matching saved Gate/Up tile is already complete for save=none.
        if (a.saveMode == kSaveNone) RecomputeGateUp(replayBeforeDispatch);
        dw1Expert_ = 0;
        priorityDw1_ = bool(a.balanceMap);
        SelectDw1Expert();
        dw1Job_ = FirstDw1Job();
        dw1GradReady_ = 0;
        dw1XReady_ = 0;
        ComputeDBTiles();
        if (borrowShared_) {
            for (uint32_t i = sharedProducersReady_; i < GetBlockNum(); ++i)
                WaitFlagValue(SHARED_VECTOR, 0, i, kSharedComplete);
            while (sharedGradientJob_ < MegaMoeSharedBF16::kSharedMxGradientJobs) RunSharedGradient();
        }
        ComputeEarlyDw2();
        ComputeWgrad();
        CubeWait();
    }
}
