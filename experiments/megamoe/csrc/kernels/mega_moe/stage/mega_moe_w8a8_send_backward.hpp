// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Included inside MegaMoeTrainW8A8 after FusedTrain is declared. The producer has already published
// the completed GM output tile; no Cube acknowledgement is required because
// packedY retains all tiles until the invocation's communication drain.
#pragma once

#ifdef DEEPEP_MEGAMOE_UDMA
__aicore__ inline void FusedTrain::RetireDxPut()
{
    if (pendingDxPeer_ < 0) return;
#ifdef DEEPEP_MEGAMOE_TIMER
    MegaMoeTrainTimerPassiveScope retire(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE_WAIT, pendingDxExpert_,
                                         pendingDxRow_, pendingDxRows_, UINT32_MAX, 256, 256, 0, 0, 0x4231,
                                         pendingDxPeer_);
#endif
    aclshmemx_udma_qp_quiet(pendingDxPeer_, VCore() / 2);
    pendingDxPeer_ = -1;
}
#endif

__aicore__ inline void FusedTrain::SendDxRows(uint32_t expert, uint32_t row, uint32_t rows, bool drain)
{
    const uint32_t start = Begin(expert) + row;
    const uint32_t rowBytes = a.hidden * sizeof(bfloat16_t);
    const auto src = Addr(a.packedY + uint64_t(start) * rowBytes);
    auto record = [&](uint32_t row, uint32_t field)
                      __aicore__ { return uint32_t(I32(a.maps, uint64_t(start + row) * a.mapStride + field)); };
    const auto slot = [&](uint32_t row) __aicore__ { return uint64_t(record(row, 1)) * a.topk + record(row, 2); };
    for (uint32_t first = 0; first < rows;) {
        const uint32_t target = record(first, 0);
        uint32_t end = first + 1;
        while (end < rows && record(end, 0) == target) ++end;
#ifdef DEEPEP_MEGAMOE_UDMA
        if (target != a.rank && (a.udmaStages & MegaMoeTransport::BackwardCombine)) {
            RetireDxPut();
            LocalTensor<uint8_t> wqe{TPosition::VECIN, 136 * 1024, 8 * 64};
            MegaMoeTrainTimerPassiveScope submit(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, row + first,
                                                 end - first, UINT32_MAX, 256, 256, 0, 0, 0x4230, target);
            MegaMoeUrma::PutIndexedRows<false>(Peer(a.rank, peer.result), src + uint64_t(first) * rowBytes, end - first, rowBytes, target,
                                        VCore() / 2, reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr()), EVENT_ID3,
                                        [&](uint32_t i) __aicore__ { return slot(first + i); });
            pendingDxPeer_ = target;
#ifdef DEEPEP_MEGAMOE_TIMER
            pendingDxExpert_ = expert;
            pendingDxRow_ = row + first;
            pendingDxRows_ = end - first;
#endif
        } else
#endif
        {
            const auto dst = Peer(target, peer.result);
            MegaMoeTrainTimerPassiveScope local(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, row + first,
                                                end - first, UINT32_MAX, 256, 256, 0, 0, target == a.rank ? 0x4232 : 0x4233, target);
            constexpr uint32_t slotBytes = 16 * 1024;
            const bool crossNode = a.ranksPerNode && target / a.ranksPerNode != a.rank / a.ranksPerNode;
            if (drain && crossNode && end - first > 1 && rowBytes <= slotBytes && rowBytes % 32 == 0) {
                GlobalTensor<uint8_t> input, output;
                input.SetGlobalBuffer(src);
                output.SetGlobalBuffer(dst);
                input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                const DataCopyExtParams copyParams{1, rowBytes, 0, 0, 0};
                const DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};

                // Borrow UB [0, 32 KiB) only for this peer segment. Finish
                // accesses by the previous stage before queuing the first load.
                SyncFunc<HardEvent::S_MTE2>();
                SyncFunc<HardEvent::V_MTE2>();
                SyncFunc<HardEvent::MTE3_MTE2>();
                for (uint32_t i = first; i < end; ++i) {
                    const uint32_t rowInSegment = i - first;
                    const uint32_t buffer = rowInSegment % 2;
                    const auto event = buffer ? EVENT_ID1 : EVENT_ID0;
                    LocalTensor<uint8_t> rowUb{TPosition::VECIN, buffer * slotBytes, slotBytes};
                    if (rowInSegment >= 2) WaitFlag<HardEvent::MTE3_MTE2>(event);
                    DataCopyPad(rowUb, input[uint64_t(i) * rowBytes], copyParams, padding);
                    SetFlag<HardEvent::MTE2_MTE3>(event);
                    WaitFlag<HardEvent::MTE2_MTE3>(event);
                    DataCopyPad(output[slot(i) * rowBytes], rowUb, copyParams);
                    SetFlag<HardEvent::MTE3_MTE2>(event);
                }
                // Both slots were used. Consume both events before releasing
                // the UB to replay or activation, and retain actual send completion.
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                SyncFunc<HardEvent::MTE3_S>();
            } else {
                for (uint32_t i = first; i < end; ++i)
                    Copy(reinterpret_cast<uint64_t>(dst) + slot(i) * rowBytes,
                         reinterpret_cast<uint64_t>(src) + uint64_t(i) * rowBytes, rowBytes);
            }
        }
        first = end;
    }
}

__aicore__ inline void FusedTrain::SendDpRows(uint32_t start, uint32_t rows, LocalTensor<float> sums)
{
    LocalTensor<int32_t> maps{TPosition::VECIN, 131072, 8 * 8};
    LocalTensor<bfloat16_t> compact{TPosition::VECOUT, 135168, 32};
    LocalTensor<uint16_t> padded{TPosition::VECOUT, 135680, 128};
    GlobalTensor<int32_t> mapSource;
    mapSource.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps) + uint64_t(start) * a.mapStride);
    mapSource.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    SyncFunc<HardEvent::S_MTE2>();
    DataCopyPad(maps, mapSource, DataCopyExtParams{1, rows * a.mapStride * 4U, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    SyncFunc<HardEvent::MTE2_S>();

    if (a.topkWeightType) {
        // Each short DMA still consumes one padded 32-byte source row.
        // Preserve the FP32 sum; never narrow dp through the BF16 buffer.
        LocalTensor<float> paddedFp32{TPosition::VECOUT, 135680, 64};
        for (uint32_t row = 0; row < rows; ++row) paddedFp32.SetValue(row * 8U, sums.GetValue(row));
        SyncFunc<HardEvent::S_MTE3>();
        uint32_t lastRank = 0xffffffffU;
        uint64_t remoteBase = 0;
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t rank = maps.GetValue(row * a.mapStride);
            if (rank != lastRank) {
                remoteBase = reinterpret_cast<uint64_t>(Peer(rank, 0));
                lastRank = rank;
            }
            const uint64_t route =
                uint64_t(maps.GetValue(row * a.mapStride + 1U)) * a.topk + maps.GetValue(row * a.mapStride + 2U);
            GlobalTensor<float> target;
            target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(remoteBase + peer.dp + route * 4U));
            target.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(target, paddedFp32[row * 8U], DataCopyExtParams{1, 4, 0, 0, 0});
        }
        SyncFunc<HardEvent::MTE3_S>();
        return;
    }
    SyncFunc<HardEvent::S_V>();
    Cast(compact, sums, RoundMode::CAST_RINT, rows);
    SyncFunc<HardEvent::V_S>();
    auto raw = compact.ReinterpretCast<uint16_t>();
    for (uint32_t row = 0; row < rows; ++row) padded.SetValue(row * 16U, raw.GetValue(row));
    SyncFunc<HardEvent::S_MTE3>();

    uint32_t lastRank = 0xffffffffU;
    uint64_t remoteBase = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t rank = maps.GetValue(row * a.mapStride);
        if (rank != lastRank) {
            remoteBase = reinterpret_cast<uint64_t>(Peer(rank, 0));
            lastRank = rank;
        }
        const uint32_t token = maps.GetValue(row * a.mapStride + 1U);
        const uint32_t slot = maps.GetValue(row * a.mapStride + 2U);
        const uint64_t route = uint64_t(token) * a.topk + slot;
        GlobalTensor<uint16_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(remoteBase + peer.dp + route * 2U));
        target.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(target, padded[row * 16U], DataCopyExtParams{1, 2, 0, 0, 0});
    }
    SyncFunc<HardEvent::MTE3_S>();
}
