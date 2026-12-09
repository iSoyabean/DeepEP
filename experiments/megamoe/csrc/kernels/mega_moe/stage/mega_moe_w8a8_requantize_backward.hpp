// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Received feature-oriented FP8 -> BF16 UB -> token-oriented FP8.
#pragma once

template <uint32_t TileRows, uint32_t TileColumns>
__aicore__ inline void FusedTrain::RequantizeTokenTiles(uint64_t input, uint64_t inputScale, uint64_t output,
                                                        uint64_t outputScale, uint32_t width, uint32_t worker,
                                                        uint32_t workers, uint32_t expert, bool gradient, bool waitReplay)
{
    if (!workers || worker >= workers) return;
    constexpr bool wide = TileColumns > 128;
    constexpr uint32_t tileElements = TileRows * TileColumns;
    constexpr uint32_t scaleOffset = wide ? tileElements : 32768;
    constexpr uint32_t decodedOffset = wide ? scaleOffset + TileRows * 32 : 65536;
    constexpr uint32_t transposeOffset = decodedOffset + tileElements * sizeof(bfloat16_t);
    constexpr uint32_t quantOffset = transposeOffset + tileElements * sizeof(uint16_t);
    using Layout = std::conditional_t<wide, SinglePlaneQuantUbLayout<TileColumns, TileRows, quantOffset>,
                                      SavedGateUpQuantUbLayout>;
    static_assert(tileElements <= scaleOffset && scaleOffset + TileRows * 32 <= decodedOffset);
    static_assert(quantOffset <= Layout::gateData && Layout::totalBytes <= Catlass::Arch::Ascend950::UB_SIZE);
    MegaMoeTrainW8A8Vec::TrainMxQuantWithLayout<Layout, !wide> tokenQuant;
    const bool prefetch = gradient && a.flexbalFastPath && !waitReplay;
    LocalTensor<int8_t> data{TPosition::VECIN, 0, tileElements};
    // Short per-row scale DMA occupies one 32-byte UB block per row.
    LocalTensor<int8_t> scales{TPosition::VECIN, scaleOffset, TileRows * 32};
    LocalTensor<bfloat16_t> bf{TPosition::VECCALC, decodedOffset, tileElements};
    // The overlapped path keeps the transpose disjoint from the FP8 input.
    LocalTensor<uint16_t> transposed{TPosition::VECCALC, prefetch ? transposeOffset : 0U, tileElements};
    for (uint32_t e = 0; e < a.experts; ++e) {
        if (expert != 0xffffffffU && expert != e) continue;
        const uint32_t rows = Rows(e), pad = (rows + 63) / 64 * 64, before = PadBegin(e);
        // Counts/offsets are immutable for this invocation. Resolve reused
        // expert bands once, not via scalar GM reads in every transpose tile.
        const uint64_t gradientData = gradient ? DqData(e) : 0;
        const uint64_t gradientScale = gradient ? DqScale(e) : 0;
        const uint32_t bands = (width + TileColumns - 1) / TileColumns;
        const uint32_t firstRow = gradient ? 0 : Begin(e);
        const uint32_t tasks = bands * ((pad + TileRows - 1) / TileRows);
        const auto load = [&](uint32_t task) __aicore__ {
            const uint32_t feature = (task % bands) * TileColumns, token = (task / bands) * TileRows;
            const uint32_t depth = pad - token < TileRows ? pad - token : TileRows;
            const uint32_t columns = width - feature < TileColumns ? width - feature : TileColumns;
            const uint32_t valid = rows - token < depth ? rows - token : depth;
            // Padding is a real zero operand, never a read across experts.
            if (valid < depth || columns < TileColumns) {
                Duplicate(data.ReinterpretCast<uint8_t>(), uint8_t(0), tileElements);
                Duplicate(scales.ReinterpretCast<uint8_t>(), uint8_t(127), TileRows * 32);
            }
            SyncFunc<HardEvent::V_MTE2>();
            const uint64_t off = uint64_t(firstRow + token) * width + feature;
            const uint64_t dataAddress = (gradient ? gradientData : input) + off;
            const uint64_t scaleAddress = (gradient ? gradientScale : inputScale) + off / 32;
            GlobalTensor<int8_t> gd, gs;
            gd.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dataAddress));
            gs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(scaleAddress));
            gd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gs.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(data, gd, DataCopyExtParams{uint16_t(valid), columns, width - columns, (TileColumns - columns) / 32, 0},
                        DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
            DataCopyPad(scales, gs, DataCopyExtParams{uint16_t(valid), columns / 32, (width - columns) / 32, 0, 0},
                        DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
        };
        uint32_t readyGroup = UINT32_MAX;
        if (prefetch && worker < tasks) load(worker);
        for (uint32_t task = worker; task < tasks; task += workers) {
            const uint32_t feature = (task % bands) * TileColumns, token = (task / bands) * TileRows;
            const uint32_t depth = pad - token < TileRows ? pad - token : TileRows;
            const uint32_t columns = width - feature < TileColumns ? width - feature : TileColumns;
            if (waitReplay && readyGroup != token / 256) {
                readyGroup = token / 256;
                const uint32_t remaining = rows - readyGroup * 256;
                WaitReplayRows(e, readyGroup, remaining < 256 ? remaining : 256);
            }
            MegaMoeTrainTimerPassiveScope timer(waitReplay && task == worker ? timer_ : nullptr,
                                                MegaMoeTrainTimer::AIV_BW_DISPATCH, e, token, TileRows, feature,
                                                TileRows, TileColumns, 0, 0, 0x2053);
            SyncFunc<HardEvent::MTE3_V>();
            if (!prefetch) load(task);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            MegaMoeTrainW8A8Vec::DecodeMxFp8Rows(data, scales, bf, depth, TileColumns);
            PipeBarrier<PIPE_V>();
            // Decode retires all FP8 and scale reads. The next MTE2 load can
            // run alongside the transpose and token quantization of this tile.
            if (prefetch && task + workers < tasks) load(task + workers);
            uint64_t dstList[16], srcList[16];
            const uint64_t srcBase = reinterpret_cast<uint64_t>(bf.GetPhyAddr());
            const uint64_t dstBase = reinterpret_cast<uint64_t>(transposed.GetPhyAddr());
            for (uint32_t block = 0; block < depth / 16; ++block) {
                for (uint32_t i = 0; i < 16; ++i) {
                    srcList[i] = srcBase + (block * 16 + i) * TileColumns * 2;
                    dstList[i] = dstBase + (i * depth + block * 16) * 2;
                }
                TransDataTo5HD<uint16_t>(dstList, srcList,
                                         TransDataTo5HDParams{false, false, uint8_t(columns / 16), uint16_t(depth), 1});
            }
            PipeBarrier<PIPE_V>();
            tokenQuant.QuantizeTile(transposed.ReinterpretCast<bfloat16_t>(), Addr(output + uint64_t(before) * width),
                               Addr(outputScale + uint64_t(before / 32) * width), columns, depth, pad,
                               uint64_t(feature) * pad + token, true);
        }
    }
}

__aicore__ inline void FusedTrain::RequantizeToken(uint64_t input, uint64_t inputScale, uint64_t output,
                                                   uint64_t outputScale, uint32_t width, uint32_t worker,
                                                   uint32_t workers, uint32_t expert, bool gradient, bool waitReplay)
{
    if (!workers || worker >= workers) return;
    // Admitted FlexBal dY can feed the wider panel from its current-call
    // feature planes. Other routes use the upstream double-buffered decoder.
    if (gradient && a.flexbalFastPath) {
        if (expert < a.experts && width % 256 == 0 &&
            uint64_t(width / 256) * ((uint64_t(Rows(expert)) + 127U) / 128U) >= workers) {
            RequantizeTokenTiles<128, 256>(input, inputScale, output, outputScale, width, worker, workers, expert,
                                          gradient, waitReplay);
        } else {
            RequantizeTokenTiles<128, 128>(input, inputScale, output, outputScale, width, worker, workers, expert,
                                          gradient, waitReplay);
        }
        return;
    }
    constexpr uint32_t tileRows = 128, tileColumns = 128;
    constexpr uint32_t tileElements = tileRows * tileColumns;
    constexpr uint32_t scaleBytes = tileRows * 32U;
    constexpr uint32_t ppSlotBytes = tileElements + scaleBytes;  // 20 KiB per slot
    constexpr uint32_t ppBase = 65536U;
    static_assert(ppBase + 2U * ppSlotBytes <= MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::gateData,
                  "RequantizeToken 2x20 KiB ping-pong must fit below quant scratch (128 KiB)");
    LocalTensor<uint16_t> transposed{TPosition::VECIN, 0, tileElements};
    LocalTensor<bfloat16_t> bf{TPosition::VECCALC, 32768U, tileElements};
    for (uint32_t e = 0; e < a.experts; ++e) {
        if (expert != 0xffffffffU && expert != e) continue;
        const uint32_t rows = Rows(e), pad = (rows + 63) / 64 * 64, before = PadBegin(e);
        const uint64_t gradientData = gradient ? DqData(e) : 0;
        const uint64_t gradientScale = gradient ? DqScale(e) : 0;
        const uint32_t bands = (width + 127) / 128;
        const uint32_t firstRow = gradient ? 0 : Begin(e);
        const uint32_t totalTasks = bands * ((pad + tileRows - 1) / tileRows);
        uint32_t readyGroup = UINT32_MAX;
        auto issueLoad = [&](uint32_t t, uint32_t slot) __aicore__ {
            const uint32_t feature = (t % bands) * 128U, token = (t / bands) * tileRows;
            const uint32_t group = token / 256U;
            if (waitReplay && readyGroup != group) {
                const uint32_t remaining = rows - group * 256U;
                WaitReplayRows(e, group, remaining < 256U ? remaining : 256U);
                readyGroup = group;
            }
            const uint32_t depth = pad - token < tileRows ? pad - token : tileRows;
            const uint32_t columns = width - feature < 128U ? width - feature : 128U;
            const uint32_t valid = rows - token < depth ? rows - token : depth;
            const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
            const uint32_t base = ppBase + slot * ppSlotBytes;
            LocalTensor<int8_t> dBuf{TPosition::VECIN, base, tileElements};
            LocalTensor<int8_t> sBuf{TPosition::VECIN, base + tileElements, scaleBytes};
            WaitFlag<HardEvent::V_MTE2>(ev);
            if (valid < depth || columns < 128U) {
                Duplicate(dBuf.ReinterpretCast<uint8_t>(), uint8_t(0), tileElements);
                Duplicate(sBuf.ReinterpretCast<uint8_t>(), uint8_t(127), scaleBytes);
                SyncFunc<HardEvent::V_MTE2>();
            }
            const uint64_t off = uint64_t(firstRow + token) * width + feature;
            const uint64_t dataAddress = (gradient ? gradientData : input) + off;
            const uint64_t scaleAddress = (gradient ? gradientScale : inputScale) + off / 32U;
            GlobalTensor<int8_t> gd, gs;
            gd.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dataAddress));
            gs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(scaleAddress));
            gd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gs.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(dBuf, gd, DataCopyExtParams{uint16_t(valid), columns, width - columns, (128U - columns) / 32U, 0},
                        DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
            DataCopyPad(sBuf, gs, DataCopyExtParams{uint16_t(valid), columns / 32U, (width - columns) / 32U, 0, 0},
                        DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(ev);
        };
        if (worker >= totalTasks) continue;
        const bool aggressivePipe = (a.hidden < 7168U) || (a.tokens < 2048U);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        if (aggressivePipe) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        issueLoad(worker, 0U);
        uint32_t slot = 0U;
        for (uint32_t task = worker; task < totalTasks; task += workers, slot ^= 1U) {
            const uint32_t nextTask = task + workers;
            bool prefetchedNext = false;
            if (aggressivePipe && nextTask < totalTasks) {
                const uint32_t nFeature = (nextTask % bands) * 128U, nToken = (nextTask / bands) * tileRows;
                const uint32_t nDepth = pad - nToken < tileRows ? pad - nToken : tileRows;
                const uint32_t nCols = width - nFeature < 128U ? width - nFeature : 128U;
                const uint32_t nValid = rows - nToken < nDepth ? rows - nToken : nDepth;
                if (nValid == nDepth && nCols == 128U) {
                    issueLoad(nextTask, slot ^ 1U);
                    prefetchedNext = true;
                }
            }
            const uint32_t feature = (task % bands) * 128U, token = (task / bands) * tileRows;
            const uint32_t depth = pad - token < tileRows ? pad - token : tileRows;
            const uint32_t columns = width - feature < 128U ? width - feature : 128U;
            const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
            const uint32_t base = ppBase + slot * ppSlotBytes;
            LocalTensor<int8_t> dBuf{TPosition::VECIN, base, tileElements};
            LocalTensor<int8_t> sBuf{TPosition::VECIN, base + tileElements, scaleBytes};
            MegaMoeTrainTimerPassiveScope timer(waitReplay && task == worker ? timer_ : nullptr,
                                                MegaMoeTrainTimer::AIV_BW_DISPATCH, e, token, tileRows, feature,
                                                tileRows, tileColumns, 0, 0, 0x2053);
            WaitFlag<HardEvent::MTE2_V>(ev);
            MegaMoeTrainW8A8Vec::DecodeMxFp8Rows(dBuf, sBuf, bf, depth, 128U);
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();
            uint64_t dstList[16], srcList[16];
            const uint64_t srcBase = reinterpret_cast<uint64_t>(bf.GetPhyAddr());
            const uint64_t dstBase = reinterpret_cast<uint64_t>(transposed.GetPhyAddr());
            for (uint32_t block = 0; block < depth / 16U; ++block) {
                for (uint32_t i = 0; i < 16U; ++i) {
                    srcList[i] = srcBase + (block * 16U + i) * 128U * 2U;
                    dstList[i] = dstBase + (i * depth + block * 16U) * 2U;
                }
                TransDataTo5HD<uint16_t>(dstList, srcList,
                                         TransDataTo5HDParams{false, false, uint8_t(columns / 16U), uint16_t(depth), 1});
            }
            PipeBarrier<PIPE_V>();
            if (aggressivePipe) {
                quant.QuantizeTileSlot(slot, transposed.ReinterpretCast<bfloat16_t>(),
                                       Addr(output + uint64_t(before) * width),
                                       Addr(outputScale + uint64_t(before / 32U) * width), columns, depth, pad,
                                       uint64_t(feature) * pad + token, true);
            } else {
                quant.QuantizeTile(transposed.ReinterpretCast<bfloat16_t>(), Addr(output + uint64_t(before) * width),
                                   Addr(outputScale + uint64_t(before / 32U) * width), columns, depth, pad,
                                   uint64_t(feature) * pad + token, true);
            }
            if (nextTask < totalTasks && !prefetchedNext) {
                issueLoad(nextTask, slot ^ 1U);
            }
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        if (aggressivePipe) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
    }
}
