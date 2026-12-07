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
    const bool prefetch = gradient && a.admission && !waitReplay;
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
    // Widen the feature panel without shortening the token-axis stores.
    // Both variants preserve the original 32-token MX scale groups.
    if (gradient && a.admission && expert < a.experts && width % 256 == 0 &&
        uint64_t(width / 256) * ((uint64_t(Rows(expert)) + 127U) / 128U) >= workers) {
        RequantizeTokenTiles<128, 256>(input, inputScale, output, outputScale, width, worker, workers, expert, gradient, waitReplay);
    } else {
        RequantizeTokenTiles<128, 128>(input, inputScale, output, outputScale, width, worker, workers, expert, gradient, waitReplay);
    }
}
