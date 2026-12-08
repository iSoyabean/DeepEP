/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_BLOCK_MMAD_MX_H
#define MEGA_MOE_BLOCK_MMAD_MX_H

#include "resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/numeric_size.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Block {

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

// CATLASS MX pipeline using non-owning MegaMoE scratch buffers.
template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_,
          class ElementC_, class ElementBias_, class TileCopy_,
          class TileMmad_ =
              Gemm::Tile::TileMmadTla<typename DispatchPolicy_::ArchTag, ElementA_, typename TileCopy_::LayoutTagL1A>,
          bool IndependentScale_ = false, uint32_t ScaleStages_ = 2, bool WeightPrefetch_ = false,
          bool TwoStepLookahead_ = false>
struct MegaMoeBlockMmadMx {
public:
    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using TileCopy = TileCopy_;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = ElementA_;
    using LayoutA = typename TileCopy::LayoutA;
    using ElementB = ElementB_;
    using LayoutB = typename TileCopy::LayoutB;
    using ElementMxScaleA = typename TileCopy::ElementMxScaleA;
    using ElementMxScaleB = typename TileCopy::ElementMxScaleB;
    using ElementC = ElementC_;
    using LayoutC = typename TileCopy::LayoutC;
    using ElementBias = ElementBias_;
    using ElementL0A = typename helper::GetL0Element<ElementA, true>::Element;
    using ElementL0B = typename helper::GetL0Element<ElementB, true>::Element;

    using TileMmad = TileMmad_;

    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using CopyL1ToBT = typename TileCopy::CopyL1ToBT;

    using ElementAccumulator = typename TileCopy::ElementAccumulator;

    static constexpr bool HAS_BIAS = TileCopy::HAS_BIAS;

    using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
    using LayoutTagL1MxScaleA = typename TileCopy::LayoutTagL1MxScaleA;
    using LayoutTagL1MxScaleB = typename TileCopy::LayoutTagL1MxScaleB;
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B;

    static constexpr bool NEED_PADZERO =
        std::is_same_v<LayoutTagL1A, layout::nZ> && std::is_same_v<LayoutTagL1B, layout::zN>;

    static_assert(tla::is_tuple<L1TileShape>::value && tla::is_static<L1TileShape>::value,
                  "L1TileShape must be tla::tuple and static!");
    static_assert(tla::is_tuple<L0TileShape>::value && tla::is_static<L0TileShape>::value,
                  "L0TileShape must be tla::tuple and static!");

    static constexpr bool ENABLE_UNIT_FLAG = DispatchPolicy::ENABLE_UNIT_FLAG;
    static constexpr bool ENABLE_L1_RESIDENT = DispatchPolicy::ENABLE_L1_RESIDENT;
    static constexpr uint32_t L1A_STAGES = DispatchPolicy::L1A_STAGES;
    static constexpr uint32_t L1B_STAGES = DispatchPolicy::L1B_STAGES;
    static constexpr uint32_t L0A_STAGES = DispatchPolicy::L0A_STAGES;
    static constexpr uint32_t L0B_STAGES = DispatchPolicy::L0B_STAGES;
    static constexpr uint32_t L0C_STAGES = DispatchPolicy::L0C_STAGES;
    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape{});

    static constexpr uint32_t L1_SCALE_FACTOR_K = DispatchPolicy::L1_SCALE_FACTOR_K;
    static constexpr bool INDEPENDENT_SCALE = IndependentScale_;
    static constexpr bool WEIGHT_PREFETCH = INDEPENDENT_SCALE && WeightPrefetch_;
    static constexpr bool TWO_STEP_LOOKAHEAD =
        TwoStepLookahead_ && INDEPENDENT_SCALE && (L1A_STAGES >= 3) && (L1_SCALE_FACTOR_K >= 2) && (ScaleStages_ >= 2);
    static constexpr uint32_t SFA_STAGES = INDEPENDENT_SCALE ? ScaleStages_ : L1A_STAGES;
    static constexpr uint32_t SFB_STAGES = INDEPENDENT_SCALE ? ScaleStages_ : L1B_STAGES;
    static constexpr uint32_t SF_EVENT_BASE = L1A_STAGES + L1B_STAGES;
    static_assert(!INDEPENDENT_SCALE || (L1A_STAGES == L1B_STAGES && L0A_STAGES == L0B_STAGES),
                  "Shared A/B credits require matching stage counts");
    static_assert(!INDEPENDENT_SCALE || (!HAS_BIAS && SF_EVENT_BASE + ScaleStages_ <= 8),
                  "Independent SF events exceed the MTE1/MTE2 event budget");

    // L1 tile size
    static constexpr uint32_t L1A_TILE_SIZE = L1_TILE_M * L1_TILE_K * SizeOfBits<ElementA>::value / 8;
    static constexpr uint32_t L1B_TILE_SIZE = L1_TILE_N * L1_TILE_K * SizeOfBits<ElementB>::value / 8;
    static constexpr uint32_t L1SCALEA_TILE_SIZE =
        L1_TILE_M * L1_TILE_K / MX_SCALE_GROUP_NUM * sizeof(ElementMxScaleA) * L1_SCALE_FACTOR_K;
    static constexpr uint32_t L1SCALEB_TILE_SIZE =
        L1_TILE_N * L1_TILE_K / MX_SCALE_GROUP_NUM * sizeof(ElementMxScaleB) * L1_SCALE_FACTOR_K;
    static constexpr uint32_t L1_USED_SIZE = L1A_TILE_SIZE * L1A_STAGES + L1B_TILE_SIZE * L1B_STAGES +
                                             L1SCALEA_TILE_SIZE * SFA_STAGES + L1SCALEB_TILE_SIZE * SFB_STAGES;
    // L0 tile size
    static constexpr uint32_t L0A_TILE_SIZE = L0_TILE_M * L0_TILE_K * SizeOfBits<ElementL0A>::value / 8;
    static constexpr uint32_t L0B_TILE_SIZE = L0_TILE_K * L0_TILE_N * SizeOfBits<ElementL0B>::value / 8;
    static constexpr uint32_t L0C_TILE_SIZE = L1_TILE_M * L1_TILE_N * sizeof(ElementAccumulator);

    // Check L0C_STAGES
    static_assert(!(ENABLE_UNIT_FLAG && L0C_STAGES != 1), "L0C_STAGES must be 1 when UnitFlag is true!");

    // Check LayoutC
    static_assert(tla::detail::isRowMajor<LayoutC>::value ||
                      ((std::is_same_v<ElementC, half> || std::is_same_v<ElementC, bfloat16_t> ||
                        std::is_same_v<ElementC, float>) &&
                       tla::detail::iszN<ElementC, LayoutC>::value),
                  "LayoutC only supports zN in half or bfloat16 or float, RowMajor in all dtype yet!");

    // Check L1TileShape::K and L0TileShape::K
    static_assert(L1_TILE_K % MX_BASEK_FACTOR == 0 && L0_TILE_K % MX_BASEK_FACTOR == 0,
                  "L1TileShape::K and L0TileShape::K must be multiples of 64!");

    // Check L1TileShape
    static_assert(L1_USED_SIZE <= ArchTag::L1_SIZE, "L1TileShape exceeding the L1 space!");

    // Check L0TileShape
    static_assert(L0A_TILE_SIZE * L0A_STAGES <= ArchTag::L0A_SIZE, "L0TileShape exceeding the L0A space!");
    static_assert(L0B_TILE_SIZE * L0B_STAGES <= ArchTag::L0B_SIZE, "L0TileShape exceeding the L0B space!");
    static_assert(L0C_TILE_SIZE * L0C_STAGES <= ArchTag::L0C_SIZE, "L0TileShape exceeding the L0C space!");

    static_assert(L1_TILE_M == L0_TILE_M && L1_TILE_N == L0_TILE_N,
                  "The situation where the basic blocks of L1 and L0 differ on the m and n axes is not supported yet");
    static_assert(L0_TILE_K <= L1_TILE_K, "L0TileShape::K cannot exceed L1TileShape::K");
    static_assert(L1_SCALE_FACTOR_K >= 1, "L1_SCALE_FACTOR_K must be >= 1");

    static_assert((!HAS_BIAS && (L1A_STAGES + L1B_STAGES) <= 8) || (HAS_BIAS && (L1A_STAGES + L1B_STAGES) <= 7),
                  "L1 Buffer overflow: Exceeds the supported range of EVENT(0~7)");

    static_assert((!HAS_BIAS && (L0A_STAGES + L0B_STAGES) <= 8) || (HAS_BIAS && (L0A_STAGES + L0B_STAGES) <= 7),
                  "L0 Buffer overflow: Exceeds the supported range of EVENT_ID(0~7)");

    static constexpr auto L1A_LAYOUT =
        tla::MakeLayout<ElementA, LayoutTagL1A>(tla::Int<L1_TILE_M>{}, tla::Int<L1_TILE_K>{});
    static constexpr auto L1B_LAYOUT =
        tla::MakeLayout<ElementB, LayoutTagL1B>(tla::Int<L1_TILE_K>{}, tla::Int<L1_TILE_N>{});
    static constexpr auto L1SCALEA_LAYOUT = tla::MakeMxScaleLayout<ElementMxScaleA, LayoutTagL1MxScaleA, false>(
        tla::Int<L1_TILE_M>{}, tla::Int<L1_TILE_K / MX_SCALE_GROUP_NUM * L1_SCALE_FACTOR_K>{});
    static constexpr auto L1SCALEB_LAYOUT = tla::MakeMxScaleLayout<ElementMxScaleB, LayoutTagL1MxScaleB, true>(
        tla::Int<L1_TILE_K / MX_SCALE_GROUP_NUM * L1_SCALE_FACTOR_K>{}, tla::Int<L1_TILE_N>{});
    static constexpr auto L1BIAS_LAYOUT = tla::MakeLayout(tla::Int<L1_TILE_N>{});
    static constexpr auto L0BIAS_LAYOUT = tla::MakeLayout(tla::Int<L0_TILE_N>{});

    // When enabling L1 resident mode, restore the pointer and coordinates that record the last state
    // to the initial state. if tow blockmmad instances need to be consecutively invoked at the kernel layer,
    // RestoreStatus() must be inserted between them.
    CATLASS_DEVICE
    void RestoreStatus()
    {
        for (int i = 0; i < L1A_STAGES; ++i) {
            lastAddrA[i] = nullptr;
            lastCoordA[i] = MatrixCoord{0U, 0U};
        }
        for (int i = 0; i < L1B_STAGES; ++i) {
            lastAddrB[i] = nullptr;
            lastCoordB[i] = MatrixCoord{0U, 0U};
        }
        l1MxScaleAListId = 0;
        l1MxScaleBListId = 0;
    }

    /// Construct
    CATLASS_DEVICE
    MegaMoeBlockMmadMx(MegaMoeResource& resource, uint32_t l1BufAddrStart = 0)
    {
        if constexpr (ENABLE_UNIT_FLAG && tla::detail::isRowMajor<LayoutC>::value) {
            AscendC::SetMMLayoutTransform(true);
        }
        uint32_t l1Offset = l1BufAddrStart;
        // Init buffers
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            // Assign L1/L0A/L0B space for each stages
            l1ATensorList[i] = resource.l1Buf.template GetBufferByByte<ElementA>(l1Offset);
            l1Offset += L1A_TILE_SIZE;
            // Assign event ID for each stages
            l1AEventList[i] = i;
            // The event id that needs to be set before the loop
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
        }
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            // Assign L1/L0A/L0B space for each stages
            l1BTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1Offset);
            l1Offset += L1B_TILE_SIZE;
            // Assign event ID for each stages
            l1BEventList[i] = INDEPENDENT_SCALE ? i : i + L1A_STAGES;
            // The event id that needs to be set before the loop
            if constexpr (!INDEPENDENT_SCALE) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
        }
        for (uint32_t i = 0; i < L0A_STAGES; i++) {
            // Assign L1/L0A/L0B space for each stages
            l0ATensorList[i] = resource.l0ABuf.template GetBufferByByte<ElementL0A>(L0A_TILE_SIZE * i);
            // Assign event ID for each stages
            l0AEventList[i] = i;
            // The event id that needs to be set before the loop
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
        }
        for (uint32_t i = 0; i < L0B_STAGES; i++) {
            // Assign L1/L0A/L0B space for each stages
            l0BTensorList[i] = resource.l0BBuf.template GetBufferByByte<ElementL0B>(L0B_TILE_SIZE * i);
            // Assign event ID for each stages
            l0BEventList[i] = INDEPENDENT_SCALE ? i : i + L0A_STAGES;
            // The event id that needs to be set before the loop
            if constexpr (!INDEPENDENT_SCALE) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        if constexpr (!ENABLE_UNIT_FLAG) {
            for (uint32_t i = 0; i < L0C_STAGES; i++) {
                l0CTensorList[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_TILE_SIZE * i);
                l0CEventList[i] = i;
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
            }
        } else {
            l0CTensorList[0] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(0);
        }
        if constexpr (HAS_BIAS) {
            l1BiasTensor = resource.l1Buf.template GetBufferByByte<uint8_t>(l1Offset);
            l1Offset += L1_TILE_N * sizeof(ElementBias);
            l0BiasTensor = resource.btBuf.template GetBufferByByte<ElementAccumulator>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1A_STAGES + L1B_STAGES);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);
        }
        for (uint32_t i = 0; i < SFA_STAGES; i++) {
            l1MxScaleATensorList[i] = resource.l1Buf.template GetBufferByByte<ElementMxScaleA>(l1Offset);
            l1Offset += L1SCALEA_TILE_SIZE;
        }
        for (uint32_t i = 0; i < SFB_STAGES; i++) {
            l1MxScaleBTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementMxScaleB>(l1Offset);
            l1Offset += L1SCALEB_TILE_SIZE;
        }

        if constexpr (INDEPENDENT_SCALE) {
            for (uint32_t i = 0; i < ScaleStages_; ++i) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + i);
            }
        }
        if constexpr (ENABLE_L1_RESIDENT) {
            RestoreStatus();
        }
    }

    // Claim only existing B/SFB ring slots. No activation GM load is issued.
    // The next operator either consumes this claim or discards it explicitly.
    template <class TensorB, class TensorScaleB>
    CATLASS_DEVICE void PrefetchWeight(TensorB& b, const TensorScaleB& sb, uint32_t n, uint32_t k)
    {
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
        if constexpr (WEIGHT_PREFETCH) {
            if (weightPrimed_) return;
            using LoadB = typename TileCopy::template CopyGmToL1B<TensorB>;
            using LoadSB = typename TileCopy::template CopyGmToL1MxScaleB<TensorScaleB>;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
            auto dst = tla::MakeTensor(l1BTensorList[l1BListId], L1B_LAYOUT, Arch::PositionL1{});
            const uint32_t kL1 = min(k, L1_TILE_K);
            auto src = GetTile(b, tla::MakeCoord(0, 0), tla::MakeShape(kL1, n));
            LoadB{}(dst, src);
            if (kL1 < L1_TILE_K) InitZeroInL1B(dst, tla::MakeShape(kL1, n));
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + l1MxScaleAListId);
            auto ds = tla::MakeTensor(l1MxScaleBTensorList[l1MxScaleBListId], L1SCALEB_LAYOUT, Arch::PositionL1{});
            auto ss = GetTile(sb, tla::MakeCoord(0, 0),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(min(k, L1_TILE_K * L1_SCALE_FACTOR_K)), n));
            LoadSB{}(ds, ss);
            primedB_ = reinterpret_cast<uint64_t>(b.data().GetPhyAddr());
            primedSB_ = reinterpret_cast<uint64_t>(sb.data().GetPhyAddr());
            primedN_ = n; primedK_ = k;
            tilePrimed_ = false;
            weightPrimed_ = true;
        }
#endif
    }
    template <class TensorA, class TensorScaleA, class TensorB, class TensorScaleB>
    CATLASS_DEVICE void PrefetchTile(TensorA& a, const TensorScaleA& sa,
                                     TensorB& b, const TensorScaleB& sb,
                                     uint32_t m, uint32_t n, uint32_t k)
    {
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
        if constexpr (WEIGHT_PREFETCH) {
            if (weightPrimed_) return;
            using LoadA = typename TileCopy::template CopyGmToL1A<TensorA>;
            using LoadSA = typename TileCopy::template CopyGmToL1MxScaleA<TensorScaleA>;
            using LoadB = typename TileCopy::template CopyGmToL1B<TensorB>;
            using LoadSB = typename TileCopy::template CopyGmToL1MxScaleB<TensorScaleB>;
            const uint32_t kL1 = min(k, L1_TILE_K);
            const uint32_t kSF = CeilDiv<MX_SCALE_GROUP_NUM>(min(k, L1_TILE_K * L1_SCALE_FACTOR_K));
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
            auto dstA = tla::MakeTensor(l1ATensorList[l1AListId], L1A_LAYOUT, Arch::PositionL1{});
            auto srcA = GetTile(a, tla::MakeCoord(0, 0), tla::MakeShape(m, kL1));
            LoadA{}(dstA, srcA);
            if (kL1 < L1_TILE_K) InitZeroInL1A(dstA, tla::MakeShape(m, kL1));
            auto dstB = tla::MakeTensor(l1BTensorList[l1BListId], L1B_LAYOUT, Arch::PositionL1{});
            auto srcB = GetTile(b, tla::MakeCoord(0, 0), tla::MakeShape(kL1, n));
            LoadB{}(dstB, srcB);
            if (kL1 < L1_TILE_K) InitZeroInL1B(dstB, tla::MakeShape(kL1, n));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + l1MxScaleAListId);
            auto dsA = tla::MakeTensor(l1MxScaleATensorList[l1MxScaleAListId], L1SCALEA_LAYOUT, Arch::PositionL1{});
            auto ssA = GetTile(sa, tla::MakeCoord(0, 0), tla::MakeShape(m, kSF));
            LoadSA{}(dsA, ssA);
            auto dsB = tla::MakeTensor(l1MxScaleBTensorList[l1MxScaleBListId], L1SCALEB_LAYOUT, Arch::PositionL1{});
            auto ssB = GetTile(sb, tla::MakeCoord(0, 0), tla::MakeShape(kSF, n));
            LoadSB{}(dsB, ssB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(SF_EVENT_BASE + l1MxScaleAListId);
            primedA_ = reinterpret_cast<uint64_t>(a.data().GetPhyAddr());
            primedSA_ = reinterpret_cast<uint64_t>(sa.data().GetPhyAddr());
            primedB_ = reinterpret_cast<uint64_t>(b.data().GetPhyAddr());
            primedSB_ = reinterpret_cast<uint64_t>(sb.data().GetPhyAddr());
            primedM_ = m; primedN_ = n; primedK_ = k;
            tilePrimed_ = true;
            weightPrimed_ = true;
        }
#endif
    }
    CATLASS_DEVICE void DiscardWeightPrefetch()
    {
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
        if constexpr (WEIGHT_PREFETCH) {
            if (!weightPrimed_) return;
            // Retire queued copies before returning both unused ring credits.
            if (!tilePrimed_) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
            if (!tilePrimed_) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(SF_EVENT_BASE + l1MxScaleAListId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(SF_EVENT_BASE + l1MxScaleAListId);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + l1MxScaleAListId);
            tilePrimed_ = false;
            weightPrimed_ = false;
        }
#endif
    }

    /// Destructor
    CATLASS_DEVICE
    ~MegaMoeBlockMmadMx()
    {
        DiscardWeightPrefetch();
        if constexpr (ENABLE_UNIT_FLAG && tla::detail::isRowMajor<LayoutC>::value) {
            AscendC::SetMMLayoutTransform(false);
        }
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
        }
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            if constexpr (!INDEPENDENT_SCALE) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
        }
        if constexpr (INDEPENDENT_SCALE) {
            for (uint32_t i = 0; i < ScaleStages_; ++i) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + i);
            }
        }
        for (uint32_t i = 0; i < L0A_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
        }
        for (uint32_t i = 0; i < L0B_STAGES; i++) {
            if constexpr (!INDEPENDENT_SCALE) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        if constexpr (!ENABLE_UNIT_FLAG) {
            for (uint32_t i = 0; i < L0C_STAGES; i++) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
            }
        }
        if constexpr (HAS_BIAS) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1A_STAGES + L1B_STAGES);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);
        }
    }

    /// Perform a block-scoped matrix multiply-accumulate
    template <class TensorA, class TensorB, class TensorC, class TensorMxScaleA = EmptyClass,
              class TensorMxScaleB = EmptyClass, class TensorBias = EmptyClass>
    CATLASS_DEVICE void operator()(TensorA& tensorA, TensorB& tensorB, TensorC& tensorC, GemmCoord const& actualShape,
                                   TensorMxScaleA const& tensorMxScaleA = {}, TensorMxScaleB const& tensorMxScaleB = {},
                                   TensorBias const& tensorBias = {})
    {
        bool weightPrimed = false;
        bool fullTilePrimed = false;
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
        if constexpr (WEIGHT_PREFETCH) {
            if (weightPrimed_ && tilePrimed_) {
                fullTilePrimed =
                    primedA_ == reinterpret_cast<uint64_t>(tensorA.data().GetPhyAddr()) &&
                    primedSA_ == reinterpret_cast<uint64_t>(tensorMxScaleA.data().GetPhyAddr()) &&
                    primedB_ == reinterpret_cast<uint64_t>(tensorB.data().GetPhyAddr()) &&
                    primedSB_ == reinterpret_cast<uint64_t>(tensorMxScaleB.data().GetPhyAddr()) &&
                    primedM_ == actualShape.m() && primedN_ == actualShape.n() && primedK_ == actualShape.k();
                if (!fullTilePrimed) DiscardWeightPrefetch();
                weightPrimed = fullTilePrimed;
            } else if (weightPrimed_) {
                weightPrimed = primedB_ == reinterpret_cast<uint64_t>(tensorB.data().GetPhyAddr()) &&
                    primedSB_ == reinterpret_cast<uint64_t>(tensorMxScaleB.data().GetPhyAddr()) &&
                    primedN_ == actualShape.n() && primedK_ == actualShape.k();
                if (!weightPrimed) DiscardWeightPrefetch();
            }
            tilePrimed_ = false;
            weightPrimed_ = false;
        }
#endif
        // Check L1TileShape
        if constexpr (HAS_BIAS) {
            static constexpr uint32_t BIAS_BUF_SIZE = L0_TILE_N * sizeof(ElementAccumulator);
            static constexpr uint32_t L1BIAS_SIZE = L1_TILE_N * sizeof(ElementBias);
            static_assert(BIAS_BUF_SIZE <= ArchTag::BIAS_SIZE,
                          "BIAS_BUF_SIZE exceeding the BT space! Reduce L0_TILE_N");
            static_assert(L1_USED_SIZE + L1BIAS_SIZE <= ArchTag::L1_SIZE, "L1TileShape exceeding the L1 space!");
        }

        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<TensorA>;
        using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<TensorB>;
        using CopyGmToL1MxScaleA = typename TileCopy::template CopyGmToL1MxScaleA<TensorMxScaleA>;
        using CopyGmToL1MxScaleB = typename TileCopy::template CopyGmToL1MxScaleB<TensorMxScaleB>;
        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorC>;
        CopyGmToL1A copyGmToL1A;
        CopyGmToL1B copyGmToL1B;
        CopyGmToL1MxScaleA copyGmToL1MxScaleA;
        CopyGmToL1MxScaleB copyGmToL1MxScaleB;
        CopyL0CToDst copyL0CToDst;

        uint32_t mBlockActual = actualShape.m();
        uint32_t kBlockActual = actualShape.k();
        uint32_t nBlockActual = actualShape.n();

        uint32_t mL1Actual = mBlockActual;
        if constexpr (std::is_same_v<ArchTag, Arch::AtlasA2>) {
            // Avoid using the gemv mode in mmad
            if (mL1Actual == 1) {
                mL1Actual = 16;
            }
        }
        uint32_t nL1Actual = nBlockActual;

        auto layoutInL0C = tla::MakeLayoutL0C(mL1Actual, nL1Actual);
        auto tensorL0C = tla::MakeTensor(l0CTensorList[l0CListId], layoutInL0C, Arch::PositionL0C{});
        auto tensorL0Bias = tla::MakeTensor(l0BiasTensor, L0BIAS_LAYOUT, Arch::PositionBias{});

        uint32_t kL1Actual = min(kBlockActual, L1_TILE_K);
        uint32_t const kL1ScaleActual = min(kBlockActual, L1_TILE_K * L1_SCALE_FACTOR_K);
        // load first matrix A tile from GM to L1 (skip if PrefetchTile already loaded A+SA+B+SB)
        auto tensorL1A = tla::MakeTensor(l1ATensorList[l1AListId], L1A_LAYOUT, Arch::PositionL1{});
        if (!fullTilePrimed) {
        if (!weightPrimed) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
        auto tensorTileA = GetTile(tensorA, tla::MakeCoord(0, 0), tla::MakeShape(mBlockActual, kL1Actual));
        if constexpr (ENABLE_L1_RESIDENT) {
            // If the currently loaded GM pointer and block coordinates are the same as the last loaded ones,
            // skip this loadding.
            if (lastAddrA[l1AListId] != tensorTileA.data().GetPhyAddr() ||
                tla::get<0>(tensorTileA.coord()) != lastCoordA[l1AListId].row() ||
                tla::get<1>(tensorTileA.coord()) != lastCoordA[l1AListId].column()) {
                copyGmToL1A(tensorL1A, tensorTileA);
                lastCoordA[l1AListId] = MatrixCoord{static_cast<MatrixCoord::Index>(tla::get<0>(tensorTileA.coord())),
                                                    static_cast<MatrixCoord::Index>(tla::get<1>(tensorTileA.coord()))};
                lastAddrA[l1AListId] = const_cast<__gm__ typename AscendC::GlobalTensor<ElementA>::PrimType*>(
                    tensorTileA.data().GetPhyAddr());
            }
        } else {
            copyGmToL1A(tensorL1A, tensorTileA);
        }

        // Init Zero for k axis
        if (kL1Actual < L1_TILE_K) InitZeroInL1A(tensorL1A, tla::MakeShape(mL1Actual, kL1Actual));
        }

        if constexpr (!INDEPENDENT_SCALE) {
        // load mxScaleA tile from GM to L1 (up to L1_SCALE_FACTOR_K L1 K strips per GM fetch)
        auto tensorL1MxScaleA =
            tla::MakeTensor(l1MxScaleATensorList[l1MxScaleAListId], L1SCALEA_LAYOUT, Arch::PositionL1{});
        auto tensorTileMxScaleA = GetTile(tensorMxScaleA, tla::MakeCoord(0, 0),
                                          tla::MakeShape(mBlockActual, CeilDiv<MX_SCALE_GROUP_NUM>(kL1ScaleActual)));
        if constexpr (INDEPENDENT_SCALE) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + l1MxScaleAListId);
        }
        copyGmToL1MxScaleA(tensorL1MxScaleA, tensorTileMxScaleA);

        }

        if constexpr (!INDEPENDENT_SCALE) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);

        // load first matrix B tile from GM to L1
        if constexpr (!INDEPENDENT_SCALE) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
        auto tensorL1B = tla::MakeTensor(l1BTensorList[l1BListId], L1B_LAYOUT, Arch::PositionL1{});
        auto tensorTileB = GetTile(tensorB, tla::MakeCoord(0, 0), tla::MakeShape(kL1Actual, nBlockActual));
        if (!weightPrimed) {
        if constexpr (ENABLE_L1_RESIDENT) {
            if (lastAddrB[l1BListId] != tensorTileB.data().GetPhyAddr() ||
                tla::get<0>(tensorTileB.coord()) != lastCoordB[l1BListId].row() ||
                tla::get<1>(tensorTileB.coord()) != lastCoordB[l1BListId].column()) {
                copyGmToL1B(tensorL1B, tensorTileB);
                lastCoordB[l1BListId] = MatrixCoord{static_cast<MatrixCoord::Index>(tla::get<0>(tensorTileB.coord())),
                                                    static_cast<MatrixCoord::Index>(tla::get<1>(tensorTileB.coord()))};
                lastAddrB[l1BListId] = const_cast<__gm__ typename AscendC::GlobalTensor<ElementB>::PrimType*>(
                    tensorTileB.data().GetPhyAddr());
            }
        } else {
            copyGmToL1B(tensorL1B, tensorTileB);
        }

        // Init Zero for k axis
        if (kL1Actual < L1_TILE_K) InitZeroInL1B(tensorL1B, tla::MakeShape(kL1Actual, nL1Actual));

        }

        if (!fullTilePrimed) {
        if constexpr (INDEPENDENT_SCALE) {
            // Publish both data operands before acquiring the SF credit.
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
        // load mxScaleA tile from GM to L1 (up to L1_SCALE_FACTOR_K L1 K strips per GM fetch)
        auto tensorL1MxScaleA =
            tla::MakeTensor(l1MxScaleATensorList[l1MxScaleAListId], L1SCALEA_LAYOUT, Arch::PositionL1{});
        auto tensorTileMxScaleA = GetTile(tensorMxScaleA, tla::MakeCoord(0, 0),
                                          tla::MakeShape(mBlockActual, CeilDiv<MX_SCALE_GROUP_NUM>(kL1ScaleActual)));
        if constexpr (INDEPENDENT_SCALE) {
            if (!weightPrimed) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + l1MxScaleAListId);
        }
        copyGmToL1MxScaleA(tensorL1MxScaleA, tensorTileMxScaleA);

        }

        // load mxScaleB tile from GM to L1
        auto tensorL1MxScaleB =
            tla::MakeTensor(l1MxScaleBTensorList[l1MxScaleBListId], L1SCALEB_LAYOUT, Arch::PositionL1{});
        auto tensorTileMxScaleB = GetTile(tensorMxScaleB, tla::MakeCoord(0, 0),
                                          tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(kL1ScaleActual), nBlockActual));
        if (!weightPrimed) copyGmToL1MxScaleB(tensorL1MxScaleB, tensorTileMxScaleB);
        if constexpr (INDEPENDENT_SCALE) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(SF_EVENT_BASE + l1MxScaleAListId);
        }
        }

        if constexpr (!INDEPENDENT_SCALE) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);

        if constexpr (HAS_BIAS && !std::is_same_v<TensorBias, EmptyClass>) {
            using CopyGmToL1Bias = typename TileCopy::template CopyGmToL1Bias<TensorBias>;
            CopyGmToL1Bias copyGmToL1Bias;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1A_STAGES + L1B_STAGES);
            auto l1Bias = l1BiasTensor.template ReinterpretCast<ElementBias>();
            auto tensorL1Bias = tla::MakeTensor(l1Bias, L1BIAS_LAYOUT, Arch::PositionL1{});
            copyGmToL1Bias(tensorL1Bias, tensorBias);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1A_STAGES + L1B_STAGES);
        }

        if constexpr (!ENABLE_UNIT_FLAG) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList[l0CListId]);
        }

        // main loop
        uint32_t kL1Loop = CeilDiv<L1_TILE_K>(kBlockActual);
        uint32_t const kL1ScaleLoop = CeilDiv<L1_SCALE_FACTOR_K>(kL1Loop);
        uint32_t const l1ScaleTileK = L1_TILE_K * L1_SCALE_FACTOR_K;
        if constexpr (TWO_STEP_LOOKAHEAD) {
            // Prime stage k = 1 into the second L1 data slot before entering the K loop so
            // MTE2 stays 2 K-strips ahead of MMAD using all 3 allocated L1 stages.
            if (kL1Loop >= 2U) {
                uint32_t l1AListId1 = (l1AListId + 1U < L1A_STAGES) ? (l1AListId + 1U) : 0U;
                uint32_t l1BListId1 = (l1BListId + 1U < L1B_STAGES) ? (l1BListId + 1U) : 0U;
                uint32_t kL1Actual1 = (1U < kL1Loop - 1U) ? L1_TILE_K : (kBlockActual - L1_TILE_K);
                auto l1ATensor1 = tla::MakeTensor(l1ATensorList[l1AListId1], L1A_LAYOUT, Arch::PositionL1{});
                auto l1BTensor1 = tla::MakeTensor(l1BTensorList[l1BListId1], L1B_LAYOUT, Arch::PositionL1{});
                auto tileA1 = GetTile(tensorA, tla::MakeCoord(0, L1_TILE_K), tla::MakeShape(mBlockActual, kL1Actual1));
                auto tileB1 = GetTile(tensorB, tla::MakeCoord(L1_TILE_K, 0), tla::MakeShape(kL1Actual1, nBlockActual));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId1]);
                copyGmToL1A(l1ATensor1, tileA1);
                if (kL1Actual1 < L1_TILE_K) InitZeroInL1A(l1ATensor1, tla::MakeShape(mL1Actual, kL1Actual1));
                copyGmToL1B(l1BTensor1, tileB1);
                if (kL1Actual1 < L1_TILE_K) InitZeroInL1B(l1BTensor1, tla::MakeShape(kL1Actual1, nL1Actual));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId1]);
            }
        }
        for (uint32_t kL1Idx = 0; kL1Idx < kL1Loop; kL1Idx++) {
            uint32_t l1AListIdNext = (l1AListId + 1 < L1A_STAGES) ? (l1AListId + 1) : 0;
            uint32_t l1BListIdNext = (l1BListId + 1 < L1B_STAGES) ? (l1BListId + 1) : 0;
            uint32_t l1MxScaleAListIdNext = (l1MxScaleAListId + 1 < SFA_STAGES) ? (l1MxScaleAListId + 1) : 0;
            uint32_t l1MxScaleBListIdNext = (l1MxScaleBListId + 1 < SFB_STAGES) ? (l1MxScaleBListId + 1) : 0;
            uint32_t kL1ActualNext{0};
            if constexpr (TWO_STEP_LOOKAHEAD) {
                kL1Actual = (kL1Idx < kL1Loop - 1U) ? L1_TILE_K : (kBlockActual - kL1Idx * L1_TILE_K);
                if (kL1Idx + 2U < kL1Loop) {
                    uint32_t kL1IdxPref = kL1Idx + 2U;
                    uint32_t l1AListIdPref =
                        (l1AListId + 2U < L1A_STAGES) ? (l1AListId + 2U) : (l1AListId + 2U - L1A_STAGES);
                    uint32_t l1BListIdPref =
                        (l1BListId + 2U < L1B_STAGES) ? (l1BListId + 2U) : (l1BListId + 2U - L1B_STAGES);
                    uint32_t kL1ActualPref =
                        (kL1IdxPref < kL1Loop - 1U) ? L1_TILE_K : (kBlockActual - kL1IdxPref * L1_TILE_K);
                    auto l1ATensorPref = tla::MakeTensor(l1ATensorList[l1AListIdPref], L1A_LAYOUT, Arch::PositionL1{});
                    auto l1BTensorPref = tla::MakeTensor(l1BTensorList[l1BListIdPref], L1B_LAYOUT, Arch::PositionL1{});
                    auto tileAPref = GetTile(tensorA, tla::MakeCoord(0, kL1IdxPref * L1_TILE_K),
                                             tla::MakeShape(mBlockActual, kL1ActualPref));
                    auto tileBPref = GetTile(tensorB, tla::MakeCoord(kL1IdxPref * L1_TILE_K, 0),
                                             tla::MakeShape(kL1ActualPref, nBlockActual));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListIdPref]);
                    copyGmToL1A(l1ATensorPref, tileAPref);
                    if (kL1ActualPref < L1_TILE_K) InitZeroInL1A(l1ATensorPref, tla::MakeShape(mL1Actual, kL1ActualPref));
                    copyGmToL1B(l1BTensorPref, tileBPref);
                    if (kL1ActualPref < L1_TILE_K) InitZeroInL1B(l1BTensorPref, tla::MakeShape(kL1ActualPref, nL1Actual));
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListIdPref]);
                    if (kL1IdxPref % L1_SCALE_FACTOR_K == 0U) {
                        uint32_t kL1ScaleIdxPref = kL1IdxPref / L1_SCALE_FACTOR_K;
                        uint32_t kL1MxScaleActualPref = (kL1ScaleIdxPref < kL1ScaleLoop - 1U)
                                                            ? l1ScaleTileK
                                                            : (kBlockActual - kL1ScaleIdxPref * l1ScaleTileK);
                        auto tensorL1MxScaleA_pre = tla::MakeTensor(l1MxScaleATensorList[l1MxScaleAListIdNext],
                                                                    L1SCALEA_LAYOUT, Arch::PositionL1{});
                        auto tensorTileMxScaleA = GetTile(
                            tensorMxScaleA, tla::MakeCoord(0, kL1ScaleIdxPref * l1ScaleTileK / MX_SCALE_GROUP_NUM),
                            tla::MakeShape(mBlockActual, CeilDiv<MX_SCALE_GROUP_NUM>(kL1MxScaleActualPref)));
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + l1MxScaleAListIdNext);
                        copyGmToL1MxScaleA(tensorL1MxScaleA_pre, tensorTileMxScaleA);
                        auto tensorL1MxScaleB_pre = tla::MakeTensor(l1MxScaleBTensorList[l1MxScaleBListIdNext],
                                                                    L1SCALEB_LAYOUT, Arch::PositionL1{});
                        auto tensorTileMxScaleB = GetTile(
                            tensorMxScaleB, tla::MakeCoord(kL1ScaleIdxPref * l1ScaleTileK / MX_SCALE_GROUP_NUM, 0),
                            tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(kL1MxScaleActualPref), nBlockActual));
                        copyGmToL1MxScaleB(tensorL1MxScaleB_pre, tensorTileMxScaleB);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(SF_EVENT_BASE + l1MxScaleAListIdNext);
                    }
                }
            } else if (kL1Idx < kL1Loop - 1) {
                uint32_t kL1IdxNext = kL1Idx + 1;
                kL1ActualNext = (kL1IdxNext < kL1Loop - 1) ? L1_TILE_K : (kBlockActual - kL1IdxNext * L1_TILE_K);

                // Get L1 tensor for next stage
                auto l1ATensor = l1ATensorList[l1AListIdNext];
                auto l1BTensor = l1BTensorList[l1BListIdNext];
                auto tensorL1A = tla::MakeTensor(l1ATensor, L1A_LAYOUT, Arch::PositionL1{});
                auto tensorL1B = tla::MakeTensor(l1BTensor, L1B_LAYOUT, Arch::PositionL1{});
                // Get GM tile for next stage
                auto tensorTileA = GetTile(tensorA, tla::MakeCoord(0, kL1IdxNext * L1_TILE_K),
                                           tla::MakeShape(mBlockActual, kL1ActualNext));
                auto tensorTileB = GetTile(tensorB, tla::MakeCoord(kL1IdxNext * L1_TILE_K, 0),
                                           tla::MakeShape(kL1ActualNext, nBlockActual));

                // load next matrix A tile from GM to L1
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListIdNext]);
                if constexpr (ENABLE_L1_RESIDENT) {
                    if (lastAddrA[l1AListIdNext] != tensorTileA.data().GetPhyAddr() ||
                        tla::get<0>(tensorTileA.coord()) != lastCoordA[l1AListIdNext].row() ||
                        tla::get<1>(tensorTileA.coord()) != lastCoordA[l1AListIdNext].column()) {
                        copyGmToL1A(tensorL1A, tensorTileA);
                        lastCoordA[l1AListIdNext] =
                            MatrixCoord{static_cast<MatrixCoord::Index>(tla::get<0>(tensorTileA.coord())),
                                        static_cast<MatrixCoord::Index>(tla::get<1>(tensorTileA.coord()))};
                        lastAddrA[l1AListIdNext] =
                            const_cast<__gm__ typename AscendC::GlobalTensor<ElementA>::PrimType*>(
                                tensorTileA.data().GetPhyAddr());
                    }
                } else {
                    copyGmToL1A(tensorL1A, tensorTileA);
                }

                // Init Zero for k axis
                if (kL1ActualNext < L1_TILE_K) InitZeroInL1A(tensorL1A, tla::MakeShape(mL1Actual, kL1ActualNext));

                if constexpr (!INDEPENDENT_SCALE) {
                if (kL1IdxNext % L1_SCALE_FACTOR_K == 0) {
                    uint32_t kL1ScaleIdxNext = kL1IdxNext / L1_SCALE_FACTOR_K;
                    uint32_t kL1MxScaleActualNext = (kL1ScaleIdxNext < kL1ScaleLoop - 1)
                                                        ? l1ScaleTileK
                                                        : (kBlockActual - kL1ScaleIdxNext * l1ScaleTileK);
                    auto tensorL1MxScaleA_pre = tla::MakeTensor(l1MxScaleATensorList[l1MxScaleAListIdNext],
                                                                L1SCALEA_LAYOUT, Arch::PositionL1{});
                    auto tensorTileMxScaleA =
                        GetTile(tensorMxScaleA, tla::MakeCoord(0, kL1ScaleIdxNext * l1ScaleTileK / MX_SCALE_GROUP_NUM),
                                tla::MakeShape(mBlockActual, CeilDiv<MX_SCALE_GROUP_NUM>(kL1MxScaleActualNext)));
                    if constexpr (INDEPENDENT_SCALE) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + l1MxScaleAListIdNext);
                    }
                    copyGmToL1MxScaleA(tensorL1MxScaleA_pre, tensorTileMxScaleA);
                }

                }

                if constexpr (!INDEPENDENT_SCALE) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListIdNext]);

                // load next matrix B tile from GM to L1
                if constexpr (!INDEPENDENT_SCALE) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListIdNext]);
                if constexpr (ENABLE_L1_RESIDENT) {
                    if (lastAddrB[l1BListIdNext] != tensorTileB.data().GetPhyAddr() ||
                        tla::get<0>(tensorTileB.coord()) != lastCoordB[l1BListIdNext].row() ||
                        tla::get<1>(tensorTileB.coord()) != lastCoordB[l1BListIdNext].column()) {
                        copyGmToL1B(tensorL1B, tensorTileB);
                        lastCoordB[l1BListIdNext] =
                            MatrixCoord{static_cast<MatrixCoord::Index>(tla::get<0>(tensorTileB.coord())),
                                        static_cast<MatrixCoord::Index>(tla::get<1>(tensorTileB.coord()))};
                        lastAddrB[l1BListIdNext] =
                            const_cast<__gm__ typename AscendC::GlobalTensor<ElementB>::PrimType*>(
                                tensorTileB.data().GetPhyAddr());
                    }
                } else {
                    copyGmToL1B(tensorL1B, tensorTileB);
                }

                // Init Zero for k axis
                if (kL1ActualNext < L1_TILE_K) InitZeroInL1B(tensorL1B, tla::MakeShape(kL1ActualNext, nL1Actual));

                if constexpr (INDEPENDENT_SCALE) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListIdNext]);
                if (kL1IdxNext % L1_SCALE_FACTOR_K == 0) {
                    uint32_t kL1ScaleIdxNext = kL1IdxNext / L1_SCALE_FACTOR_K;
                    uint32_t kL1MxScaleActualNext = (kL1ScaleIdxNext < kL1ScaleLoop - 1)
                                                        ? l1ScaleTileK
                                                        : (kBlockActual - kL1ScaleIdxNext * l1ScaleTileK);
                    auto tensorL1MxScaleA_pre = tla::MakeTensor(l1MxScaleATensorList[l1MxScaleAListIdNext],
                                                                L1SCALEA_LAYOUT, Arch::PositionL1{});
                    auto tensorTileMxScaleA =
                        GetTile(tensorMxScaleA, tla::MakeCoord(0, kL1ScaleIdxNext * l1ScaleTileK / MX_SCALE_GROUP_NUM),
                                tla::MakeShape(mBlockActual, CeilDiv<MX_SCALE_GROUP_NUM>(kL1MxScaleActualNext)));
                    if constexpr (INDEPENDENT_SCALE) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + l1MxScaleAListIdNext);
                    }
                    copyGmToL1MxScaleA(tensorL1MxScaleA_pre, tensorTileMxScaleA);
                }

                }

                if (kL1IdxNext % L1_SCALE_FACTOR_K == 0) {
                    uint32_t kL1ScaleIdxNext = kL1IdxNext / L1_SCALE_FACTOR_K;
                    uint32_t kL1MxScaleActualNext = (kL1ScaleIdxNext < kL1ScaleLoop - 1)
                                                        ? l1ScaleTileK
                                                        : (kBlockActual - kL1ScaleIdxNext * l1ScaleTileK);
                    auto tensorL1MxScaleB_pre = tla::MakeTensor(l1MxScaleBTensorList[l1MxScaleBListIdNext],
                                                                L1SCALEB_LAYOUT, Arch::PositionL1{});
                    auto tensorTileMxScaleB =
                        GetTile(tensorMxScaleB, tla::MakeCoord(kL1ScaleIdxNext * l1ScaleTileK / MX_SCALE_GROUP_NUM, 0),
                                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(kL1MxScaleActualNext), nBlockActual));
                    copyGmToL1MxScaleB(tensorL1MxScaleB_pre, tensorTileMxScaleB);
                    if constexpr (INDEPENDENT_SCALE) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(SF_EVENT_BASE + l1MxScaleAListIdNext);
                    }
                }

                if constexpr (!INDEPENDENT_SCALE) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListIdNext]);
            }

            // Get L1 tensor for current stage
            tensorL1A = tla::MakeTensor(l1ATensorList[l1AListId], L1A_LAYOUT, Arch::PositionL1{});
            tensorL1B = tla::MakeTensor(l1BTensorList[l1BListId], L1B_LAYOUT, Arch::PositionL1{});
            auto tensorL1MxScaleA =
                tla::MakeTensor(l1MxScaleATensorList[l1MxScaleAListId], L1SCALEA_LAYOUT, Arch::PositionL1{});
            auto tensorL1MxScaleB =
                tla::MakeTensor(l1MxScaleBTensorList[l1MxScaleBListId], L1SCALEB_LAYOUT, Arch::PositionL1{});

            uint32_t const l0kOffset = L1_TILE_K * (kL1Idx % L1_SCALE_FACTOR_K);

            // Get the loop nums on L0
            uint32_t kL0Loop = CeilDiv<L0_TILE_K>(kL1Actual);
            for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
                uint32_t kL0Actual = (kL0Idx < kL0Loop - 1) ? L0_TILE_K : (kL1Actual - kL0Idx * L0_TILE_K);
                // mmad k must be multiples of 64 when mx type
                kL0Actual = RoundUp<MX_BASEK_FACTOR>(kL0Actual);

                // Locate the current tile on L0A
                auto layoutAInL0 = tla::MakeLayout<ElementA, LayoutTagL0A>(mL1Actual, kL0Actual);
                auto tensorL0A = tla::MakeTensor(l0ATensorList[l0AListId], layoutAInL0, Arch::PositionL0A{});
                // Locate the current tile of matrix A on L1
                auto tensorTileL1A =
                    GetTile(tensorL1A, tla::MakeCoord(0, kL0Idx * L0_TILE_K), tla::MakeShape(mL1Actual, kL0Actual));
                // Locate the current tile of matrix mxScaleA on L1
                auto tensorTileL1MxScaleA =
                    GetTile(tensorL1MxScaleA, tla::MakeCoord(0, (l0kOffset + kL0Idx * L0_TILE_K) / MX_SCALE_GROUP_NUM),
                            tla::MakeShape(mL1Actual, CeilDiv<MX_SCALE_GROUP_NUM>(kL0Actual)));

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                if (kL0Idx == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
                }

                // Locate the current tile on L0B
                auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(kL0Actual, nL1Actual);
                auto tensorL0B = tla::MakeTensor(l0BTensorList[l0BListId], layoutBInL0, Arch::PositionL0B{});
                // Locate the current tile of matrix B on L1
                auto tensorTileL1B =
                    GetTile(tensorL1B, tla::MakeCoord(kL0Idx * L0_TILE_K, 0), tla::MakeShape(kL0Actual, nL1Actual));
                // Locate the current tile of matrix mxScaleB on L1
                auto tensorTileL1MxScaleB =
                    GetTile(tensorL1MxScaleB, tla::MakeCoord((l0kOffset + kL0Idx * L0_TILE_K) / MX_SCALE_GROUP_NUM, 0),
                            tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(kL0Actual), nL1Actual));

                if constexpr (INDEPENDENT_SCALE &&
                              std::is_same_v<LayoutTagL1A, layout::zN> &&
                              std::is_same_v<LayoutTagL1B, layout::nZ> &&
                              sizeof(ElementA) == 1 && sizeof(ElementB) == 1) {
                    CopyMxDataToL0<true>(tensorL0A, tensorTileL1A);
                    CopyMxDataToL0<false>(tensorL0B, tensorTileL1B);
                    if (kL0Idx == kL0Loop - 1)
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
                    if (kL0Idx == 0 && kL1Idx % L1_SCALE_FACTOR_K == 0)
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(SF_EVENT_BASE + l1MxScaleAListId);
                    CopyMxScaleToL0<true>(tensorL0A, tensorTileL1MxScaleA);
                    CopyMxScaleToL0<false>(tensorL0B, tensorTileL1MxScaleB);
                } else {
                    if constexpr (INDEPENDENT_SCALE) {
                        if (kL0Idx == 0 && kL1Idx % L1_SCALE_FACTOR_K == 0)
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(SF_EVENT_BASE + l1MxScaleAListId);
                    }
                    copyL1ToL0A(tensorL0A, tensorTileL1A, tensorTileL1MxScaleA);
                    if constexpr (!INDEPENDENT_SCALE) {
                        if (kL0Idx == kL0Loop - 1)
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                        if (kL0Idx == 0)
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
                    }
                    copyL1ToL0B(tensorL0B, tensorTileL1B, tensorTileL1MxScaleB);
                    if (kL0Idx == kL0Loop - 1)
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
                }

                bool initC = ((kL1Idx == 0) && (kL0Idx == 0));
                if constexpr (HAS_BIAS && !std::is_same_v<TensorBias, EmptyClass>) {
                    if (initC) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1A_STAGES + L1B_STAGES);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);
                        auto l1Bias = l1BiasTensor.template ReinterpretCast<ElementBias>();
                        auto tensorL1Bias = tla::MakeTensor(l1Bias, L1BIAS_LAYOUT, Arch::PositionL1{});
                        auto tensorTileL1Bias = GetTile(tensorL1Bias, tla::MakeCoord(0), tla::MakeShape(nL1Actual));
                        // Load bias to l0 biastable
                        copyL1ToBT(tensorL0Bias, tensorTileL1Bias);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1A_STAGES + L1B_STAGES);
                    }
                }

                // Notify to do mmad
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0CEventList[l0CListId]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0CEventList[l0CListId]);

                // If the unit flag is enabled, the unit flag is set according to the calculation progress
                uint8_t unitFlag = 0b00;
                if constexpr (ENABLE_UNIT_FLAG) {
                    if ((kL1Idx == kL1Loop - 1) && (kL0Idx == kL0Loop - 1)) {
                        unitFlag = 0b11;
                    } else {
                        unitFlag = 0b10;
                    }
                }

                if constexpr (HAS_BIAS && !std::is_same_v<TensorBias, EmptyClass>) {
                    if (initC) {
                        tileMmad(tensorL0C, tensorL0A, tensorL0B, tensorL0Bias, mL1Actual, nL1Actual, kL0Actual, initC,
                                 unitFlag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);
                    } else {
                        tileMmad(tensorL0C, tensorL0A, tensorL0B, mL1Actual, nL1Actual, kL0Actual, initC, unitFlag);
                    }
                } else {
                    tileMmad(tensorL0C, tensorL0A, tensorL0B, mL1Actual, nL1Actual, kL0Actual, initC, unitFlag);
                }

                // Notify to move the next L0B tile
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                l0BListId = (l0BListId + 1 < L0B_STAGES) ? (l0BListId + 1) : 0;

                if constexpr (!INDEPENDENT_SCALE) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                l0AListId = (l0AListId + 1 < L0A_STAGES) ? (l0AListId + 1) : 0;
            }
            l1AListId = l1AListIdNext;
            l1BListId = l1BListIdNext;
            kL1Actual = kL1ActualNext;
            if (((kL1Idx + 1) % L1_SCALE_FACTOR_K == 0) || kL1Idx == kL1Loop - 1) {
                if constexpr (INDEPENDENT_SCALE) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SF_EVENT_BASE + l1MxScaleAListId);
                }
                l1MxScaleAListId = l1MxScaleAListIdNext;
                l1MxScaleBListId = l1MxScaleBListIdNext;
            }
        }

        // copy block out
        if constexpr (!ENABLE_UNIT_FLAG) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventList[l0CListId]);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventList[l0CListId]);
            copyL0CToDst(tensorC, tensorL0C);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[l0CListId]);
            l0CListId = (l0CListId + 1 < L0C_STAGES) ? (l0CListId + 1) : 0;
        } else {
            copyL0CToDst(tensorC, tensorL0C, 0b11);
        }
    }

protected:
    // Same zN/nZ and zZ/nN coordinates as CATLASS's combined MX LoadData,
    // issued separately so the data pipe need not wait for the SF request.
    template <bool IsA, class Dst, class Src>
    CATLASS_DEVICE void CopyMxDataToL0(const Dst& dst, const Src& src)
    {
        constexpr uint32_t mn = IsA ? 0 : 1, kk = IsA ? 1 : 0;
        constexpr uint32_t c0 = BYTE_PER_C0 / sizeof(typename Src::Element);
        constexpr uint32_t fractal = BYTE_PER_FRACTAL / sizeof(typename Src::Element);
        AscendC::LoadData2DParamsV2 p;
        p.mStartPosition = CeilDiv<C0_NUM_PER_FRACTAL>(tla::get<mn>(src.coord()));
        p.kStartPosition = CeilDiv<c0>(tla::get<kk>(src.coord()));
        p.mStep = tla::get<mn, 1>(dst.shape());
        p.kStep = tla::get<kk, 1>(dst.shape());
        p.srcStride = CeilDiv<fractal>(tla::get<kk, 1>(src.stride()));
        p.dstStride = CeilDiv<fractal>(tla::get<kk, 1>(dst.stride()));
        p.ifTranspose = false;
        const auto offset = dst.layout()(dst.coord());
        auto data = dst.data()[offset].template ReinterpretCast<typename Src::Element>();
        AscendC::LoadData(data, src.data(), p);
    }

    template <bool IsA, class Dst, class Scale>
    CATLASS_DEVICE void CopyMxScaleToL0(const Dst& dst, const Scale& sf)
    {
        constexpr uint32_t mn = IsA ? 0 : 1, kk = IsA ? 1 : 0;
        const auto x = CeilDiv<C0_NUM_PER_FRACTAL>(tla::get<mn>(sf.coord()));
        const auto y = CeilDiv<MX_SCALE_COPY_GROUP_NUM>(tla::get<kk>(sf.coord()));
        const auto xs = tla::get<mn, 1>(sf.shape()), ys = tla::get<kk, 1>(sf.shape());
        const auto stride = CeilDiv<BYTE_PER_C0>(tla::get<mn, 1>(sf.stride()));
        const auto offset = dst.layout()(dst.coord());
        const auto address = reinterpret_cast<uint64_t>(dst.data()[offset].GetPhyAddr()) / 16;
        auto* source = static_cast<__cbuf__ void*>((__cbuf__ typename Scale::Element*)sf.data().GetPhyAddr());
        if constexpr (IsA) load_cbuf_to_ca_mx(address, source, x, y, xs, ys, stride, ys);
        else load_cbuf_to_cb_mx(address, source, x, y, xs, ys, stride, ys);
    }

    template <class TensorL1, class Shape>
    CATLASS_DEVICE void InitZeroInL1A(TensorL1& tensorL1, Shape actualShape)
    {
        constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<typename TensorL1::Element>::value;
        const uint32_t mL1Actual = tla::get<0>(actualShape);
        const uint32_t kL1Actual = tla::get<1>(actualShape);

        uint32_t alignKL1 = RoundUp<MX_BASEK_FACTOR>(kL1Actual);
        uint32_t validKL1 = kL1Actual;
        if constexpr (tla::detail::iszN<typename TensorL1::Element, typename TensorL1::Layout>::value) {
            validKL1 = RoundUp<ELE_NUM_PER_C0>(kL1Actual);
        }
        uint32_t padKL1 = alignKL1 - validKL1;
        if (padKL1 > 0) {
            AscendC::InitConstValueParams<uint16_t> initConstValueParams;

            if constexpr (tla::detail::iszN<typename TensorL1::Element, typename TensorL1::Layout>::value) {
                initConstValueParams.repeatTimes = 1;
                initConstValueParams.blockNum = mL1Actual;
                initConstValueParams.initValue = 0;
                initConstValueParams.dstGap = 0;
            } else {
                initConstValueParams.repeatTimes = CeilDiv<ELE_NUM_PER_C0>(mL1Actual);
                initConstValueParams.blockNum = padKL1;
                initConstValueParams.initValue = 0;
                initConstValueParams.dstGap = tla::get<0, 1>(tensorL1.stride()) / ELE_NUM_PER_C0 - padKL1;
            }

            auto offset = tensorL1.layout()(tla::MakeCoord(0, validKL1));
            auto srcUint16 = tensorL1.data()[offset].template ReinterpretCast<uint16_t>();
            InitConstValue(srcUint16, initConstValueParams);
        }
    }

    template <class TensorL1, class Shape>
    CATLASS_DEVICE void InitZeroInL1B(TensorL1& tensorL1, Shape actualShape)
    {
        constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<typename TensorL1::Element>::value;
        const uint32_t kL1Actual = tla::get<0>(actualShape);
        const uint32_t nL1Actual = tla::get<1>(actualShape);

        uint32_t alignKL1 = RoundUp<MX_BASEK_FACTOR>(kL1Actual);
        uint32_t validKL1 = kL1Actual;
        if constexpr (tla::detail::isnZ<typename TensorL1::Element, typename TensorL1::Layout>::value) {
            validKL1 = RoundUp<ELE_NUM_PER_C0>(kL1Actual);
        }
        uint32_t padKL1 = alignKL1 - validKL1;
        if (padKL1 > 0) {
            AscendC::InitConstValueParams<uint16_t> initConstValueParams;

            if constexpr (tla::detail::iszN<typename TensorL1::Element, typename TensorL1::Layout>::value) {
                initConstValueParams.repeatTimes = CeilDiv<ELE_NUM_PER_C0>(nL1Actual);
                initConstValueParams.blockNum = padKL1;
                initConstValueParams.initValue = 0;
                initConstValueParams.dstGap = tla::get<1, 1>(tensorL1.stride()) / ELE_NUM_PER_C0 - padKL1;
            } else {
                initConstValueParams.repeatTimes = 1;
                initConstValueParams.blockNum = nL1Actual;
                initConstValueParams.initValue = 0;
                initConstValueParams.dstGap = 0;
            }

            auto offset = tensorL1.layout()(tla::MakeCoord(validKL1, 0));
            auto srcUint16 = tensorL1.data()[offset].template ReinterpretCast<uint16_t>();
            InitConstValue(srcUint16, initConstValueParams);
        }
    }

#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
    bool weightPrimed_ = false;
    bool tilePrimed_ = false;
    uint64_t primedA_ = 0, primedSA_ = 0, primedB_ = 0, primedSB_ = 0;
    uint32_t primedM_ = 0, primedN_ = 0, primedK_ = 0;
#endif
    // Multi-stage tensors list
    AscendC::LocalTensor<ElementA> l1ATensorList[L1A_STAGES];
    AscendC::LocalTensor<ElementB> l1BTensorList[L1B_STAGES];
    AscendC::LocalTensor<ElementMxScaleA> l1MxScaleATensorList[SFA_STAGES];
    AscendC::LocalTensor<ElementMxScaleB> l1MxScaleBTensorList[SFB_STAGES];
    AscendC::LocalTensor<ElementL0A> l0ATensorList[L0A_STAGES];
    AscendC::LocalTensor<ElementL0B> l0BTensorList[L0B_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensorList[L0C_STAGES];
    AscendC::LocalTensor<uint8_t> l1BiasTensor;
    AscendC::LocalTensor<ElementAccumulator> l0BiasTensor;

    // Multi-stage event id list
    int32_t l1AEventList[L1A_STAGES];
    int32_t l1BEventList[L1B_STAGES];
    int32_t l0AEventList[L0A_STAGES];
    int32_t l0BEventList[L0B_STAGES];
    int32_t l0CEventList[L0C_STAGES];

    __gm__ typename AscendC::GlobalTensor<ElementA>::PrimType* lastAddrA[L1A_STAGES];
    __gm__ typename AscendC::GlobalTensor<ElementB>::PrimType* lastAddrB[L1B_STAGES];
    MatrixCoord lastCoordA[L1A_STAGES];
    MatrixCoord lastCoordB[L1B_STAGES];

    // The id of current stage
    uint32_t l1AListId{0};
    uint32_t l1BListId{0};
    uint32_t l0AListId{0};
    uint32_t l0BListId{0};
    uint32_t l0CListId{0};

    uint32_t l1MxScaleAListId{0};
    uint32_t l1MxScaleBListId{0};

    TileMmad tileMmad;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL1ToBT copyL1ToBT;
};

#endif  // (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

}  // namespace Catlass::Gemm::Block

#endif  // MEGA_MOE_BLOCK_MMAD_MX_H
