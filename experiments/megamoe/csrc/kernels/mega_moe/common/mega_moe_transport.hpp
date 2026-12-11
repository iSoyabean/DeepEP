// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

namespace MegaMoeTransport {
enum Stage : uint32_t {
    ForwardDispatch = 1U,
    ForwardCombine = 2U,
    BackwardRedispatch = 4U,
    BackwardDispatch = 8U,
    BackwardCombine = 16U
};
#ifdef DEEPEP_MEGAMOE_UDMA
constexpr uint32_t kTrainingDefault = ForwardDispatch | ForwardCombine | BackwardRedispatch |
                                     BackwardDispatch | BackwardCombine;
#else
constexpr uint32_t kTrainingDefault = 0;
#endif
constexpr uint32_t kBF16Default = kTrainingDefault;
constexpr uint32_t kW8A8Default = kTrainingDefault;
// Internal launch flag. Public transport masks use only the five stage bits.
constexpr uint32_t kW8A8SmallHiddenTuning = 1U << 5;
constexpr uint32_t kDispatchSmallRecordRows = 24;
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t W8A8StageMask(uint32_t stages)
{
    return stages & ~kW8A8SmallHiddenTuning;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8SmallHiddenTuning(uint32_t stages)
{
    return (stages & kW8A8SmallHiddenTuning) != 0;
}

template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseSmallRecordDispatchWindow(const T& t)
{
    return t.topkWeightsPrefetch && !t.bf16Dispatch && (t.udmaStages & ForwardDispatch) &&
           UseW8A8SmallHiddenTuning(t.udmaStages);
}
}  // namespace MegaMoeTransport
