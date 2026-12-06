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
constexpr uint32_t kBF16Default = ForwardDispatch | ForwardCombine | BackwardCombine;
constexpr uint32_t kW8A8Default = ForwardDispatch | ForwardCombine | BackwardRedispatch |
                                  BackwardDispatch | BackwardCombine;
#else
constexpr uint32_t kBF16Default = 0;
constexpr uint32_t kW8A8Default = 0;
#endif
}  // namespace MegaMoeTransport
