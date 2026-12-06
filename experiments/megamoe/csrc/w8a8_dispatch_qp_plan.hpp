// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace deepep::megamoe {

// Spread different-capacity queues across contiguous teams. Preserve physical
// QP order for equal weights within each half, including alternating wide/narrow QPs.
inline std::vector<int32_t> BuildDispatchQpPlan(const std::vector<int64_t>& weights)
{
    const auto [low, high] = std::minmax_element(weights.begin(), weights.end());
    if (low == weights.end() || *low == *high) return {};

    const auto workers = static_cast<uint32_t>(weights.size());
    const uint32_t upper = (workers + 1) / 2;
    std::vector<uint32_t> order(workers);
    std::iota(order.begin(), order.end(), 0U);
    // Use two stable orderings so that the original worker order is kept among equal weights.
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return weights[a] > weights[b]; });
    std::stable_sort(order.begin() + upper, order.end(),
                     [&](uint32_t a, uint32_t b) { return weights[a] < weights[b]; });

    std::vector<int32_t> plan(2U * workers + 1U);
    for (uint32_t lane = 0; lane < workers; ++lane) {
        const uint32_t worker = order[lane / 2 + (lane % 2 ? upper : 0)];
        plan[worker] = lane;
        plan[workers + lane + 1] = plan[workers + lane] + static_cast<int32_t>(weights[worker]);
    }
    return plan;
}

}  // namespace deepep::megamoe
