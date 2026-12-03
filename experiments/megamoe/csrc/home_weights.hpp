#pragma once

#include "check.hpp"
#include "mega_moe_bf16_tiling.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace deepep::megamoe::bf16 {
// Execution tensors retain physical-slot numbering. Home slots read the original
// Parameters; only replica slots consume the per-microbatch weight storage.
inline void BindHomeWeights(MegaMoeBf16TilingData& tiling, const std::vector<torch::Tensor>& weights,
                            const torch::Tensor& w1, const torch::Tensor& w2, bool compactReplicaWeights = false)
{
    if (weights.empty()) {
        TORCH_CHECK(!compactReplicaWeights, "compact replica weights require home_weights");
        return;
    }
    TORCH_CHECK(weights.size() == 2 && tiling.transW && tiling.forwardSchedule == 1,
                "direct home weights require two canonical BF16 weights on the wave schedule");
    for (const auto& tensor : weights) CheckTensor(tensor, 3, "home weight");
    const auto homes = weights[0].size(0);
    if (compactReplicaWeights) {
        TORCH_CHECK(homes > 0 && w1.size(0) > 0 && homes + w1.size(0) == tiling.expertPerRank,
                    "invalid compact replica weight expert count");
    } else {
        TORCH_CHECK(homes > 0 && homes < w1.size(0), "invalid home expert count");
    }
    for (size_t i = 0; i < 2; ++i) {
        const auto& ref = i == 0 ? w1 : w2;
        const auto& home = weights[i];
        TORCH_CHECK(home.size(0) == homes && home.size(1) == ref.size(1) && home.size(2) == ref.size(2) &&
                        home.device() == ref.device() && home.scalar_type() == torch::kBFloat16,
                    "invalid direct home weight");
        c10_npu::NPUCachingAllocator::recordStream(home.storage().data_ptr(), c10_npu::getCurrentNPUStream());
        tiling.homeWeights[i] = reinterpret_cast<uint64_t>(home.data_ptr());
    }
    tiling.homeCount = homes;
    tiling.replicaWeightOffset = compactReplicaWeights ? static_cast<uint32_t>(homes) : 0U;
}
}  // namespace deepep::megamoe::bf16
