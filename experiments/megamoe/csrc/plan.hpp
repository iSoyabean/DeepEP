// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
// Modified by guofanfeng 2026
// Modified by xixing 2026

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include <torch/extension.h>
#include "host_utils.hpp"
#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "mega_moe_bf16_tiling.hpp"

namespace MegaMoeOptimized {
struct MegaMoeOptimizedTilingData;
}

namespace MegaMoeBF16Impl {
struct TrainingSavedStateLayout;
}

namespace deepep::megamoe {

namespace bf16 {
class BalancePlan;
}


uint32_t InferenceMaxRecvTokens(uint32_t max_tokens, uint32_t world, uint32_t topk, uint32_t local_experts);
void FillPeerAddresses(uint64_t* addresses, void* window, int64_t world);

void ConfigureSavedBf16Dispatch(MegaMoeTilingData& tiling, uint32_t ub);
void ConfigureSharedWaveRouting(MegaMoeTilingData& tiling, uint32_t ub);

struct W8A8ForwardState {
    torch::Tensor counts;
    torch::Tensor offsets;
    torch::Tensor dispatch;
    torch::Tensor scales;
    torch::Tensor routes;
    torch::Tensor gate_up;
    torch::Tensor timer;
};

// 一个 BS 对应一个准备好的计划；Python owner 保证同流串行复用及销毁顺序。
std::tuple<std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>>
QuantizeSharedW8A8(const torch::Tensor& gateUp, const torch::Tensor& down);

class Plan {
public:
    Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world, int64_t max_tokens,
         bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts, uint64_t symmetric_address,
         int64_t symmetric_bytes, int64_t local_rank = -1, bool route_weight_before_quant = false,
         bool variable_token_counts = false, c10::optional<torch::Tensor> workspace_hint = c10::nullopt,
         bool w8a8_training = false, int64_t max_recv_tokens = 0);

    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
        torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
        c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
        c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
        c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> out,
        bool use_optimized = false, c10::optional<double> activation_clamp = c10::nullopt,
        const std::vector<torch::Tensor>& shared_mx = {}, uint32_t udma_stages = 0);

    void enable_compute_replay();
    void disable_compute_replay();
    bool compute_replay_enabled() const
    {
        return compute_replay_;
    }
    void prepare_local_compute(torch::Tensor data, torch::Tensor scales, torch::Tensor counts);
    torch::Tensor local_compute_output();

    bool optimized_available() const
    {
        return static_cast<bool>(optimized_tiling_);
    }

    W8A8ForwardState training_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor p, torch::Tensor w1,
                                      torch::Tensor w2, torch::Tensor s1, torch::Tensor s2, torch::Tensor out,
                                      double limit, bool save_gate_up, bool save_dispatched_x, bool capture_timer,
                                      bool fp32_topk, const StreamAllocations& inputs,
                                      const std::vector<torch::Tensor>& shared, bool dispatch_bf16, uint32_t udma_stages,
                                      c10::optional<MegaMoeBalance::ReplicaDescriptor> replica, const std::vector<torch::Tensor>& home, bf16::BalancePlan* planner,
                    const std::vector<torch::Tensor>& plannerInputs, bool proportional, bool fixedOwner);

    int64_t workspace_bytes() const
    {
        return workspace_.numel();
    }

    torch::Tensor workspace_tensor() const
    {
        return workspace_;
    }

private:
    bool fits_bf16_dispatch_ = false;
    PlatformInfo platform_;
    MegaMoeTilingData tiling_;
    c10::optional<c10::Stream> training_plan_stream_;
    std::shared_ptr<const MegaMoeOptimized::MegaMoeOptimizedTilingData> optimized_tiling_;
    torch::Tensor workspace_;
    torch::Tensor forward_staging_;
    torch::Tensor context_;
    torch::Tensor local_buffer_;
    torch::Tensor replay_counts_;
    uint64_t ffts_;
    int64_t local_rows_ = 0;
    bool requires_optimized_ = false;
    bool compute_replay_ = false;
};

int64_t buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                    bool require_optimized = false);
int64_t w8a8_training_buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                                  bool bf16_dispatch);

// The owner lends a separate region in the same SHMEM allocation. This
// plan outlives per-batch Wave plans and owns the backward launch epoch.
class W8A8BackwardPlan {
public:
    W8A8BackwardPlan(uintptr_t address, int64_t bytes, int64_t max_tokens, int64_t hidden, int64_t ffn, int64_t topk,
                     int64_t experts, int64_t world, const torch::Tensor& like, uint64_t ffts,
                     int64_t ranks_per_node = 0, const std::vector<int64_t>& dispatch_qp_weights = {});

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> backward(
        torch::Tensor dy, torch::Tensor packed_p, torch::Tensor dispatch, c10::optional<torch::Tensor> scales,
        torch::Tensor maps, torch::Tensor offsets, const std::vector<torch::Tensor>& compressed,
        const std::vector<torch::Tensor>& weight_pairs, double limit, bool capture_timer,
        const StreamAllocations& inputs, const std::vector<torch::Tensor>& shared, bool recompute_shared,
        bool source_replay, const std::vector<torch::Tensor>& token_pair, bool dispatch_bf16, uint32_t udma_stages,
        bool transpose_weight_grad, bool fp32_weight_grad, const std::vector<torch::Tensor>& weight_grad_out,
        c10::optional<torch::Tensor> balance_map, int64_t balance_offset, int64_t balance_epoch,
        c10::optional<MegaMoeBalance::ReplicaDescriptor> replica, const std::vector<torch::Tensor>& home_weights,
        bool flexbal_fast_path, bool route_weights_from_maps);


private:
    PlatformInfo platform_;
    uint32_t rank_;
    uint32_t world_;
    uint32_t ranks_per_node_;
    uint32_t max_tokens_;
    uint32_t hidden_;
    uint32_t ffn_;
    uint32_t topk_;
    uint32_t experts_;
    uint32_t generation_ = 0;
    int64_t window_bytes_ = 0;
    c10::optional<c10::Stream> peers_stream_;
    torch::Tensor peers_;
    torch::Tensor dispatch_qp_plan_;
    torch::Tensor flexbal_scratch_;
    uint64_t ffts_;
};

int64_t w8a8_backward_buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                                  bool replay = false);
torch::Tensor AllocateW8A8Timer(const torch::Tensor& like, uint32_t groups, int64_t rows, int64_t ffn, int64_t experts,
                                int64_t topk, bool fp32_topk, bool backward, bool recompute,
                                int64_t sharedElements = 0, bool flexbal = false);

}  // namespace deepep::megamoe

namespace deepep::megamoe::bf16 {

struct ForwardResult {
    torch::Tensor y;
    torch::Tensor counts;
    torch::Tensor saved_state;
    torch::Tensor dispatch_output;
    torch::Tensor timer;
};

struct BackwardResult {
    torch::Tensor dx;
    torch::Tensor dtopk_weights;
    torch::Tensor dw1;
    torch::Tensor dw2;
    torch::Tensor timer;
};

// Borrows the root Session window; Python controls its collective lifetime.
class BF16Plan {
public:
    BF16Plan(uintptr_t address, int64_t bytes, int rank, int world_size, torch::Tensor like, bool weight_before_gmm2,
             int ranks_per_node = 0, uint32_t udma_stages = MegaMoeTransport::kBF16Default);

    void close();
    void prepare(int64_t m, int64_t h, int64_t f, int64_t topk, int64_t local_experts, int64_t max_recv, double limit,
                 const std::string& save_type, bool fp32_p);
    int64_t workspace_bytes() const
    {
        return workspace_.defined() ? workspace_.numel() : 0;
    }

    ForwardResult forward(torch::Tensor out, torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
                          torch::Tensor weight1, torch::Tensor weight2, int64_t max_recv_tokens, double swiglu_limit,
                          const std::string& save_gmm1_output, bool capture_timer, bool save_dispatched_x = true,
                          const std::vector<torch::Tensor>& shared = {});

    BackwardResult backward(torch::Tensor grad_y, torch::Tensor topk_weights, torch::Tensor weight1,
                            torch::Tensor weight2, torch::Tensor counts, torch::Tensor saved_state,
                            torch::Tensor dispatch_output, int64_t max_recv_tokens, double swiglu_limit,
                            const std::string& save_gmm1_output, bool capture_timer,
                            const std::vector<torch::Tensor>& shared = {}, bool recompute_shared = false,
                            bool source_replay = false, bool fp32_weight_grad = true,
                            const std::vector<torch::Tensor>& weight_grad_out = {});

private:
    struct WeightLayout {
        int64_t n;
        bool transW;
    };
    static uint32_t TopkWeightType(torch::ScalarType dtype);
    static MegaMoeBF16Impl::TrainingSavedStateLayout MakeSavedStateLayout(const MegaMoeBf16TilingData& tiling,
                                                                          int64_t k, int64_t n,
                                                                          int64_t max_recv_tokens);
    static WeightLayout ResolveWeightLayout(const torch::Tensor& w1, const torch::Tensor& w2, int64_t k);
    void ClearWindowControl() const;
    torch::Tensor AllocateTimer(const torch::Tensor& like, const torch::Tensor& weights, const torch::Tensor& w1,
                                const torch::Tensor& w2, int64_t max_recv, int phase, const std::string& mode,
                                int64_t shared_activation_elements = 0);
    MegaMoeBf16TilingData TilingForCall(int64_t m, int64_t k, int64_t n, int64_t topk, int64_t experts,
                                        int64_t max_recv, double limit, const std::string& mode, uint32_t weight_type,
                                        bool trans_w);
    StreamAllocations allocations_;

    PlatformInfo platform_;
    MegaMoeBf16TilingData tiling_{};
    torch::Tensor Context(const torch::Tensor& like);

    void* SymmetricBuffer() const;
    std::size_t SymmetricBufferBytes() const;
    uintptr_t address_;
    int64_t bytes_;
    int rank_;
    int world_size_;
    uint64_t ffts_addr_;
    torch::Tensor context_;
    torch::Tensor workspace_;
    c10::optional<c10::Stream> context_stream_;
    c10::optional<c10::Stream> workspace_stream_;
    uint32_t udma_stages_;
    bool weight_before_gmm2_;
    int ranks_per_node_;

    int context_rank_ = -1;
    int context_world_size_ = -1;
};

int64_t buffer_size(int64_t max_tokens, int64_t hidden, int64_t intermediate, int64_t topk, int64_t world,
                    int64_t local_experts, int64_t max_recv, bool need_grad);
}  // namespace deepep::megamoe::bf16
