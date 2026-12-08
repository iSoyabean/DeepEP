// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>
#include <tuple>
#include <torch/extension.h>

#include "host_utils.hpp"
#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"

namespace deepep::megamoe::bf16 {

int64_t balance_buffer_size(int64_t world, int64_t hidden, int64_t intermediate, int64_t home_experts,
                            int64_t replica_slots);
int64_t rank_planner_window_size(int64_t world, int64_t home_experts);

// One instance borrows the appended part of one SymmBuffer. Callers serialize
// it with that buffer's existing stream/lock and invoke collectives in the
// same order on every rank. Physical weights are per-call autograd state.
class BalancePlan {
public:
    BalancePlan(uintptr_t address, int64_t bytes, int64_t base_offset, int rank, int world, torch::Tensor like,
                int64_t hidden, int64_t intermediate, int64_t home_experts, int64_t replica_slots);

    std::tuple<torch::Tensor, torch::Tensor> moonep_plus(torch::Tensor counts, int64_t capacity);
    void enable_rank_planner();
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rank_outputs(torch::Tensor ids, bool capture = false);
    torch::Tensor rank_control(uint64_t signature, bool error, bool deferred);
    void rank_plan(torch::Tensor ids, torch::Tensor physical, torch::Tensor map, torch::Tensor work, int64_t capacity, bool proportional,
                   c10::optional<uint64_t> signature, c10::optional<torch::Tensor> probabilities, bool fixed_owner);
    void publish_mx(torch::Tensor w1, torch::Tensor w2, torch::Tensor s1, torch::Tensor s2, torch::Tensor mapping,
                    c10::optional<torch::Tensor> admission, uint64_t publication_epoch = 0,
                    c10::optional<torch::Tensor> replica_ready = c10::nullopt);
    torch::Tensor make_forward_descriptor(torch::Tensor mapping, torch::Tensor ready, bool owner_push = false,
                                          c10::optional<torch::Tensor> replica_cache = c10::nullopt,
                                          bool staged_udma_pull = false);
    torch::Tensor read_mx_publication() const;
    void close();
    uint32_t aic_workers() const { return platform_.aic; }
    uint64_t base_offset() const { return config_.baseOffset; }
    uint64_t buffer_bytes() const { return layout_.totalBytes; }

private:
    void CheckAlive() const;
    void CheckWeights(const torch::Tensor& first, const torch::Tensor& second, uint32_t experts) const;
    void CheckMap(const torch::Tensor& mapping) const;
    void CheckReplicaReady(const torch::Tensor& ready) const;
    void Record(const torch::Tensor& tensor) const;

    uintptr_t address_;
    int64_t capacity_bytes_;
    bool rank_enabled_ = false;
    PlatformInfo platform_;
    MegaMoeBalance::KernelConfig config_;
    MegaMoeBalance::WindowLayout layout_;
    torch::Tensor context_, admission_result_;
};

}  // namespace deepep::megamoe::bf16
