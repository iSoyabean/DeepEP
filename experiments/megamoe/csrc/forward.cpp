// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "plan.hpp"
#include "balance.hpp"
#include <ATen/core/dispatch/Dispatcher.h>
#include "bench_launch_barrier.hpp"
#include "shared_bf16.hpp"
#include "w8a8_udma_policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <ATen/MemoryOverlap.h>
#include "kernel_launch.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_peermem.hpp"
#include "kernels/mega_moe/timer/ascend_timer.hpp"
#include "kernels/mega_moe/quantized/mega_moe_optimized_launch.hpp"
#include "kernels/mega_moe/quantized/mega_moe_optimized_tiling.hpp"

namespace deepep::megamoe {

static int64_t W8ForwardStagingBytes(const MegaMoeTilingData& t)
{
    const int64_t readyBytes = (CeilDiv<int64_t>(t.maxOutputSize, 256) + t.moeExpertPerRank) * 64;
    int64_t dispatchScratch = 0;
#ifdef DEEPEP_MEGAMOE_UDMA
    if (t.udmaStages & MegaMoeTransport::ForwardDispatch) {
        const int64_t wire = AlignUp(int64_t{2} * t.h, int64_t{512}) + AlignUp(int64_t{4} * t.topK, int64_t{512}) + 512;
        dispatchScratch = int64_t{t.aicNum} * t.dispatchBufferConfig.bufferCount * wire;
        if (MegaMoeTransport::UseSmallRecordDispatchWindow(t)) {
            const int64_t recordBytes = t.bf16Dispatch
                ? MegaMoeImpl::Bf16DispatchLayout(t.h, t.topK).wireBytes
                : MegaMoeImpl::CalcQuantTokenScaleBytes(t.h, 1, t.topK, true);
            dispatchScratch = std::max(dispatchScratch,
                int64_t{t.aicNum} * MegaMoeTransport::kDispatchSmallRecordRows * recordBytes);
        }
    }
#endif
    return readyBytes + dispatchScratch;
}

std::tuple<torch::Tensor, torch::Tensor> Plan::forward(
    torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
    c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
    c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
    c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> out, bool use_optimized,
    c10::optional<double> activation_clamp, const std::vector<torch::Tensor>& shared_mx, uint32_t udma_stages)
{
    TORCH_CHECK(!activation_clamp.has_value() || (std::isfinite(*activation_clamp) && *activation_clamp > 0.0 &&
                                                  *activation_clamp <= std::numeric_limits<float>::max()),
                "activation_clamp must be None or finite positive FP32");
    const bool is_a8w4 = weight1.scalar_type() == torch::kUInt8;
    if (!is_a8w4) use_optimized = false;
    TORCH_CHECK(use_optimized || (!requires_optimized_ && (!is_a8w4 || !activation_clamp) && !compute_replay_),
                "The requested MegaMoE mode requires the optimized kernel");
    TORCH_CHECK(!local_buffer_.defined() || compute_replay_,
                "Local compute requires prepare_local_compute before forward; communication is forbidden");
    TORCH_CHECK(!tiling_.topkWeightsPrefetch, "Use training_forward on the W8A8 training plan");
    CheckTensor(x, 2, "x");
    CheckTensor(topk_ids, 2, "topk_ids");
    CheckTensor(topk_weights, 2, "topk_weights");
    CheckTensor(weight1, 3, "weight1");
    CheckTensor(weight2, 3, "weight2");
    CheckTensor(weight_scales1, 4, "weight_scales1");
    CheckTensor(weight_scales2, 4, "weight_scales2");
    const bool prequantized = x_scales.has_value();
    TORCH_CHECK(x.scalar_type() == (prequantized ? c10::ScalarType::Float8_e4m3fn : torch::kBFloat16),
                "x must be BF16, or FP8 E4M3 with E8M0 scales");
    if (prequantized) {
        CheckTensor(*x_scales, 2, "x_scales");
        TORCH_CHECK(x_scales->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                        x_scales->sizes() == torch::IntArrayRef({x.size(0), CeilDiv(x.size(1), int64_t{32})}),
                    "x_scales must be E8M0 [BS, H/32]");
    }
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must be int32");
    TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32, "topk_weights must be float32");
    if (timer.has_value()) {
#ifndef DEEPEP_MEGAMOE_TIMER
        TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before passing timer");
#endif
        TORCH_CHECK(is_a8w4, "MegaMoE timer is supported only by the A8W4 wave kernel");
        CheckTensor(*timer, 1, "timer");
        TORCH_CHECK(timer->scalar_type() == torch::kInt64, "timer must be int64");
        TORCH_CHECK(timer->numel() == AscendTimer::TOTAL_BUFFER_SIZE, "timer must contain exactly ",
                    AscendTimer::TOTAL_BUFFER_SIZE, " int64 values");
    }
    TORCH_CHECK(weight2.scalar_type() == weight1.scalar_type(), "weight1 and weight2 must use the same dtype");
    TORCH_CHECK(is_a8w4 || weight1.scalar_type() == c10::ScalarType::Float8_e4m3fn,
                "weight1/weight2 must be packed E2M1 uint8 (A8W4) or FP8 E4M3 (A8W8)");
    TORCH_CHECK(weight_scales1.scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                    weight_scales2.scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                "weight scales must be FP8 E8M0 tensors");
    for (const auto* tensor : {&topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2}) {
        TORCH_CHECK(tensor->device() == x.device(), "MegaMoE tensors must be on the same NPU");
    }
    for (const auto* tensor : {&x_scales, &timer, &out}) {
        TORCH_CHECK(!tensor->has_value() || tensor->value().device() == x.device(),
                    "optional MegaMoE tensors must be on the same NPU");
    }
    const int64_t bs = x.size(0), h = x.size(1), topk = topk_ids.size(1);
    const int64_t experts = weight1.size(0), hidden = is_a8w4 ? weight1.size(1) : tiling_.hiddenDim;
    TORCH_CHECK(bs > 0 && h >= 1024 && h <= 8192 && h % 32 == 0, "invalid x shape for A5 MegaMoE");
    TORCH_CHECK(topk >= 1 && topk <= 32 && topk_ids.sizes() == topk_weights.sizes() && topk_ids.size(0) == bs,
                "top-k tensors must have matching [bs, topk] shapes");
    TORCH_CHECK(hidden >= 512 && hidden <= 8192 && hidden % 256 == 0, "invalid weight1 hiddenDim");
    bool row_major_weight = false;
    if (is_a8w4) {
        TORCH_CHECK(weight1.size(2) == h / 2 && weight2.sizes() == torch::IntArrayRef({experts, h, hidden / 4}),
                    "Expected packed A8W4 weights [E,2F,H/2] and [E,H,F/2]");
    } else {
        const bool canonical = weight1.sizes() == torch::IntArrayRef({experts, hidden, h}) &&
                               weight2.sizes() == torch::IntArrayRef({experts, h, hidden / 2});
        row_major_weight = weight1.sizes() == torch::IntArrayRef({experts, h, hidden}) &&
                           weight2.sizes() == torch::IntArrayRef({experts, hidden / 2, h});
        TORCH_CHECK(canonical || row_major_weight,
                    "A8W8 weights must use [E,2F,H]/[E,H,F] or [E,H,2F]/[E,F,H]");
    }
    TORCH_CHECK(weight_scales1.sizes() == torch::IntArrayRef({experts, hidden, CeilDiv(h, int64_t{64}), 2}),
                "weight_scales1 shape must be [local_experts, hiddenDim, ceil(h/64), 2]");
    TORCH_CHECK(weight_scales2.sizes() == torch::IntArrayRef({experts, h, CeilDiv(hidden / 2, int64_t{64}), 2}),
                "weight_scales2 shape must be [local_experts, h, ceil(hiddenDim/2/64), 2]");
    TORCH_CHECK(x.device() == workspace_.device() && bs == tiling_.bs && h == tiling_.h &&
                    hidden == tiling_.hiddenDim && topk == tiling_.topK && experts == tiling_.moeExpertPerRank &&
                    is_a8w4 == (tiling_.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4),
                "Input/device/weights differ from the prepared plan");

    const bool has_shared = shared_weight1.has_value();
    TORCH_CHECK(shared_mx.empty() || (has_shared && !is_a8w4 && (shared_mx.size() == 4 || shared_mx.size() == 6)),
                "Expected MXFP8 shared weights and optional quantized shared X");
    const bool shared_w4 = has_shared && is_a8w4;
    TORCH_CHECK(shared_weight2.has_value() == has_shared && shared_weight_scales1.has_value() == shared_w4 &&
                    shared_weight_scales2.has_value() == shared_w4,
                "all four shared weight and scale tensors must be supplied together");
    int64_t shared_experts = 0;
    bool shared_weight_fp8 = false;
    if (shared_w4) {
        CheckTensor(*shared_weight1, 3, "shared_weight1");
        CheckTensor(*shared_weight2, 3, "shared_weight2");
        CheckTensor(*shared_weight_scales1, 4, "shared_weight_scales1");
        CheckTensor(*shared_weight_scales2, 4, "shared_weight_scales2");
        shared_experts = shared_weight1->size(0);
        TORCH_CHECK(shared_experts > 0 && shared_experts <= std::numeric_limits<uint32_t>::max(),
                    "shared expert count must be positive and fit uint32");
        for (const auto* tensor :
             {&*shared_weight1, &*shared_weight2, &*shared_weight_scales1, &*shared_weight_scales2}) {
            TORCH_CHECK(tensor->device() == x.device(), "shared tensors must be on the same device as x");
        }
        const auto shared_dtype = shared_weight1->scalar_type();
        shared_weight_fp8 = shared_dtype == c10::ScalarType::Float8_e4m3fn;
        TORCH_CHECK(
            (shared_dtype == torch::kUInt8 || shared_weight_fp8) && shared_weight2->scalar_type() == shared_dtype,
            "shared weights must use the same dtype, packed E2M1 uint8 or FP8 E4M3 NZ storage");
        TORCH_CHECK(shared_weight_scales1->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                        shared_weight_scales2->scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                    "shared weight scales must be FP8 E8M0");
        const int64_t packing = shared_weight_fp8 ? 1 : 2;
        TORCH_CHECK(shared_weight1->sizes() == torch::IntArrayRef({shared_experts, hidden, h / packing}) &&
                        shared_weight2->sizes() == torch::IntArrayRef({shared_experts, h, (hidden / 2) / packing}),
                    "shared weights must match routed H and hiddenDim with the selected packing");
        TORCH_CHECK(shared_weight_scales1->sizes() ==
                            torch::IntArrayRef({shared_experts, hidden, CeilDiv(h, int64_t{64}), 2}) &&
                        shared_weight_scales2->sizes() ==
                            torch::IntArrayRef({shared_experts, h, CeilDiv(hidden / 2, int64_t{64}), 2}),
                    "shared scales must match [S, N, ceil(K/64), 2] for each shared weight");
    }

    TORCH_CHECK(shared_experts == tiling_.sharedExpertNum, "Shared experts differ from the prepared plan");
    if (use_optimized) {
        TORCH_CHECK(optimized_available(), "The optimized MegaMoE kernel is unavailable for this plan");
        TORCH_CHECK(!has_shared || shared_weight_fp8, "The optimized MegaMoE kernel requires FP8 shared weights");
    }
    torch::Tensor y = out.has_value() ? *out : torch::empty(x.sizes(), x.options().dtype(torch::kBFloat16));
    CheckTensor(y, 2, "out");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && y.sizes() == x.sizes(), "out must be BF16 [BS, H]");
    torch::Tensor expert_tokens =
        compute_replay_ ? replay_counts_ : torch::empty({experts}, x.options().dtype(torch::kInt32));

    const auto stream = c10_npu::getCurrentNPUStream();
    auto ptr = [](const torch::Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); };
    auto opt = [&](const c10::optional<torch::Tensor>& tensor) { return tensor ? ptr(*tensor) : nullptr; };
    if (use_optimized) {
        const auto* tiling = reinterpret_cast<const uint8_t*>(optimized_tiling_.get());
        MegaMoeOptimizedTilingData clamped_tiling;
        if (activation_clamp) {
            clamped_tiling = *optimized_tiling_;
            clamped_tiling.clampLimit = static_cast<float>(*activation_clamp);
            tiling = reinterpret_cast<const uint8_t*>(&clamped_tiling);
        }
        mega_moe_optimized_kernel_do(platform_.block_dim, platform_.ub, stream.stream(), is_a8w4, ptr(context_), ptr(x),
                                     opt(x_scales), ptr(topk_ids), ptr(topk_weights), ptr(weight1), ptr(weight2),
                                     ptr(weight_scales1), ptr(weight_scales2), opt(shared_weight1), opt(shared_weight2),
                                     opt(shared_weight_scales1), opt(shared_weight_scales2), ptr(y), ptr(expert_tokens),
                                     ptr(workspace_), opt(timer), tiling, ffts_, compute_replay_);
    } else {
        std::vector<torch::Tensor> shared;
        if (has_shared && !is_a8w4) {
            TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "W8A8 shared projection requires original BF16 X");
            CheckTensor(*shared_weight2, 3, "shared_l2_weights");
            shared = {x, *shared_weight1, *shared_weight2, torch::empty({2, bs, shared_weight2->size(2)}, x.options())};
            shared.insert(shared.end(), shared_mx.begin(), shared_mx.end());
        }
        SharedBF16Launch local(shared, x, 0, StreamAllocations{}, false, false, platform_.block_dim);
        auto launch_tiling = tiling_;
        launch_tiling.udmaStages = udma_stages;
        launch_tiling.w8a8RowMajorWeight = row_major_weight;
        if (activation_clamp) launch_tiling.clampLimit = static_cast<float>(*activation_clamp);
        if (local.args.f) ConfigureSharedWaveRouting(launch_tiling, platform_.ub);
        auto staging = is_a8w4 ? torch::Tensor{} : torch::empty({W8ForwardStagingBytes(launch_tiling)}, x.options().dtype(torch::kUInt8));
        if (staging.defined()) {
            const int64_t readyBytes = (CeilDiv<int64_t>(launch_tiling.maxOutputSize, 256) +
                                        launch_tiling.moeExpertPerRank) * 64;
            staging.narrow(0, 0, readyBytes).zero_();
        }
        mega_moe_kernel_do(platform_.block_dim, platform_.ub, stream.stream(), is_a8w4, ptr(context_), ptr(x),
                           opt(x_scales), ptr(topk_ids), ptr(topk_weights), ptr(weight1), ptr(weight2),
                           ptr(weight_scales1), ptr(weight_scales2), opt(shared_weight1), opt(shared_weight2),
                           opt(shared_weight_scales1), opt(shared_weight_scales2), ptr(y), ptr(expert_tokens),
                           ptr(workspace_), opt(timer), reinterpret_cast<const uint8_t*>(&launch_tiling), ffts_,
                           shared_weight_fp8, &local.args, staging.defined() ? ptr(staging) : nullptr);
    }
    // The direct kernel launch bypasses the PyTorch dispatcher; record that
    // every argument remains live until the current NPU stream reaches it.
    for (const auto* tensor : {&x, &topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2,
                               &workspace_, &context_, &y, &expert_tokens}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    if (timer.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(timer->storage().data_ptr(), stream);
    }
    if (shared_w4) {
        for (const auto* tensor :
             {&*shared_weight1, &*shared_weight2, &*shared_weight_scales1, &*shared_weight_scales2}) {
            c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
        }
    }
    if (x_scales) {
        c10_npu::NPUCachingAllocator::recordStream(x_scales->storage().data_ptr(), stream);
    }
    if (local_buffer_.defined()) {
        c10_npu::NPUCachingAllocator::recordStream(local_buffer_.storage().data_ptr(), stream);
    }
    if (use_optimized && is_a8w4 && !has_shared) {
        replay_counts_ = expert_tokens;
    } else {
        replay_counts_ = torch::Tensor();
    }
    return {y, expert_tokens};
}

torch::Tensor AllocateW8A8Timer(const torch::Tensor& like, uint32_t groups, int64_t rows, int64_t ffn, int64_t experts,
                                int64_t topk, bool fp32_topk, bool backward, bool recompute, int64_t sharedElements,
                                bool flexbal)
{
#ifndef DEEPEP_MEGAMOE_TIMER
    TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before capturing training timers");
#endif
    using namespace MegaMoeTrainTimer;
    constexpr int64_t tile = 256;
    const int64_t h = like.size(1);
    TORCH_CHECK(groups > 0 && groups <= kMaxCoreGroups, "unsupported W8A8 Timer AIC count");
    const int64_t rowTiles = CeilDiv(rows, tile) + experts;
    const int64_t coreTiles = CeilDiv(rowTiles * CeilDiv(std::max(h, ffn), tile), int64_t{groups}) + experts;
    const int64_t dw1Tiles = experts * CeilDiv(CeilDiv(2 * ffn, tile) * CeilDiv(h, tile), int64_t{groups});
    // Each GMM1 tile produces up to two 128-row activation records. Wave and
    // expert boundaries can assign one additional tile to the same core.
    const int64_t activationTiles = CeilDiv(rowTiles * CeilDiv(ffn, tile), int64_t{groups}) + rowTiles;
    // A shared activation fragment records four 1024-element stripes per AIV0.
    const int64_t sharedTiles = CeilDiv(sharedElements, int64_t{4096} * groups);
    // A second peer span and an X replay can each add a record per expert.
    const int64_t dispatchTiles = recompute ? 0 : rowTiles + 2 * experts;
    // Each borrowed dW2 tile may split one dHp wait into two intervals.
    const int64_t dw2Tiles = recompute ? 0 : experts * CeilDiv(CeilDiv(ffn, tile) * CeilDiv(h, tile), int64_t{groups});
    const int64_t sharedBackwardTiles = sharedElements && backward
        ? 2 * CeilDiv(like.size(0), int64_t{MegaMoeImpl::kBf16SharedDownRows}) : 0;
    const int64_t bound = backward ? std::max({coreTiles + dw2Tiles + sharedBackwardTiles, dw1Tiles, dispatchTiles})
                                   : 2 * activationTiles + sharedTiles;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    // The requested all-flag diagnostic can produce more records than GEMM
    // tasks. Keep the same 256MiB per-phase hard limit below.
    const int64_t diagnosticBound = backward ? std::max(bound + 16, int64_t{768}) : bound + 16;
#else
    const int64_t diagnosticBound = bound + 16;
#endif
    const int64_t capacity = AlignUp(std::max(diagnosticBound, int64_t{64}), int64_t{64});
    TORCH_CHECK(capacity <= kMaxCapacity, "W8A8 Timer task capacity exceeds supported bound");
    const Layout layout{static_cast<int>(groups * 3), static_cast<int>(capacity),
                        flexbal ? DYNAMIC_TYPE_COUNT : kUpstreamDynamicTypes};
    const int64_t elements = layout.Elements(!backward || !recompute);
    const int64_t budgetMiB = flexbal ? 272LL * DYNAMIC_TYPE_COUNT / 40 : 256;
    TORCH_CHECK(elements * 8 <= budgetMiB * 1024 * 1024, "W8A8 Timer exceeds its per-phase budget");
    auto timer = torch::zeros({elements}, like.options().dtype(torch::kInt64));
    const std::vector<int64_t> header{kMagic,
                                      backward ? (recompute ? kVersion : kBackwardWaveVersion) : kForwardWaveVersion,
                                      groups * 3,
                                      capacity,
                                      backward,
                                      FIXED_TIMING_COUNT,
                                      layout.dynamicTypes,
                                      kMetadataWords,
                                      rows,
                                      like.size(0),
                                      h,
                                      ffn,
                                      experts,
                                      topk,
                                      fp32_topk,
                                      recompute ? 0 : 2};
    timer.narrow(0, 0, kHeaderWords).copy_(torch::tensor(header, torch::kInt64));
    return timer;
}

std::tuple<std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>>
QuantizeSharedW8A8(const torch::Tensor& gateUp, const torch::Tensor& down)
{
    // The dispatcher schema defaults to packed FP4. Match the explicit E4M3
    // dtype of the Python reference for both forward and dgrad scales.
    static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow("npu::npu_dynamic_block_mx_quant", "");
    auto quantize = [&](const torch::Tensor& weight) {
        CheckTensor(weight, 3, "shared weight");
        TORCH_CHECK(weight.size(0) == 1 && weight.scalar_type() == torch::kBFloat16,
                    "expected a single BF16 shared expert");
        c10::Stack stack{weight[0], std::string("rint"), static_cast<int64_t>(at::kFloat8_e4m3fn),
                         int64_t{0}, 0.0};
        op.callBoxed(&stack);
        TORCH_CHECK(stack.size() == 3, "invalid shared quantization result");
        return std::vector<torch::Tensor>{stack[0].toTensor(), stack[1].toTensor(), stack[2].toTensor()};
    };
    auto first = quantize(gateUp);
    auto second = quantize(down);
    std::vector<torch::Tensor> forward{first[0], first[1].view(torch::kUInt8).flatten(1),
                                        second[0], second[1].view(torch::kUInt8).flatten(1)};
    return {std::move(forward), std::move(first), std::move(second)};
}

W8A8ForwardState Plan::training_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor p, torch::Tensor w1,
                                        torch::Tensor w2, torch::Tensor s1, torch::Tensor s2, torch::Tensor out,
                                        double limit, bool save_gate_up, bool save_dispatched_x, bool capture_timer,
                                        bool fp32_topk, const StreamAllocations& inputs,
                                        const std::vector<torch::Tensor>& shared, bool dispatch_bf16, uint32_t udma_stages,
                                      c10::optional<MegaMoeBalance::ReplicaDescriptor> replica, const std::vector<torch::Tensor>& home,
                                      bf16::BalancePlan* planner, const std::vector<torch::Tensor>& plannerInputs,
                                      bool proportional, bool fixedOwner)
{
    TORCH_CHECK(planner ? plannerInputs.size() == 3 && replica && !home.empty() : plannerInputs.empty(),
                "A fused rank launch requires logical IDs, mapping, workspace and direct home operands");
    TORCH_CHECK(tiling_.topkWeightsPrefetch == 1 && std::isfinite(limit) && limit >= 0 &&
                    limit <= std::numeric_limits<float>::max(),
                "Invalid W8A8 training plan or SwiGLU clamp");
    const int64_t m = tiling_.bs, h = tiling_.h, n = tiling_.hiddenDim;
    const int64_t e = tiling_.moeExpertPerRank, k = tiling_.topK, capacity = tiling_.maxOutputSize;
    auto check = [&](const torch::Tensor& t, torch::IntArrayRef dimensions, torch::ScalarType dtype, const char* name) {
        TORCH_CHECK(t.defined() && t.device() == workspace_.device() && t.is_contiguous() &&
                        t.sizes() == dimensions && t.scalar_type() == dtype, name,
                    " must be contiguous and match the prepared W8A8 training plan");
    };
    constexpr auto fp8 = c10::ScalarType::Float8_e4m3fn;
    constexpr auto e8m0 = c10::ScalarType::Float8_e8m0fnu;
    check(x, {m, h}, torch::kBFloat16, "x");
    check(out, {m, h}, torch::kBFloat16, "out");
    check(ids, {m, k}, torch::kInt32, "topk_idx");
    check(p, {m, k}, fp32_topk ? torch::kFloat32 : torch::kBFloat16, "topk_weights");
    const auto slots = w1.defined() && w1.dim() == 3 ? w1.size(0) : 0;
    TORCH_CHECK(slots == e || (replica && !home.empty() && slots == e / 2 && e % 2 == 0),
                "Compact replica weights require direct home weights");
    check(w1, {slots, n, h}, fp8, "l1_weights");
    check(w2, {slots, h, n / 2}, fp8, "l2_weights");
    check(s1, {slots, n, CeilDiv(h, int64_t{64}), 2}, e8m0, "l1_scales");
    check(s2, {slots, h, CeilDiv(n / 2, int64_t{64}), 2}, e8m0, "l2_scales");
    for (const auto* input : {&x, &ids, &p, &w1, &w2, &s1, &s2}) {
        TORCH_CHECK(DisjointContiguous(out, *input), "W8A8 output must not overlap an input");
    }

    auto options = x.options();
    // Offsets and the route metadata have the same autograd lifetime. Keep
    // returned counts separate so holding counts cannot pin saved metadata.
    const int64_t routeColumns = MegaMoeImpl::META_INFO_SIZE;
    const int64_t offsetWords = replica ? AlignUp(e + 1, int64_t{128}) : 0;
    auto metadata = torch::empty({offsetWords + capacity * routeColumns}, options.dtype(torch::kInt32));
    W8A8ForwardState saved{
        torch::empty({e}, options.dtype(torch::kInt32)),
        replica ? metadata.narrow(0, 0, e + 1) : torch::Tensor{},
        save_dispatched_x ? torch::empty({capacity, h}, options.dtype(dispatch_bf16 ? torch::kBFloat16 : fp8))
                          : torch::Tensor{},
        save_dispatched_x && !dispatch_bf16 ? torch::empty({capacity, h / 32}, options.dtype(e8m0)) : torch::Tensor{},
        metadata.narrow(0, offsetWords, capacity * routeColumns).view({capacity, routeColumns}),
        save_gate_up ? torch::empty({(capacity + 31) / 32 * 32, n + n / 32 + (limit > 0 ? 3 * (n / 16) : 0)},
                                    options.dtype(torch::kUInt8))
                     : torch::Tensor{},
        torch::Tensor{}};
    auto tiling = tiling_;
    if (replica) tiling.savedExpertOffsets = reinterpret_cast<uint64_t>(saved.offsets.data_ptr());
    tiling.udmaStages = W8A8TrainingTransport(udma_stages, tiling.h);
    tiling.bf16RouteWeight = !fp32_topk;
    tiling.saveClipMasks = limit > 0;
    tiling.clampLimit = limit > 0 ? static_cast<float>(limit) : std::numeric_limits<float>::max();
    const auto stream = c10_npu::getCurrentNPUStream();
    auto ptr = [](const torch::Tensor& t) { return t.defined() ? static_cast<uint8_t*>(t.data_ptr()) : nullptr; };
    // Saved planes, routes and counts are allocated on this launch stream.
    for (const auto* tensor : {&x, &ids, &out}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    for (const auto* tensor : {&p, &w1, &w2, &s1, &s2}) {
        inputs.RecordIfForeign(*tensor);
    }
    if (stream.unwrap() != training_plan_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(context_.storage().data_ptr(), stream);
        c10_npu::NPUCachingAllocator::recordStream(workspace_.storage().data_ptr(), stream);
    }
    SharedBF16Launch local(shared, x, limit, inputs, false, false, platform_.block_dim);
    if (save_dispatched_x && dispatch_bf16) {
        TORCH_CHECK(fits_bf16_dispatch_, "Insufficient symmetric window for saved BF16 Dispatch");
        ConfigureSavedBf16Dispatch(tiling, platform_.ub);
    }
    if (!home.empty()) {
        TORCH_CHECK(replica && home.size() == 4 && e % 2 == 0, "Direct home weights require physical slots");
        const int64_t homeShapes[][4] = {
            {e / 2, n, h}, {e / 2, n, CeilDiv(h, int64_t{64}), 2},
            {e / 2, h, n / 2}, {e / 2, h, CeilDiv(n / 2, int64_t{64}), 2}};
        for (size_t i = 0; i < home.size(); ++i) {
            const bool scale = i % 2;
            check(home[i], at::IntArrayRef(homeShapes[i], scale ? 4 : 3),
                  scale ? e8m0 : fp8, "resident expert plane");
            TORCH_CHECK(DisjointContiguous(out, home[i]), "W8A8 output must not overlap home weights");
            inputs.RecordIfForeign(home[i]);
            tiling.homeMX[i] = reinterpret_cast<uint64_t>(home[i].data_ptr());
        }
    }
    if (local.args.f) ConfigureSharedWaveRouting(tiling, platform_.ub);
    if (capture_timer) {
        const int64_t sharedElements = local.args.f ? m * local.args.f : 0;
        saved.timer =
            AllocateW8A8Timer(x, platform_.aic, capacity, n / 2, e, k, fp32_topk, false, !save_gate_up, sharedElements,
                              replica.has_value());
    }
    const bool flexbal = replica.has_value();
    // FlexBal's MTE wave overlaps column-ready returns with the next wave.
    constexpr uint32_t forwardUdma = MegaMoeTransport::ForwardDispatch | MegaMoeTransport::ForwardCombine;
    uint8_t* staging = nullptr;
    if (!flexbal || (tiling.udmaStages & forwardUdma)) {
        const auto bytes = W8ForwardStagingBytes(tiling);
        if (!forward_staging_.defined() || forward_staging_.numel() < bytes)
            forward_staging_ = torch::empty({bytes}, options.dtype(torch::kUInt8));
        c10_npu::NPUCachingAllocator::recordStream(forward_staging_.storage().data_ptr(), stream);
        staging = ptr(forward_staging_);
    }
    auto replicaLaunch = replica.value_or(MegaMoeBalance::ReplicaDescriptor{});
    replicaLaunch.words[MegaMoeBalance::kForwardWeightSlotBase] = e - slots;
    deepep::megamoe::bench::AlignLaunch(stream.stream());
    if (planner)
        planner->rank_plan(plannerInputs[0], ids, plannerInputs[1], plannerInputs[2], capacity,
                           proportional, fixedOwner);
    mega_moe_w8a8_training_forward_do(
        platform_.block_dim, platform_.ub, stream.stream(), ptr(context_), ptr(x), ptr(ids), ptr(p), ptr(w1), ptr(w2),
        ptr(s1), ptr(s2), ptr(out), ptr(saved.counts), ptr(workspace_), ptr(saved.dispatch), ptr(saved.scales),
        ptr(saved.routes), ptr(saved.gate_up), staging, reinterpret_cast<const uint8_t*>(&tiling), ffts_,
        ptr(saved.timer), &local.args, replicaLaunch);
    return saved;
}

}  // namespace deepep::megamoe

namespace deepep::megamoe::bf16 {
namespace {

torch::Tensor AllocateTrainingSavedState(const MegaMoeBF16Impl::TrainingSavedStateLayout& savedStateLayout,
                                         const torch::Tensor& like)
{
    // The compact ordinary-BF16 layout begins at cumsumOffset=0. Embedded
    // layouts still skip their ptrA payload here. Keep only
    // the metadata/control portion zero-initialized; gate/up planes are written
    // by every valid forward tile.
    const uint64_t initOffset = savedStateLayout.cumsumOffset;
    const uint64_t initBytes = savedStateLayout.legacyBytes - initOffset;
    TORCH_CHECK(savedStateLayout.ptrAOffset <= initOffset && initOffset <= savedStateLayout.legacyBytes &&
                    savedStateLayout.legacyBytes <= savedStateLayout.totalBytes &&
                    savedStateLayout.totalBytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "invalid MegaMoe BF16 training saved-state initialization range");

    auto savedState =
        torch::empty({static_cast<int64_t>(savedStateLayout.totalBytes)}, like.options().dtype(torch::kUInt8));
    savedState.narrow(0, static_cast<int64_t>(initOffset), static_cast<int64_t>(initBytes)).zero_();
    return savedState;
}

}  // namespace

ForwardResult BF16Plan::forward(torch::Tensor out, torch::Tensor x, torch::Tensor topkIds, torch::Tensor topkWeights,
                                torch::Tensor weight1, torch::Tensor weight2, int64_t maxRecvTokens, double swigluLimit,
                                const std::string& save_gmm1_output, bool captureTimer, bool saveDispatchedX,
                                const std::vector<torch::Tensor>& shared)
{
    TORCH_CHECK(address_ != 0, "training operator has been closed");
    TORCH_CHECK(out.defined(), "y must be a defined output tensor");
    const int64_t sharedElements = shared.size() == 4 ? shared[3].numel() / 2 : 0;
    const torch::Tensor timer = captureTimer
        ? AllocateTimer(x, topkWeights, weight1, weight2, maxRecvTokens, 0, save_gmm1_output, sharedElements)
        : torch::Tensor();
    auto context = Context(x);
    CheckTensor(x, 2, "x");
    CheckTensor(topkIds, 2, "topk_ids");
    CheckTensor(topkWeights, 2, "topk_weights");
    CheckTensor(weight1, 3, "weight1");
    CheckTensor(weight2, 3, "weight2");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(topkIds.scalar_type() == torch::kInt32, "topk_ids must be int32");
    const auto topkWeightType = TopkWeightType(topkWeights.scalar_type());
    const auto topkWeightBytes = MegaMoeBF16Impl::TopkWeightBytes(topkWeightType);
    TORCH_CHECK(weight1.scalar_type() == torch::kBFloat16, "weight1 must be bfloat16");
    TORCH_CHECK(weight2.scalar_type() == torch::kBFloat16, "weight2 must be bfloat16");
    TORCH_CHECK(topkWeights.sizes() == topkIds.sizes(), "topk_weights shape must match topk_ids");
    TORCH_CHECK(x.size(0) == topkIds.size(0), "x and topk_ids must have the same token count");

    CheckTensor(out, 2, "y");
    TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.device() == x.device() && out.sizes() == x.sizes(),
                "y must have the same BF16 shape and NPU device as x");
    at::assert_no_internal_overlap(out);
    for (const auto* input : {&context, &x, &topkIds, &topkWeights, &weight1, &weight2}) {
        at::assert_no_overlap(out, *input);
    }

    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t topk = topkIds.size(1);
    const int64_t expertPerRank = weight1.size(0);
    const auto weightLayout = ResolveWeightLayout(weight1, weight2, k);
    const int64_t n = weightLayout.n;
    TORCH_CHECK(shared.empty() || shared.size() == 4, "Expected X, shared W1, W2 and Gate/Up");
    SharedBF16Launch local(shared, x, swigluLimit, allocations_, false);
    local.AllocateBf16ForwardFlags(x, platform_.aic);
    auto tiling = TilingForCall(m, k, n, topk, expertPerRank, maxRecvTokens, swigluLimit,
                                weight_before_gmm2_ ? save_gmm1_output : "none", topkWeightType, weightLayout.transW);

    tiling.shared = local.args;
    const auto savedStateLayout = MakeSavedStateLayout(tiling, k, n, maxRecvTokens);
    const MegaMoeBF16Impl::DispatchOutputLayout dispatchOutputLayout(k, maxRecvTokens, topkWeightBytes);
    // Both unpermute implementations overwrite every output token row once.
    // ExpertTokenNumCopyOut likewise writes all local-expert entries, so these
    // returned tensors do not need a device-wide pre-clear.
    auto expertTokenNums = torch::empty({expertPerRank}, topkIds.options().dtype(torch::kInt32));
    // Inference uses only the working route indices and prefixes up to this offset.
    auto routingState = weight_before_gmm2_
                            ? AllocateTrainingSavedState(savedStateLayout, x)
                            : torch::zeros({static_cast<int64_t>(savedStateLayout.savedTokenCountsOffset)},
                                           x.options().dtype(torch::kUInt8));
    torch::Tensor dispatchOutput;
    if (weight_before_gmm2_ && saveDispatchedX) {
        dispatchOutput =
            torch::empty({static_cast<int64_t>(dispatchOutputLayout.totalBytes)}, x.options().dtype(torch::kUInt8));
    }
    ClearWindowControl();

    const auto stream = c10_npu::getCurrentNPUStream();
    auto ptr = [](const torch::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    const uint32_t block_dim = platform_.aic;
    deepep::megamoe::bench::AlignLaunch(stream.stream(), weight_before_gmm2_);
    if (timer.defined()) {
        mega_moe_bf16_forward_timer_kernel_do(block_dim, stream.stream(), ptr(context), ptr(x), ptr(topkIds),
                                              ptr(topkWeights), ptr(weight1), ptr(weight2), ptr(out),
                                              ptr(expertTokenNums), ptr(routingState),
                                              dispatchOutput.defined() ? ptr(dispatchOutput) : nullptr, ptr(workspace_),
                                              reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_, ptr(timer));
    } else {
        mega_moe_bf16_forward_kernel_do(block_dim, stream.stream(), ptr(context), ptr(x), ptr(topkIds),
                                        ptr(topkWeights), ptr(weight1), ptr(weight2), ptr(out), ptr(expertTokenNums),
                                        ptr(routingState), dispatchOutput.defined() ? ptr(dispatchOutput) : nullptr,
                                        ptr(workspace_), reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_);
    }
    // The remaining outputs and scratch were allocated on the kernel stream.
    for (const auto* tensor : {&x, &topkIds, &topkWeights, &weight1, &weight2, &out}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    if (stream.unwrap() != context_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(context.storage().data_ptr(), stream);
    }
    if (stream.unwrap() != workspace_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(workspace_.storage().data_ptr(), stream);
    }
    if (weight_before_gmm2_) {
        allocations_.RememberAllocation(routingState);
        if (dispatchOutput.defined()) allocations_.RememberAllocation(dispatchOutput);
    }
    return {out, expertTokenNums, weight_before_gmm2_ ? routingState : torch::Tensor(), dispatchOutput, timer};
}

}  // namespace deepep::megamoe::bf16
