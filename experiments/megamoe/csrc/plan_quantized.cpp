// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "plan.hpp"
#include "plan_optimized.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include <acl/acl.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "check.hpp"
#include "shmem.h"
#include "csrc/runtime/session.hpp"
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_workspace.hpp"
#include "kernels/mega_moe/mc2_common/mc2_moe_context.hpp"
#include "plan_quantized_buffers.hpp"

namespace deepep::megamoe {
namespace {

// Raw launches allocate the kernel-visible WorkspaceInfo regions,
// the AscendC system workspace, and a 50 MiB reserve.
constexpr int64_t kReservedWorkspaceBytes = 50LL * 1024LL * 1024LL;

int64_t LegacyBufferSize(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden)
{
    TORCH_CHECK(world >= 2 && world <= 128 && experts >= 1 && experts <= 128 && tokens >= 1 && tokens <= 65536 &&
                    topk >= 1 && topk <= 32 && topk <= world * experts && hidden >= 1024 && hidden <= 8192 &&
                    hidden % 64 == 0,
                "Invalid buffer shape");
    // The buffer outlives BS/weight-mode changes, so reserve the decode rail/count layout.
    const MegaMoeImpl::PeermemSizeParams params{
        tokens, topk, hidden, experts, world, 2, 1, false, false, MegaMoeImpl::TOPO_TYPE_MTE, true};
    return AlignUp<int64_t>(MegaMoeImpl::EXCEPTION_DUMP_REGION_SIZE + MegaMoeImpl::CalcPeermemLeastSize(params),
                            2LL << 20);
}

uint32_t DispatchCopyBytes(const MegaMoeTilingData& t)
{
    const uint32_t token = AlignUp(t.h, uint32_t{256});
    const uint32_t scale = AlignUp(CeilDiv(t.h, uint32_t{32}), uint32_t{32});
    const uint32_t weights = t.topkWeightsPrefetch ? AlignUp(t.topK * uint32_t{sizeof(float)}, 32U) : 0U;
    return token + scale + weights;
}

MegaMoeDispatchBufferConfig DispatchConfig(const MegaMoeTilingData& t, uint32_t ub)
{
    MegaMoeDispatchBufferConfig c{};
    // Compact-route receive stores at most one local-expert index per source
    // token.  The old mask route used numMaxTokens * topK here.
    const uint64_t total = static_cast<uint64_t>(t.numMaxTokensPerRank);
    const uint64_t aligned = AlignUp(total, uint64_t{256});
    c.copyBufferBytes = t.bf16Dispatch ? MegaMoeImpl::Bf16DispatchLayout(t.h, t.topK).slotBytes : DispatchCopyBytes(t);
    const uint32_t fixed =
        AlignUp(t.epWorldSize * t.moeExpertPerRank * 4U, 32U) + AlignUp(t.moeExpertPerRank * 4U, 32U);
    c.routeItemsPerBatch = static_cast<int32_t>(std::min<uint64_t>(aligned, BASE_RECV_ROUTE_ITEMS_PER_BATCH));
    c.routeBatchCount = static_cast<int32_t>(CeilDiv(total, static_cast<uint64_t>(c.routeItemsPerBatch)));
    const uint32_t route = static_cast<uint32_t>(c.routeItemsPerBatch);
    const uint32_t without_slots = fixed + route * sizeof(int32_t);
    const uint32_t budget = ub > without_slots ? ub - without_slots : 0U;
    c.bufferCount = std::clamp(static_cast<int32_t>(budget / (c.copyBufferBytes + 32U)), MIN_DISPATCH_BUFFER_COUNT,
                               MAX_DISPATCH_BUFFER_COUNT);
    if (static_cast<uint64_t>(c.routeItemsPerBatch) < total) {
        const uint32_t fixed_with_slots = fixed + static_cast<uint32_t>(c.bufferCount) * (c.copyBufferBytes + 32U);
        const uint32_t route_budget = ub > fixed_with_slots ? ub - fixed_with_slots : 0U;
        uint32_t expanded = route_budget / sizeof(int32_t);
        expanded = expanded / 256U * 256U;
        expanded = static_cast<uint32_t>(std::min<uint64_t>(expanded, aligned));
        if (expanded > static_cast<uint32_t>(c.routeItemsPerBatch)) {
            c.routeItemsPerBatch = static_cast<int32_t>(expanded);
            c.routeBatchCount = static_cast<int32_t>(CeilDiv(total, static_cast<uint64_t>(expanded)));
        }
    }
    return c;
}

MegaMoeSendMaskBufferConfig SendMaskConfig(const MegaMoeTilingData& t, uint32_t fixed, uint32_t owned_experts,
                                           uint32_t ub)
{
    MegaMoeSendMaskBufferConfig c{};
    const uint64_t total = static_cast<uint64_t>(t.numMaxTokensPerRank) * t.topK;
    const uint64_t aligned = AlignUp(total, uint64_t{256});
    c.routeItemsPerBatch = static_cast<int32_t>(std::min<uint64_t>(aligned, BASE_SEND_ROUTE_ITEMS_PER_BATCH));
    c.routeBatchCount = static_cast<int32_t>(CeilDiv(total, static_cast<uint64_t>(c.routeItemsPerBatch)));
    auto route_slot_bytes = [&](uint32_t route_items) {
        // A batch can begin in the middle of a token's top-k segment.  Reserve
        // one matched index per covered token, including both boundary tokens.
        const uint64_t matched = CeilDiv<uint64_t>(static_cast<uint64_t>(route_items) + t.topK - 1U, t.topK);
        const uint64_t valid_index_bytes = AlignUp<uint64_t>(matched * sizeof(int32_t), 32U);
        return static_cast<uint32_t>(route_items / 8U + valid_index_bytes);
    };
    c.bufferBytes = route_slot_bytes(static_cast<uint32_t>(c.routeItemsPerBatch));
    const uint32_t route_bytes = static_cast<uint32_t>(c.routeItemsPerBatch) * 4U;
    const uint32_t without_masks = fixed + 2U * route_bytes;
    const uint32_t budget = ub > without_masks ? ub - without_masks : 0U;
    c.bufferCount = std::min(static_cast<int32_t>(budget / c.bufferBytes), MAX_SEND_MASK_BUFFER_COUNT);
    const uint64_t pushes = static_cast<uint64_t>(c.routeBatchCount) * owned_experts;
    if (pushes > 0 && static_cast<uint64_t>(c.bufferCount) > pushes) {
        c.bufferCount = static_cast<int32_t>(pushes);
    }
    c.bufferCount = std::max(c.bufferCount, MIN_SEND_MASK_BUFFER_COUNT);
    if (static_cast<uint64_t>(c.routeItemsPerBatch) < total) {
        const uint64_t fixed_with_padding =
            static_cast<uint64_t>(fixed) + static_cast<uint64_t>(c.bufferCount) * (32U + 2U * sizeof(int32_t));
        const uint64_t route_budget = ub > fixed_with_padding ? ub - fixed_with_padding : 0U;
        const uint64_t ring_bits =
            static_cast<uint64_t>(c.bufferCount) +
            CeilDiv<uint64_t>(static_cast<uint64_t>(c.bufferCount) * sizeof(int32_t) * 8U, t.topK);
        uint64_t expanded = route_budget * 8U / (2U * sizeof(int32_t) * 8U + ring_bits);
        expanded = expanded / 256U * 256U;
        expanded = std::min<uint64_t>(expanded, aligned);
        if (expanded > static_cast<uint64_t>(c.routeItemsPerBatch)) {
            c.routeItemsPerBatch = static_cast<int32_t>(expanded);
            c.routeBatchCount = static_cast<int32_t>(CeilDiv(total, static_cast<uint64_t>(expanded)));
            c.bufferBytes = route_slot_bytes(static_cast<uint32_t>(expanded));
        }
    }
    return c;
}

uint64_t HostFlagElements(const MegaMoeTilingData& t)
{
    const uint64_t waves = CeilDiv<uint64_t>(t.maxOutputSize, 256U);
    const uint64_t wave_slots = waves * MegaMoeImpl::INT_CACHELINE;
    uint64_t count = static_cast<uint64_t>(t.moeExpertPerRank) *
                     (wave_slots + wave_slots + static_cast<uint64_t>(MegaMoeImpl::INT_CACHELINE) * t.aicNum);
    const bool is_w4 = t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4 ||
                       t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A4W4 ||
                       t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A4W4_NZ;
    if (is_w4 || (t.topoType == MegaMoeImpl::TOPO_TYPE_MTE && t.combineQuantMode == MegaMoeImpl::COMBINE_NO_QUANT)) {
        // Pairwise GMM2/combine publishes one sequence per AIC.
        count += static_cast<uint64_t>(t.aicNum) * MegaMoeImpl::INT_CACHELINE;
    }
    if (t.topoType == MegaMoeImpl::TOPO_TYPE_MTE && (t.combineQuantMode != MegaMoeImpl::COMBINE_NO_QUANT ||
                                                     t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4)) {
        // Match WorkspaceInfo: the atomic A8W4 path owns one counter per M-group,
        // while quantized Combine retains one ready slot per AIC.
        const uint64_t ready_slots_per_expert = t.combineQuantMode == MegaMoeImpl::COMBINE_NO_QUANT
                                                    ? wave_slots
                                                    : static_cast<uint64_t>(t.aicNum) * MegaMoeImpl::INT_CACHELINE;
        count += static_cast<uint64_t>(t.moeExpertPerRank) * ready_slots_per_expert;
    }
    if (t.topoType == MegaMoeImpl::TOPO_TYPE_MTE && t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4 &&
        t.combineQuantMode == MegaMoeImpl::COMBINE_NO_QUANT && t.sharedExpertNum == 0U) {
        count += static_cast<uint64_t>(t.aicNum) * MegaMoeImpl::INT_CACHELINE;
    }
    if (t.sharedExpertNum > 0U) {
        count += CeilDiv<uint64_t>(t.bs, 256U) * t.sharedExpertNum * MegaMoeImpl::INT_CACHELINE;
        if (t.topoType == MegaMoeImpl::TOPO_TYPE_MTE && t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4) {
            count += 4ULL * t.aicNum * MegaMoeImpl::INT_CACHELINE;
        }
    }
    return count + uint64_t(t.scratchWaveSlots) * MegaMoeImpl::INT_CACHELINE;
}

void SetSendMaskConfigs(MegaMoeTilingData& t, uint32_t ub, bool sharedMX = false)
{
    const uint32_t reset_per_core =
        static_cast<uint32_t>(CeilDiv(HostFlagElements(t), static_cast<uint64_t>(t.blockAivNum)));
    const uint32_t reset_count = std::min(reset_per_core, static_cast<uint32_t>(DISPATCH_RESET_BATCH));
    const uint32_t reset_bytes = AlignUp(reset_count, uint32_t{MegaMoeImpl::INT32_PER_256B}) * 4U;
    const uint32_t quant_out = AlignUp(t.h, 256U) + AlignUp(CeilDiv(t.h, 32U), 32U);
    const uint32_t quant_in = AlignUp(t.h, 128U) * 2U;
    const auto sharedPolicy = MegaMoeImpl::SelectSharedExpertPolicy(
        t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4, t.sharedExpertNum, t.bs);
    const uint32_t route_cores = sharedPolicy.routeAiv1Only || sharedMX ? t.aicNum : t.blockAivNum;
    const uint32_t max_experts = MegaMoeImpl::CalcSendMaskExpertCapacity(&t, route_cores);
    const uint32_t accumulator = AlignUp(max_experts * 4U, 32U);
    const uint32_t fixed = reset_bytes + 2048U + 2U * quant_out + 2U * quant_in + accumulator;
    const uint32_t experts = t.epWorldSize * t.moeExpertPerRank;
    const uint32_t base = experts / route_cores;
    t.sendMaskCoreCountWithExtraExpert = experts % route_cores;
    const bool rail = MegaMoeImpl::UseDecodeRailRouting(&t);
    t.sendMaskConfigForCoreWithExtraExpert =
        quantized_buffers::SendMaskConfig<MegaMoeSendMaskBufferConfig>(t, fixed, rail ? max_experts : base + 1U, ub);
    t.sendMaskConfigForCoreWithoutExtraExpert =
        quantized_buffers::SendMaskConfig<MegaMoeSendMaskBufferConfig>(t, fixed, rail ? max_experts : base, ub);
}

MegaMoeTilingData MakeTiling(int64_t bs, int64_t h, int64_t hidden_dim, int64_t topk, int64_t local_experts,
                             int64_t world, int64_t max_tokens, bool is_a8w4, int64_t shared_experts,
                             const PlatformInfo& p, bool w8a8_training)
{
    MegaMoeTilingData t{};
    t.moeExpertPerRank = static_cast<uint32_t>(local_experts);
    t.bs = static_cast<uint32_t>(bs);
    t.h = static_cast<uint32_t>(h);
    t.hiddenDim = static_cast<uint32_t>(hidden_dim);
    t.epWorldSize = static_cast<uint32_t>(world);
    t.blockNumPerEP = std::max(1U, p.aic / t.epWorldSize);
    t.numMaxTokensPerRank = static_cast<uint32_t>(max_tokens == 0 ? bs : max_tokens);
    t.maxOutputSize = InferenceMaxRecvTokens(t.numMaxTokensPerRank, t.epWorldSize, topk, local_experts);
    t.topK = static_cast<uint32_t>(topk);
    t.aicNum = p.aic;
    t.blockAivNum = p.aiv;
    t.combineQuantMode = MegaMoeImpl::COMBINE_NO_QUANT;
    t.clampLimit = std::numeric_limits<float>::max();
    t.groupedMatmulMode = is_a8w4 ? MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4 : MegaMoeImpl::GROUPED_MATMUL_MODE_GENERAL;
    t.topoType = MegaMoeImpl::TOPO_TYPE_MTE;
    // W8A8 carries its shared projections in SharedBF16Args; W4A8 uses the tiling field.
    t.sharedExpertNum = is_a8w4 ? static_cast<uint32_t>(shared_experts) : 0U;
    t.combineSyncSlotCountPerExpert = 0;
    t.topkWeightsPrefetch = 0;
    t.maxTilesPerExpert = 0;
    t.actMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActMode::SWIGLU);
    t.actSubMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActSubMode::DEFAULT);
    t.activationAlpha = 1.0F;
    t.activationBeta = 1.0F;
    // 按本次每卡 BS 选择，不用预分配容量；小 batch 缩短 wave，较早释放 GMM2。
    if (is_a8w4 && t.bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS) {
        const uint64_t gmm1_tasks_per_m_group =
            CeilDiv<uint64_t>(t.hiddenDim / MegaMoeImpl::ACTIVATION_N_HALF, MegaMoeImpl::GMM1_FUSED_TILE_N);
        t.mGroupsPerWave = MegaMoeImpl::WaveGroups(p.aic, gmm1_tasks_per_m_group, 1U, 2U, false);
    } else if (w8a8_training) {
        // Training schedules Gate and Up together, issuing two N256 MMADs per job.
        const uint64_t paired_gmm1_jobs = CeilDiv<uint64_t>(t.hiddenDim / MegaMoeImpl::ACTIVATION_N_HALF, 256U);
        const uint64_t gmm2_tiles = CeilDiv<uint64_t>(t.h, 256U);
        const uint32_t base_groups = MegaMoeImpl::WaveGroups(p.aic, paired_gmm1_jobs, gmm2_tiles, 1U);
        // A nonblocking Combine turn stops at the Wave boundary.
        t.mGroupsPerWave = AlignUp(base_groups, MegaMoeImpl::kW8A8CombineGroupsPerTurn);
    } else {
        // 大 batch 和 A8W8 的预算包括 GMM2 的最低任务量约束。
        const uint64_t gmm1_tiles = CeilDiv<uint64_t>(t.hiddenDim, 256U);
        const uint64_t gmm2_tiles = CeilDiv<uint64_t>(t.h, 256U);
        const uint32_t wg = MegaMoeImpl::WaveGroups(p.aic, gmm1_tiles, gmm2_tiles, 2U);
        if (t.bs <= 64U) {
            t.mGroupsPerWave = 8U;
        } else if (t.bs >= 512U && t.bs <= 1024U && gmm1_tiles <= 18U) {
            t.mGroupsPerWave = 3U;
        } else {
            t.mGroupsPerWave = wg < 4U ? 4U : wg;
        }
    }
    // Routed MTE Combine returns the slot after all send lanes finish the Wave.
    if (shared_experts == 0 && MegaMoeImpl::WaveScratchRows(
                                   t.maxOutputSize, t.mGroupsPerWave * MegaMoeImpl::L1_TILE_M_256) < t.maxOutputSize) {
        t.scratchWaveSlots = MegaMoeImpl::kWaveScratchSlots;
    }
    t.isPerExpertWeightTensor = false;
    t.dispatchBufferConfig =
        quantized_buffers::DispatchConfig<MegaMoeDispatchBufferConfig>(t, DispatchCopyBytes(t), p.ub);
    SetSendMaskConfigs(t, p.ub);
    quantized_buffers::SetUnpermuteConfigs<MegaMoeUnpermuteBufferConfig>(t, p.ub);
    return t;
}

}  // namespace

void ConfigureSavedBf16Dispatch(MegaMoeTilingData& tiling, uint32_t ub)
{
    tiling.bf16Dispatch = 1;
    tiling.dispatchBufferConfig = DispatchConfig(tiling, ub);
}
void ConfigureSharedWaveRouting(MegaMoeTilingData& tiling, uint32_t ub)
{
    SetSendMaskConfigs(tiling, ub, true);
}

uint32_t InferenceMaxRecvTokens(uint32_t max_tokens, uint32_t world, uint32_t topk, uint32_t local_experts)
{
    // Each source token can select each local expert at most once.
    const uint64_t rows = uint64_t(max_tokens) * world * std::min(topk, local_experts);
    TORCH_CHECK(rows <= UINT32_MAX, "Inference receive capacity exceeds 32-bit tiling");
    return static_cast<uint32_t>(rows);
}

void FillPeerAddresses(uint64_t* addresses, void* window, int64_t world)
{
    for (int64_t peer = 0; peer < world; ++peer) {
        void* address = aclshmem_ptr(window, static_cast<int32_t>(peer));
        TORCH_CHECK(address != nullptr, "MegaMoE cannot resolve SHMEM peer ", peer);
        addresses[peer] = reinterpret_cast<uint64_t>(address);
    }
}

Plan::Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world,
           int64_t max_tokens, bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts,
           uint64_t symmetric_address, int64_t symmetric_bytes, int64_t local_rank, bool route_weight_before_quant,
           bool variable_token_counts, c10::optional<torch::Tensor> workspace_hint, bool w8a8_training,
           int64_t max_recv_tokens)
    : ffts_(ffts)
{
    CheckTensor(example, 2, "plan input");
    TORCH_CHECK(example.size(0) > 0 && example.size(0) <= max_tokens && max_tokens <= 65536,
                "Plan BS must be in [1, max_tokens], max_tokens <= 65536");
    TORCH_CHECK(intermediate >= 256 && intermediate <= 4096 && intermediate % 128 == 0,
                "Plan intermediate_hidden must be divisible by 128, in [256,4096]");
    TORCH_CHECK(shared_experts >= 0 && shared_experts <= (is_a8w4 ? 8 : 1),
                "Invalid shared expert count for the selected MMA type");
    TORCH_CHECK(ranks_per_node == 0 || (ranks_per_node > 0 && ranks_per_node <= world && world % ranks_per_node == 0),
                "Plan ranks_per_node must divide EP");
    TORCH_CHECK(!w8a8_training || !is_a8w4, "Training requires W8A8");
    TORCH_CHECK(max_recv_tokens == 0 || (w8a8_training && max_recv_tokens > 0 && max_recv_tokens <= INT32_MAX),
                "Invalid W8A8 max_recv_tokens");
    fits_bf16_dispatch_ = w8a8_training && symmetric_bytes >= w8a8_training_buffer_size(world, experts, max_tokens,
                                                                                        topk, example.size(1), true);
    const auto required = w8a8_training
                              ? w8a8_training_buffer_size(world, experts, max_tokens, topk, example.size(1), false)
                              : LegacyBufferSize(world, experts, max_tokens, topk, example.size(1));
    const auto optimized_required =
        w8a8_training ? 0 : OptimizedBufferSize(world, experts, max_tokens, topk, example.size(1));
    TORCH_CHECK(local_rank >= -1 && local_rank < world, "Local rank must be -1 or a valid virtual EP rank");
    TORCH_CHECK(local_rank == -1 || (is_a8w4 && shared_experts == 0),
                "Local compute requires W4A8 and no shared experts");
    TORCH_CHECK(local_rank < 0 || !route_weight_before_quant, "Local compute does not support pre-quant routing");
    TORCH_CHECK(!route_weight_before_quant || (is_a8w4 && topk <= MegaMoeImpl::META_INFO_SIZE),
                "pre-quant routing requires A8W4 and topK<=8");
    TORCH_CHECK(!variable_token_counts || is_a8w4, "variable_token_counts requires A8W4");
    requires_optimized_ = local_rank >= 0 || route_weight_before_quant || variable_token_counts;
    const bool optimized_shape =
        !w8a8_training && (!is_a8w4 || example.size(1) % 256 == 0) && (is_a8w4 || shared_experts == 0);
    TORCH_CHECK(!requires_optimized_ || optimized_shape, "This MegaMoE mode requires a supported optimized shape");
    if (local_rank >= 0) {
        symmetric_bytes = std::max(required, optimized_required);
        local_buffer_ = torch::zeros({symmetric_bytes}, example.options().dtype(torch::kUInt8));
        symmetric_address = reinterpret_cast<uint64_t>(local_buffer_.data_ptr());
    }
    TORCH_CHECK(symmetric_address != 0 && symmetric_bytes >= required, "MegaMoE symmetric buffer needs ", required,
                " bytes, got ", symmetric_bytes);
    platform_ = GetPlatformInfo();
    tiling_ = MakeTiling(example.size(0), example.size(1), intermediate * 2, topk, experts, world, max_tokens, is_a8w4,
                         shared_experts, platform_, w8a8_training);
    tiling_.dispatchRanksPerNode = static_cast<uint32_t>(ranks_per_node);
    if (w8a8_training) {
        if (max_recv_tokens != 0) {
            tiling_.maxOutputSize = std::min(tiling_.maxOutputSize, static_cast<uint32_t>(max_recv_tokens));
        }
        tiling_.topkWeightsPrefetch = 1;
        const uint32_t wave_rows = tiling_.mGroupsPerWave * MegaMoeImpl::L1_TILE_M_256;
        tiling_.scratchWaveSlots = shared_experts == 0 && MegaMoeImpl::WaveScratchRows(
                                                              tiling_.maxOutputSize, wave_rows) < tiling_.maxOutputSize
                                       ? MegaMoeImpl::kWaveScratchSlots
                                       : 0U;
        tiling_.maxTilesPerExpert = CeilDiv(tiling_.maxOutputSize, MegaMoeImpl::L1_TILE_M_256) *
                                    CeilDiv(static_cast<uint32_t>(intermediate), 256U);
        tiling_.dispatchBufferConfig = DispatchConfig(tiling_, platform_.ub);
        SetSendMaskConfigs(tiling_, platform_.ub);
    }
    static_assert(sizeof(MegaMoeTilingData) == 264, "MegaMoE tiling ABI changed");
    const MegaMoeImpl::WorkspaceInfo info(nullptr, &tiling_);
    int64_t workspace_bytes = info.workspaceSize;
    if (optimized_shape && symmetric_bytes >= optimized_required) {
        auto optimized = MakeOptimizedPlan(
            tiling_.bs, tiling_.h, tiling_.hiddenDim, tiling_.topK, tiling_.moeExpertPerRank, tiling_.epWorldSize,
            tiling_.numMaxTokensPerRank, tiling_.maxOutputSize, is_a8w4, tiling_.sharedExpertNum,
            tiling_.dispatchRanksPerNode, platform_, route_weight_before_quant, variable_token_counts);
        workspace_bytes = std::max(workspace_bytes, optimized.workspace_bytes);
        optimized_tiling_ = std::move(optimized.tiling);
    }
    TORCH_CHECK(!requires_optimized_ || optimized_available(),
                "This MegaMoE mode requires a symmetric buffer sized for the optimized kernel");
    const int64_t reserve = static_cast<int64_t>(platform_.system_workspace) + kReservedWorkspaceBytes;
    TORCH_CHECK(workspace_bytes >= 0 && workspace_bytes <= std::numeric_limits<int64_t>::max() - reserve,
                "MegaMoE workspace size overflow");
    const int64_t bytes = workspace_bytes + reserve;
    if (workspace_hint.has_value()) {
        CheckTensor(*workspace_hint, 1, "workspace_hint");
        TORCH_CHECK(workspace_hint->device() == example.device() && workspace_hint->scalar_type() == torch::kUInt8,
                    "workspace_hint must be uint8 on the plan device");
    }
    workspace_ = workspace_hint.has_value() && workspace_hint->numel() >= bytes
                     ? *workspace_hint
                     : torch::empty({bytes}, example.options().dtype(torch::kUInt8));
    context_ = torch::empty({static_cast<int64_t>(sizeof(Mc2Aclnn::Mc2MoeContext))}, workspace_.options());
    if (w8a8_training) {
        training_plan_stream_ = c10_npu::getCurrentNPUStream(example.get_device()).unwrap();
    }

    // peer 地址和 context 只在准备阶段解析，不在每次 forward 中重新分配、同步拷贝。
    Mc2Aclnn::Mc2MoeContext context{};
    const int rank = local_rank >= 0 ? static_cast<int>(local_rank) : aclshmem_my_pe();
    TORCH_CHECK(rank >= 0 && rank < world && world <= Mc2Aclnn::HCCL_MAX_RANK_SIZE, "Invalid SHMEM rank/world: ", rank,
                "/", world);
    context.epRankId = static_cast<uint32_t>(rank);
    context.rankSizePerServer = static_cast<uint32_t>(world);
    if (local_rank >= 0) {
        std::fill_n(context.epHcclBuffer_, world, symmetric_address);
    } else {
        FillPeerAddresses(context.epHcclBuffer_, reinterpret_cast<void*>(symmetric_address), world);
    }
    ASCEND_DEEPEP_CHECK_ACL(
        aclrtMemcpy(context_.data_ptr(), sizeof(context), &context, sizeof(context), ACL_MEMCPY_HOST_TO_DEVICE));
}

int64_t w8a8_training_buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                                  bool bf16_dispatch)
{
    TORCH_CHECK(world >= 2 && world <= 128 && experts >= 1 && experts <= 128 && tokens >= 1 && tokens <= 65536 &&
                    topk >= 1 && topk <= 32 && topk <= world * experts && hidden >= 1024 && hidden <= 8192 &&
                    hidden % 64 == 0,
                "Invalid buffer shape");
    // The buffer outlives BS/weight-mode changes. Reserve the decode rail/count
    // layout as well; prefill continues to bind its original device offsets.
    const MegaMoeImpl::PeermemSizeParams params{
        tokens, topk, hidden, experts, world, 2, 1, true, false, MegaMoeImpl::TOPO_TYPE_MTE, true, bf16_dispatch};
    return AlignUp<int64_t>(MegaMoeImpl::EXCEPTION_DUMP_REGION_SIZE + MegaMoeImpl::CalcPeermemLeastSize(params),
                            2LL << 20);
}

int64_t buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                    bool require_optimized)
{
    const auto legacy_bytes = LegacyBufferSize(world, experts, tokens, topk, hidden);
    const auto limit = Session::kMegaMoeCapacityLimit;
    TORCH_CHECK(legacy_bytes <= limit, "MegaMoE legacy SHMEM needs ", legacy_bytes, " bytes, limit is ", limit);
    const auto optimized_bytes = OptimizedBufferSize(world, experts, tokens, topk, hidden);
    if (optimized_bytes <= limit) {
        return std::max(legacy_bytes, optimized_bytes);
    }
    TORCH_CHECK(!require_optimized, "MegaMoE optimized SHMEM needs ", optimized_bytes, " bytes, limit is ", limit);
    return legacy_bytes;
}

}  // namespace deepep::megamoe
