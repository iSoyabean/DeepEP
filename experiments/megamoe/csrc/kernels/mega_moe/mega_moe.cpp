// Copyright (c) 2026, Lu Lu
// MegaMoE direct-call entries for the shared DeepEP kernel library.
// Keep the wave implementations and their tiling layout independent of the launcher.
// The quantized and BF16 training entries share one compile configuration; the
// training kernels align to the quantized flag regime.
// Modified by SimpleBright_Man 2026
// Modified by xixing 2026
// Modified by guofanfeng 2026

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_launch.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "common/mega_moe_constants.hpp"
#if defined(__NPU_DEVICE__)
#include "mega_moe_wave_a8w8.hpp"
#include "mega_moe_wave_a8w4.hpp"
#endif

using namespace AscendC;

// Explicit types replace asc_opc dtype/format/tiling-key specialisation.
// A8W4's existing matmul prologue continues to interpret weights as NZ/C0_32.
// Batch scheduling preserves the old ACL schemMode=1 cross-core contract.
template <bool IsA8W4, bool FuseGateUp = false>
__schedmode__(1) __global__
    __mix__(1, 2) void mega_moe_kernel(GM_ADDR context, GM_ADDR x, GM_ADDR x_scales, GM_ADDR topk_ids,
                                       GM_ADDR topk_weights, GM_ADDR weight1, GM_ADDR weight2, GM_ADDR weight_scales1,
                                       GM_ADDR weight_scales2, GM_ADDR shared_weight1, GM_ADDR shared_weight2,
                                       GM_ADDR shared_weight_scales1, GM_ADDR shared_weight_scales2, GM_ADDR y,
                                       GM_ADDR expert_token_nums, GM_ADDR workspace, GM_ADDR timer,
                                       MegaMoeTilingData tiling, uint64_t ffts_addr)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    util_set_ffts_config(ffts_addr);
    constexpr int32_t kDispatchE4M3 = 4;
    if constexpr (IsA8W4) {
        MegaMoeImpl::MegaMoeA8W4Wave<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t, kDispatchE4M3,
                                     MegaMoeImpl::COMBINE_NO_QUANT, false, FuseGateUp>
            op;
        op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2, x_scales,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, &tiling, nullptr, timer);
        op.Process();
    } else {
        MegaMoeImpl::MegaMoeA8W8Wave<bfloat16_t, bfloat16_t, float, fp8_e4m3fn_t, kDispatchE4M3,
                                     MegaMoeImpl::COMBINE_NO_QUANT, false, false>
            op;
        op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2, x_scales,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, &tiling, nullptr);
        op.Process();
    }
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_kernel_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4, uint8_t* context, uint8_t* x, uint8_t* x_scales,
    uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2, uint8_t* weight_scales1,
    uint8_t* weight_scales2, uint8_t* shared_weight1, uint8_t* shared_weight2, uint8_t* shared_weight_scales1,
    uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* workspace, uint8_t* timer,
    const uint8_t* tiling_host, uint64_t ffts_addr)
{
    const auto& tiling = *reinterpret_cast<const MegaMoeTilingData*>(tiling_host);
    static_assert(sizeof(MegaMoeTilingData) == 224, "MegaMoE tiling ABI changed");
    // 按本次实际 BS 编译期特化；不改变 wave 预算、Dispatch/Combine 或共享专家策略。
    if (is_a8w4 && tiling.bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS) {
        mega_moe_kernel<true, true><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr);
    } else if (is_a8w4) {
        mega_moe_kernel<true, false><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr);
    } else {
        mega_moe_kernel<false><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr);
    }
}

// The Host pass needs only the launch signatures and shared tiling layout.
#include "mega_moe_bf16_tiling.hpp"
#if defined(__NPU_DEVICE__)
#include "mega_moe_wave_bf16.hpp"
#include "stage/mega_moe_shared_bf16.hpp"
#include "mega_moe_bf16_backward.hpp"
#endif

template <typename TopkWeightT>
__mix__(1, 2) __global__ __aicore__
    void mega_moe_bf16_forward(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1,
                               GM_ADDR weight2, GM_ADDR yOut, GM_ADDR expertTokenNumsOut, GM_ADDR trainingSavedStateGM,
                               GM_ADDR dispatchOutputGM, GM_ADDR forwardTransientWorkspaceGM, GM_ADDR timerAddr,
                               GM_ADDR replicaDescriptorGM, MegaMoeBf16TilingData tilingData)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    MegaMoeTrainTimerDevice timer;
    timer.Init(timerAddr);
    timer.Start(MegaMoeTrainTimer::KERNEL_TIMING);
    if (tilingData.plannerStatus) {
        // The planner event is complete on this stream. All lanes and all peers
        // must reject before route indexing or the first peer-window barrier.
        auto* status = reinterpret_cast<__gm__ int32_t*>(tilingData.plannerStatus);
        bool hasReplicas = false;
        for (uint32_t i = 0; i < tilingData.epWorldSize; ++i) {
            const int word = AscendC::ReadGmByPassDCache(status + i);
            if (word < 0) return;
            hasReplicas |= word != 0;
        }
        if (!hasReplicas) replicaDescriptorGM = nullptr;
    }
    if constexpr (g_coreType == AscendC::AIC) {
        if (tilingData.shared.w1) MegaMoeSharedBF16::ForwardGateUp(tilingData.shared, &timer);
    }
    MegaMoeImpl::MegaMoeBF16Forward<TopkWeightT> op;
    op.Init(context, x, topkIds, topkWeights, weight1, weight2, nullptr, nullptr, nullptr, nullptr, yOut,
            expertTokenNumsOut, nullptr, nullptr, nullptr, trainingSavedStateGM, &tilingData,
            forwardTransientWorkspaceGM, dispatchOutputGM);
    op.InitForwardWorkspace(forwardTransientWorkspaceGM);
    op.SetReplicaDescriptor(replicaDescriptorGM);
    op.SetTimer(timer.Enabled() ? &timer : nullptr);
    op.Process();
    if (timer.Enabled()) AscendC::PipeBarrier<PIPE_ALL>();
    timer.End(MegaMoeTrainTimer::KERNEL_TIMING);
    timer.FlushDynamicCounts();
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_forward_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids, uint8_t* topk_weights,
    uint8_t* weight1, uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* training_saved_state,
    uint8_t* dispatch_output, uint8_t* forward_transient_workspace, const uint8_t* tiling_host, uint64_t ffts_addr,
    uint8_t* replica_descriptor)
{
    (void)ffts_addr;
    const auto& tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    if (tiling.topkWeightType == 1U) {
        mega_moe_bf16_forward<float><<<block_dim, nullptr, stream>>>(
            context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
            dispatch_output, forward_transient_workspace, nullptr, replica_descriptor, tiling);
    } else {
        mega_moe_bf16_forward<bfloat16_t><<<block_dim, nullptr, stream>>>(
            context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
            dispatch_output, forward_transient_workspace, nullptr, replica_descriptor, tiling);
    }
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_forward_timer_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids, uint8_t* topk_weights,
    uint8_t* weight1, uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* training_saved_state,
    uint8_t* dispatch_output, uint8_t* forward_transient_workspace, const uint8_t* tiling_host, uint64_t ffts_addr,
    uint8_t* timer, uint8_t* replica_descriptor)
{
    (void)ffts_addr;
    const auto& tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    if (tiling.topkWeightType == 1U) {
        mega_moe_bf16_forward<float><<<block_dim, nullptr, stream>>>(
            context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
            dispatch_output, forward_transient_workspace, timer, replica_descriptor, tiling);
    } else {
        mega_moe_bf16_forward<bfloat16_t><<<block_dim, nullptr, stream>>>(
            context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
            dispatch_output, forward_transient_workspace, timer, replica_descriptor, tiling);
    }
}

template <typename TopkWeightT>
__mix__(1, 2) __global__ __aicore__
    void mega_moe_bf16_backward(GM_ADDR context, GM_ADDR gradY, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
                                GM_ADDR gradX, GM_ADDR gradTopkWeights, GM_ADDR gradWeight1, GM_ADDR gradWeight2,
                                GM_ADDR trainingSavedState, GM_ADDR dispatchOutput, GM_ADDR backwardWorkspace,
                                GM_ADDR timerAddr, GM_ADDR physicalMap, uint64_t balanceOffset, uint32_t homeExperts,
                                MegaMoeBf16TilingData tilingData)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    MegaMoeTrainTimerDevice timer;
    timer.Init(timerAddr);
    timer.Start(MegaMoeTrainTimer::KERNEL_TIMING);
    MegaMoeImpl::MegaMoeBF16Backward<TopkWeightT> op;
    op.Init(context, gradY, topkWeights, weight1, weight2, gradX, gradTopkWeights, gradWeight1, gradWeight2,
            trainingSavedState, dispatchOutput, backwardWorkspace, &tilingData);
    if (physicalMap) op.SetGradientMap(physicalMap, balanceOffset, homeExperts);
    op.SetTimer(timer.Enabled() ? &timer : nullptr);
    const bool hasShared = tilingData.shared.w1 != 0ULL;
    const bool publishDyDuringShared = hasShared && tilingData.replaySourceX != 0ULL;
    const bool overlapNoReplayDuringShared = hasShared && tilingData.replaySourceX == 0ULL;
    const bool hasInKernelRestore = tilingData.restoreReplicasInKernel != 0U && physicalMap != nullptr;
    const bool isSaveNone = tilingData.savedGateUpMode == MegaMoeBF16Impl::kSaveNone;
    const bool useGmDataGrad = MegaMoeBF16Impl::UseGmForBackwardDataGrad(tilingData.savedGateUpMode);
    const bool deferredSharedGrads = overlapNoReplayDuringShared && useGmDataGrad;
    const bool decoupledBeforeProcess = overlapNoReplayDuringShared && !useGmDataGrad;
    const bool w2PreRestored = hasShared && hasInKernelRestore && !deferredSharedGrads;
    const bool w1PreRestored = hasShared && hasInKernelRestore && isSaveNone;
    if (deferredSharedGrads) {
        MegaMoeSharedBF16::BackwardPipelinedEntry(tilingData.shared, op.SharedSyncAddr(), &timer);
    } else if (decoupledBeforeProcess) {
        MegaMoeSharedBF16::BackwardDecoupled(
            tilingData.shared, op.SharedSyncAddr(), &timer,
            [&]() __aicore__ { op.RunAiv0CommDuringShared(hasInKernelRestore, isSaveNone); });
        op.AdvanceAiv1SyncCounter(2);
    } else if (hasShared) {
        MegaMoeSharedBF16::Backward(tilingData.shared, &timer,
            [&]() __aicore__ { if (publishDyDuringShared) op.PublishReplay(); },
            [&]() __aicore__ {
                if (publishDyDuringShared) {
                    op.FetchReplayAndPublishDy();
                    if (hasInKernelRestore) {
                        op.RestoreReplicasDuringShared(isSaveNone ? MegaMoeBackwardRestore::RestoreStage::kBoth
                                                                  : MegaMoeBackwardRestore::RestoreStage::kW2Only);
                    }
                }
            });
    } else if (tilingData.replaySourceX) {
        if constexpr (g_coreType == AscendC::AIV) {
            op.PublishReplay();
            op.FetchReplay();
        }
        MegaMoeSharedBF16::Fence();
    }
    op.Process(publishDyDuringShared || decoupledBeforeProcess, decoupledBeforeProcess, w2PreRestored, w1PreRestored,
               deferredSharedGrads);
    if (timer.Enabled()) AscendC::PipeBarrier<PIPE_ALL>();
    timer.End(MegaMoeTrainTimer::KERNEL_TIMING);
    timer.FlushDynamicCounts();
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_backward_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* grad_y, uint8_t* topk_weights, uint8_t* weight1,
    uint8_t* weight2, uint8_t* grad_x, uint8_t* grad_topk_weights, uint8_t* grad_weight1, uint8_t* grad_weight2,
    uint8_t* training_saved_state, uint8_t* dispatch_output, uint8_t* backward_workspace, const uint8_t* tiling_host,
    uint64_t ffts_addr, uint32_t split_experts, uint8_t* physical_map, uint64_t balance_offset, uint32_t home_experts)
{
    (void)ffts_addr;
    auto tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    tiling.backwardSplitExperts = split_experts;
    if (tiling.topkWeightType == 1U) {
        mega_moe_bf16_backward<float><<<block_dim, nullptr, stream>>>(
            context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
            training_saved_state, dispatch_output, backward_workspace, nullptr, physical_map, balance_offset, home_experts, tiling);
    } else {
        mega_moe_bf16_backward<bfloat16_t><<<block_dim, nullptr, stream>>>(
            context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
            training_saved_state, dispatch_output, backward_workspace, nullptr, physical_map, balance_offset, home_experts, tiling);
    }
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_backward_timer_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* grad_y, uint8_t* topk_weights, uint8_t* weight1,
    uint8_t* weight2, uint8_t* grad_x, uint8_t* grad_topk_weights, uint8_t* grad_weight1, uint8_t* grad_weight2,
    uint8_t* training_saved_state, uint8_t* dispatch_output, uint8_t* backward_workspace, const uint8_t* tiling_host,
    uint64_t ffts_addr, uint32_t split_experts, uint8_t* timer, uint8_t* physical_map, uint64_t balance_offset,
    uint32_t home_experts)
{
    (void)ffts_addr;
    auto tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    tiling.backwardSplitExperts = split_experts;
    if (tiling.topkWeightType == 1U) {
        mega_moe_bf16_backward<float><<<block_dim, nullptr, stream>>>(
            context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
            training_saved_state, dispatch_output, backward_workspace, timer, physical_map, balance_offset, home_experts, tiling);
    } else {
        mega_moe_bf16_backward<bfloat16_t><<<block_dim, nullptr, stream>>>(
            context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
            training_saved_state, dispatch_output, backward_workspace, timer, physical_map, balance_offset, home_experts, tiling);
    }
}
