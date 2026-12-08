// Copyright (c) 2026, Lu Lu
// Isolate W8A8 training policies from ordinary inference and BF16.
#define MegaMoeImpl MegaMoeW8A8TrainingImpl
#define MegaMoeTrainW8A8 MegaMoeW8A8Training

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_launch.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "common/mega_moe_constants.hpp"
#if defined(__NPU_DEVICE__)
#include "mega_moe_wave_a8w8.hpp"
#include "stage/mega_moe_shared_bf16.hpp"
#include "common/w8a8_admission.hpp"
#endif

using namespace AscendC;

// Training uses the same Wave, selecting its pre-GMM2 route weighting.
__schedmode__(1) __global__
    __mix__(1, 2) void mega_moe_w8a8_training_forward(GM_ADDR context, GM_ADDR x, GM_ADDR ids, GM_ADDR p, GM_ADDR w1,
                                                      GM_ADDR w2, GM_ADDR s1, GM_ADDR s2, GM_ADDR y, GM_ADDR counts,
                                                      GM_ADDR workspace, GM_ADDR dispatch, GM_ADDR scales,
                                                      GM_ADDR routes, GM_ADDR gateUp, GM_ADDR staging,
                                                      MegaMoeTilingData tiling, uint64_t ffts_addr, GM_ADDR timerAddr,
                                                      MegaMoeImpl::SharedBF16Args shared, GM_ADDR replica)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    if (!MegaMoeBalance::Admitted(tiling.rankAdmission, tiling.epWorldSize)) return;
    util_set_ffts_config(ffts_addr);
    MegaMoeTrainTimerDevice timer;
    timer.Init(timerAddr);
    timer.Start(MegaMoeTrainTimer::KERNEL_TIMING);
    MegaMoeImpl::MegaMoeA8W8Wave<bfloat16_t, bfloat16_t, float, fp8_e4m3fn_t, 4, MegaMoeImpl::COMBINE_NO_QUANT, true,
                                 false>
        op;
    op.Init(context, x, ids, p, w1, w2, nullptr, s1, s2, nullptr, nullptr, nullptr, nullptr, nullptr, y, counts,
            workspace, &tiling, nullptr);
    op.BindReplica(replica);
    op.BindTrainingState(dispatch, scales, routes, gateUp, staging);
    op.SetTrainingTimer(timer.Enabled() ? &timer : nullptr);
    op.ProcessWithSharedExpert(shared);
    timer.End(MegaMoeTrainTimer::KERNEL_TIMING);
    timer.FlushDynamicCounts();
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_w8a8_training_forward_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, uint8_t* context, uint8_t* x, uint8_t* ids, uint8_t* p,
    uint8_t* w1, uint8_t* w2, uint8_t* s1, uint8_t* s2, uint8_t* y, uint8_t* counts, uint8_t* workspace,
    uint8_t* dispatch, uint8_t* scales, uint8_t* routes, uint8_t* gate_up, uint8_t* staging, const uint8_t* tiling_host,
    uint64_t ffts_addr, uint8_t* timer, const MegaMoeImpl::SharedBF16Args* shared, uint8_t* replica)
{
    const auto& tiling = *reinterpret_cast<const MegaMoeTilingData*>(tiling_host);
    mega_moe_w8a8_training_forward<<<block_dim, ub_bytes, stream>>>(context, x, ids, p, w1, w2, s1, s2, y, counts,
                                                                    workspace, dispatch, scales, routes, gate_up,
                                                                    staging, tiling, ffts_addr, timer, *shared, replica);
}
