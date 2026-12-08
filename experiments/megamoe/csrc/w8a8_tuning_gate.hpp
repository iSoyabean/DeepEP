// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>

namespace deepep::megamoe {
// Opt-in policies have a separate kernel image. Other shapes, transports,
// save modes and activation contracts always use the baseline image.
inline bool UseW8A8Tuning(uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t ffn,
                         uint32_t topk, uint32_t experts, uint32_t transport, float limit,
                         bool shared_mx, bool saved_mx, bool replay_x, bool bf16_dispatch,
                         bool fp32_topk)
{
    (void)transport;
    (void)limit;
    (void)shared_mx;
    (void)saved_mx;
    (void)replay_x;
    (void)bf16_dispatch;
    (void)fp32_topk;
    return world >= 1 && tokens >= 1 && hidden >= 256 && (hidden % 256 == 0) &&
           ffn >= 256 && (ffn % 256 == 0) && topk >= 1 && experts >= 1;
}
} // namespace deepep::megamoe
