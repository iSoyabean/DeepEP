// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

namespace MegaMoeImpl {
struct SharedMXPair {
    uint64_t data, scale;
};
enum class SharedWaveFlag : uint32_t { InputHandshake, GateUpDone, ActivationDone, RoutedTilePending, Count };
enum class Bf16SharedForwardFlag : uint32_t { RouteReady, GateUpDone, RoutedTileSubmitted, ActivationDone, Count };
constexpr uint32_t kBf16SharedDownRows = 128;
constexpr uint32_t kBf16SharedDownColumns = 256;
constexpr uint32_t kMxSharedBackwardRows = 256;
// One dense shared MLP on local tokens. Gate and Up occupy separate [M,F] planes.
struct SharedBF16Args {
    uint64_t x, w1, w2, gateUp, activation, output;
    uint64_t dy, dh, dz, dxGate, dxUp, dw1, dw2;
    uint32_t m, h, f, recompute;
    float limit;
    uint32_t useRoutedQuantizedInput;
    uint32_t quantizeBackwardTokens;
    SharedMXPair mxX, mxW1, mxW2, mxActivation;
    SharedMXPair mxDy, mxW1T, mxW2T, mxXToken, mxDyToken;
    SharedMXPair mxDz, mxDzToken, mxActivationToken;
    uint64_t waveFlags;
    uint32_t fp32WeightGrad;
};
}  // namespace MegaMoeImpl
