// Copyright (c) 2026, Lu Lu
#pragma once
#include "host_utils.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

namespace deepep::megamoe {
// Kept alive until the launch is enqueued on the stream that allocated the workspace.
struct SharedBF16Launch {
    MegaMoeImpl::SharedBF16Args args{};
    std::vector<torch::Tensor> scratch;

    void AllocateBf16ForwardFlags(const torch::Tensor& like, int64_t blocks)
    {
        if (!args.w1) return;
        const int64_t rows = MegaMoeImpl::kBf16SharedDownRows;
        const int64_t groups = (args.m + rows - 1) / rows;
        const int64_t coreFlags = static_cast<int64_t>(MegaMoeImpl::Bf16SharedForwardFlag::Count) * blocks;
        args.waveFlags = reinterpret_cast<uint64_t>(
            scratch.emplace_back(torch::zeros({coreFlags + groups, MegaMoeImpl::INT_CACHELINE},
                                              like.options().dtype(torch::kInt32))).data_ptr());
    }

    SharedBF16Launch(const std::vector<torch::Tensor>& tensors, const torch::Tensor& like, float limit,
                     const StreamAllocations& inputs, bool backward, bool recompute = false, int64_t blocks = 0,
                     bool fp32_weight_grad = false, bool allowBackwardTokenQuant = false,
                     bool allowRoutedQuantizedDy = false)
    {
        if (tensors.empty()) return;
        const size_t base = backward ? 6 : 4;
        bool mx = tensors.size() != base;
        const bool useRoutedQuantizedX = !backward && tensors.size() == base + 4;
        const bool useRoutedQuantizedDy = backward && allowRoutedQuantizedDy && tensors.size() == base + 4;
        const bool quantizeBackwardTokens = backward && allowBackwardTokenQuant && !recompute &&
                                            (useRoutedQuantizedDy || tensors.size() == base + 6);
        TORCH_CHECK(!mx || useRoutedQuantizedX || quantizeBackwardTokens ||
                        tensors.size() == base + (backward ? (recompute ? 14 : 10) : 6),
                    "Incomplete shared MXFP8 expert state");
        const int64_t m = like.size(0), h = like.size(1);
        const auto& w2 = tensors[2];
        TORCH_CHECK(w2.defined() && w2.dim() == 3, "shared_l2_weights must be 3D");
        const int64_t f = w2.size(2);
        TORCH_CHECK(f > 0 && f % 64 == 0 && f <= INT32_MAX / 2, "shared expert width must be a multiple of 64");
        auto input = [&](size_t idx, at::IntArrayRef shape, const char* name) {
            const auto& tensor = tensors[idx];
            CheckTensor(tensor, shape.size(), name);
            TORCH_CHECK(
                tensor.device() == like.device() && tensor.scalar_type() == torch::kBFloat16 && tensor.sizes() == shape,
                name, " must match the local BF16 shared expert");
            inputs.RecordIfForeign(tensor);
            return reinterpret_cast<uint64_t>(tensor.data_ptr());
        };
        auto grad = [&](size_t idx, at::IntArrayRef shape, const char* name) {
            const auto& tensor = tensors[idx];
            CheckTensor(tensor, shape.size(), name);
            const auto dtype = fp32_weight_grad ? torch::kFloat32 : torch::kBFloat16;
            TORCH_CHECK(tensor.device() == like.device() && tensor.scalar_type() == dtype && tensor.sizes() == shape,
                        name, " must match the local shared expert and requested gradient dtype");
            inputs.RecordIfForeign(tensor);
            return reinterpret_cast<uint64_t>(tensor.data_ptr());
        };
        // Routed MXFP8 forward only needs output, two quantized scratch
        // pairs, and wave flags. Their addresses stay local to this launch.
        const int64_t waveLines = blocks > 0
            ? static_cast<int64_t>(MegaMoeImpl::SharedWaveFlag::Count) * blocks + CeilDiv(m, int64_t{256}) : 0;
        const auto bytesFor = [](int64_t bytes) { return AlignUp(bytes, int64_t{512}); };
        const bool useArena = useRoutedQuantizedX && blocks > 0;
        uint64_t next = 0;
        if (useArena) {
            const auto bytes = bytesFor(2 * m * h) + bytesFor(m * h) + bytesFor(m * h / 32) +
                               bytesFor(m * f) + bytesFor(m * f / 32) +
                               bytesFor(waveLines * MegaMoeImpl::INT_CACHELINE * int64_t{4});
            next = reinterpret_cast<uint64_t>(
                scratch.emplace_back(torch::empty({bytes}, like.options().dtype(torch::kUInt8))).data_ptr());
        }
        auto allocate = [&](at::IntArrayRef shape, torch::ScalarType dtype) {
            if (useArena) {
                const auto start = next;
                int64_t bytes = c10::elementSize(dtype);
                for (const auto length : shape) bytes *= length;
                next += bytesFor(bytes);
                return start;
            }
            return reinterpret_cast<uint64_t>(
                scratch.emplace_back(torch::empty(shape, like.options().dtype(dtype))).data_ptr());
        };
        auto temp = [&](at::IntArrayRef shape) { return allocate(shape, like.scalar_type()); };
        args.m = m;
        args.h = h;
        args.f = f;
        args.limit = limit;
        args.recompute = recompute;
        args.useRoutedQuantizedInput = useRoutedQuantizedX || useRoutedQuantizedDy;
        args.x = input(0, {m, h}, "shared X");
        // The weight slots carry shape metadata in MXFP8 mode. The GEMMs consume the MX pairs below.
        if (!mx) {
            args.w1 = input(1, {1, 2 * f, h}, "shared_l1_weights");
            args.w2 = input(2, {1, h, f}, "shared_l2_weights");
        }
        args.gateUp = input(3, {2, m, f}, "shared Gate/Up");
        if (!mx || backward) args.activation = temp({m, f});
        if (backward) {
            args.dy = reinterpret_cast<uint64_t>(like.data_ptr());
            args.dh = temp({m, f});
            args.dz = temp({2, m, f});
            args.dxGate = temp({m, h});
            args.dxUp = temp({m, h});
            args.dw1 = grad(4, {1, 2 * f, h}, "shared dW1");
            args.dw2 = grad(5, {1, h, f}, "shared dW2");
            args.fp32WeightGrad = fp32_weight_grad;
        } else {
            args.output = temp({m, h});
        }
        if (mx) {
            size_t index = base;
            auto operand = [&](int64_t rows, int64_t k) -> MegaMoeImpl::SharedMXPair {
                const auto& q = tensors[index++];
                const auto& scale = tensors[index++];
                TORCH_CHECK(q.device() == like.device() && scale.device() == like.device() && q.is_contiguous() &&
                                scale.is_contiguous() && q.scalar_type() == at::kFloat8_e4m3fn &&
                                scale.scalar_type() == at::kByte && q.sizes() == at::IntArrayRef({rows, k}) &&
                                scale.sizes() == at::IntArrayRef({rows, k / 32}),
                            "Invalid shared MXFP8 operand");
                inputs.RecordIfForeign(q);
                inputs.RecordIfForeign(scale);
                return {reinterpret_cast<uint64_t>(q.data_ptr()), reinterpret_cast<uint64_t>(scale.data_ptr())};
            };
            auto quantBuffer = [&](int64_t elements) -> MegaMoeImpl::SharedMXPair {
                return {allocate({elements}, torch::kUInt8), allocate({elements / 32}, torch::kUInt8)};
            };
            if (!backward || recompute) {
                args.mxX = useRoutedQuantizedX ? quantBuffer(m * h) : operand(m, h);
                args.mxW1 = operand(2 * f, h);
            }
            if (backward) {
                int64_t pad = (m + 63) / 64 * 64;
                if (!useRoutedQuantizedDy) args.mxDy = operand(m, h);
                args.mxW1T = operand(2 * h, f);
                args.mxW2T = operand(f, h);
                args.quantizeBackwardTokens = quantizeBackwardTokens;
                args.mxXToken = quantizeBackwardTokens ? quantBuffer(h * pad) : operand(h, pad);
                args.mxDyToken = quantizeBackwardTokens ? quantBuffer(h * pad) : operand(h, pad);
                args.mxDz = quantBuffer(2 * m * f);
                args.mxDzToken = quantBuffer(2 * f * pad);
                args.mxActivationToken = quantBuffer(f * pad);
            } else {
                args.mxW2 = operand(h, f);
                args.mxActivation = quantBuffer(m * f);
            }
        }
        if (!backward && blocks > 0) {
            const int64_t rows = mx ? 256U : MegaMoeImpl::kBf16SharedDownRows;
            const int64_t flags = static_cast<int64_t>(MegaMoeImpl::SharedWaveFlag::Count) * blocks;
            args.waveFlags = allocate({flags + (m + rows - 1) / rows, MegaMoeImpl::INT_CACHELINE}, torch::kInt32);
        } else if (backward && blocks > 0) {
            const int64_t rows = mx ? 256U : MegaMoeImpl::kBf16SharedDownRows;
            const int64_t groups = (m + rows - 1) / rows;
            args.waveFlags = reinterpret_cast<uint64_t>(
                scratch.emplace_back(torch::zeros({2 * groups, MegaMoeImpl::INT_CACHELINE},
                                                  like.options().dtype(torch::kInt32))).data_ptr());
        }
    }
};
}  // namespace deepep::megamoe
