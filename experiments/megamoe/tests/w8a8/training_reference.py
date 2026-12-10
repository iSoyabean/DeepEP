# Copyright (c) 2026, Lu Lu

"""W8A8 training oracle using independent Torch NPU quantization and GEMMs.

Inputs are the global token snapshot and the weights belonging to this rank.
Expert rows follow expert, source rank, token, TopK slot order.
"""

from importlib import import_module

import torch

from experiments.megamoe.tests.bf16.npu_baseline import (
    _activation_operands,
    _mxfp8_saved_roundtrip,
    _swiglu_backward_fp32,
    _swiglu_fp32,
)
from experiments.megamoe.tests.w8a8.block_weights import block_quant


def feature_quant(value):
    """Group each row along its feature axis."""
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(value.contiguous(), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn)


def block_weight_quant(value):
    return block_quant(value)[:2]


def weight_quantizer(mode):
    return {"2d": block_weight_quant, "1d": feature_quant}[mode]


def decode_feature(pair):
    data, scale = pair
    width = data.size(1)
    # E8M0 is stored as exponent bytes. Take its bit pattern, then expand
    # each scale over the corresponding 32 columns.
    exponents = scale.view(torch.uint8).flatten(1).float() - 127.0
    return (data.float() * torch.exp2(exponents).repeat_interleave(32, dim=1)[:, :width]).to(torch.bfloat16)


def token_quant(value):
    """Group along the token axis of a single expert, zero-padding its tail."""
    padded_rows = (value.size(0) + 63) // 64 * 64
    packed = value.new_zeros((value.size(1), padded_rows))
    packed[:, : value.size(0)].copy_(value.T)
    return feature_quant(packed)


def mx_matmul(left, right, *, output_dtype=torch.bfloat16):
    """Inputs are independent E4M3/E8M0 pairs in [M,K] and [N,K] order."""
    import torch_npu

    a, sa = left
    b, sb = right
    return torch_npu.npu_quant_matmul(
        a,
        b.T,
        sb.transpose(0, 1),
        pertoken_scale=sa,
        output_dtype=output_dtype,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )


def _forward_swiglu(gate_up, limit):
    if gate_up.device.type == "cpu":
        return _swiglu_fp32(gate_up, limit)

    from cann_ops_nn import clipped_swiglu

    # Match FSDPTurbo's contiguous Gate/Up and pre-SiLU clipping. The unused
    # bound for unclipped inputs covers the full finite BF16 GMM1 output range.
    return clipped_swiglu(
        gate_up.float(),
        group_index=None,
        dim=-1,
        alpha=1.0,
        limit=limit if limit > 0 else torch.finfo(torch.float32).max,
        bias=0.0,
        interleaved=False,
        clamp_mode=0,
    )


def _clipped_shared_grad(gate_up, dh, limit):
    from cann_ops_nn import clipped_swiglu_grad

    gate_up = gate_up.float()
    options = dict(group_index=None, dim=-1, alpha=1.0, limit=limit, bias=0.0, interleaved=False, clamp_mode=0)
    try:
        return clipped_swiglu_grad(dh, gate_up, **options)
    except TypeError as error:
        if "_clipped_swiglu_grad() takes 2 positional arguments" not in str(error):
            raise
        # Some CANN wrappers pass keyword-only attributes positionally.
        op = import_module("cann_ops_nn.ops.activation.clipped_swiglu_grad.clipped_swiglu_grad")
        return op._clipped_swiglu_grad(dh, gate_up, **options)


def _shared_activation_grad(gate_up, dh, limit, *, fused):
    if fused and limit > 0 and gate_up.device.type != "cpu":
        return _clipped_shared_grad(gate_up, dh, limit).bfloat16()

    gate, up, gate_mask, up_mask = _activation_operands(gate_up, limit)
    denominator = 1.0 + torch.exp(-gate)
    sigmoid = 1.0 / denominator
    slope = 1.0 + (1.0 - sigmoid) * gate
    if limit > 0:
        dgate = ((slope * sigmoid) * up) * dh
        dup = (dh * gate) * sigmoid
        if limit < torch.finfo(torch.float32).max:
            dgate = torch.where(gate_mask, dgate, 0.0)
            dup = torch.where(up_mask, dup, 0.0)
    else:
        dgate = ((dh * up) * sigmoid) * slope
        dup = dh * (gate / denominator)
    return torch.cat((dgate, dup), dim=-1).bfloat16()


class SharedMXLinear(torch.autograd.Function):
    """Dense shared projection using independently quantized forward, dgrad and wgrad operands."""

    @staticmethod
    def forward(ctx, x, weight, weight_quant=None):
        ctx.save_for_backward(x, weight)
        ctx.weight_quant = weight_quant or feature_quant
        return mx_matmul(feature_quant(x), ctx.weight_quant(weight))

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = mx_matmul(feature_quant(dy), ctx.weight_quant(weight.T))
        dw = mx_matmul(token_quant(dy), token_quant(x))
        return (dx, dw, None)[: len(ctx.needs_input_grad)]


@torch.no_grad()
def run_shared_mx_reference(
    x, w1, w2, dy, limit, *, weight_quant=None, weight_grad_dtype=torch.float32, forward_activation=None
):
    """Return the shared output, input gradient and native-dtype weight gradients."""
    quant = weight_quant or block_weight_quant
    gate_weight, up_weight = w1[0].chunk(2)
    x_feature = feature_quant(x)
    gate_up = torch.cat([mx_matmul(x_feature, quant(weight)) for weight in (gate_weight, up_weight)], dim=-1)
    # Fused shared forward and dW2 use the same BF16-rounded hidden activation.
    # The unclipped device path uses an explicit higher-precision division mode.
    activation = _forward_swiglu if limit > 0 else _swiglu_fp32
    hp = activation(gate_up, limit).bfloat16()
    forward_hp = hp
    if forward_activation is not None:
        gate, up = gate_up.float().chunk(2, dim=-1)
        forward_hp = forward_activation(gate, up).bfloat16()
    y = mx_matmul(feature_quant(forward_hp), quant(w2[0]))

    dh = mx_matmul(feature_quant(dy), quant(w2[0].T)).float()
    dz = _shared_activation_grad(gate_up, dh, limit, fused=forward_activation is None)
    dgate, dup = dz.chunk(2, dim=-1)
    dx_gate = mx_matmul(feature_quant(dgate), quant(gate_weight.T))
    dx_up = mx_matmul(feature_quant(dup), quant(up_weight.T))
    dx = (dx_gate.float() + dx_up.float()).bfloat16()

    dw1 = mx_matmul(token_quant(dz), token_quant(x), output_dtype=weight_grad_dtype).unsqueeze(0)
    dw2 = mx_matmul(token_quant(dy), token_quant(hp), output_dtype=weight_grad_dtype).unsqueeze(0)
    return y, dx, dw1, dw2


@torch.no_grad()
def run_reference(
    inputs, device, expert_start, save_mode="mxfp8", swiglu_limit=0.0, *, x_wire="bf16",
    weight_quant=None, weight_grad_dtype=torch.float32, weight_grads_only=False,
):
    """Return route results and rank-local weight gradients on CPU."""
    if save_mode not in ("mxfp8", "none"):
        raise ValueError("W8A8 training supports mxfp8 and none")
    if x_wire not in ("mxfp8", "bf16"):
        raise ValueError("The X communication dtype must be mxfp8 or bf16")
    ids, x, dy, p, w1, w2 = (inputs[key] for key in ("ids", "x", "dy", "p", "w1", "w2"))
    # Use the original BF16 inputs for both independent directions.
    if any(t.dtype != torch.bfloat16 for t in (x, dy, w1, w2)):
        raise TypeError("X, dY, W1 and W2 must be BF16")
    weight_quant = weight_quant or block_weight_quant
    indices = [(ids == expert_start + i).nonzero(as_tuple=True) for i in range(w1.size(0))]
    result = dict(
        ids=ids,
        counts=torch.tensor([rows.numel() for rows, _ in indices], dtype=torch.int64),
        routes=[],
        dw1=torch.zeros_like(w1, device="cpu", dtype=weight_grad_dtype),
        dw2=torch.zeros_like(w2, device="cpu", dtype=weight_grad_dtype),
        reference="w8a8",
        topk_weight_dtype=p.dtype,
    )
    products = []
    for expert, (rows, slots) in enumerate(indices):
        if rows.numel() == 0:
            continue
        xr, do, prob = (value.to(device) for value in (x[rows], dy[rows], p[rows, slots, None]))
        w1e, w2e = w1[expert].to(device), w2[expert].to(device)
        x_feature, w1_forward = feature_quant(xr), weight_quant(w1e)
        raw = mx_matmul(x_feature, w1_forward)
        if not weight_grads_only:
            forward_hp = (_forward_swiglu(raw, swiglu_limit) * prob.float()).to(raw.dtype)
            y = mx_matmul(feature_quant(forward_hp), weight_quant(w2e))

        clip_source = None
        if save_mode == "mxfp8":
            clip_source = raw
            z = _mxfp8_saved_roundtrip(raw)
        else:
            z = mx_matmul(x_feature, w1_forward)

        do_feature = feature_quant(do)
        dhp = mx_matmul(do_feature, weight_quant(w2e.T))
        h = _swiglu_fp32(z, swiglu_limit, clip_source)
        hp = (h * prob.float()).to(z.dtype)
        dz = _swiglu_backward_fp32(dhp.float() * prob.float(), z, swiglu_limit, clip_source)
        dy_wgrad = decode_feature(do_feature) if x_wire == "mxfp8" else do
        result["dw2"][expert].copy_(
            mx_matmul(token_quant(dy_wgrad), token_quant(hp), output_dtype=weight_grad_dtype).cpu()
        )
        # Scheme A derives the wgrad input from the actual FP8 payload;
        # scheme B takes both directions directly from the dispatched BF16.
        x_wgrad = decode_feature(x_feature) if x_wire == "mxfp8" else xr
        result["dw1"][expert].copy_(
            mx_matmul(token_quant(dz), token_quant(x_wgrad), output_dtype=weight_grad_dtype).cpu()
        )
        if not weight_grads_only:
            products.append(dhp.float() * h)
            dx = mx_matmul(feature_quant(dz), weight_quant(w1e.T))
            result["routes"].append(dict(rows=rows, slots=slots, y=y.cpu(), dx=dx.cpu()))

    if products:
        # The small-op ReduceSum chooses its tree using the rank's routed row
        # count. Launch it once across all experts before splitting dP by route.
        dp = torch.cat(products).sum(dim=-1).to(p.dtype).cpu()
        for route, values in zip(result["routes"], dp.split([v.size(0) for v in products])):
            route["dp"] = values
    return result
