# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026

"""Autograd and per-call state for the W8A8 training path."""

import math
from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable

from .api import _extension, _routed_weight_layout
from .validation import resolve_weight_grad_dtype, validate_weight_grad_out as _validate_weight_grad_out


def _quantize(value):
    import torch_npu

    width = value.shape[-1]
    data, scale = torch_npu.npu_dynamic_mx_quant(
        value.contiguous().view(-1, width), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn
    )
    return data.reshape(value.shape), scale.view(torch.float8_e8m0fnu).reshape(*value.shape[:-1], width // 64, 2)


class PreparedW8A8Weight(NamedTuple):
    forward_pair: tuple[torch.Tensor, torch.Tensor]
    dgrad_pair: tuple[torch.Tensor, torch.Tensor]
    stream: torch.Stream
    ready: torch.Event


class PreparedSharedW8A8Weights(NamedTuple):
    forward: tuple[torch.Tensor, ...]
    dgrad: tuple[torch.Tensor, ...]
    stream: torch.Stream
    ready: torch.Event


def _block_quant(weight):
    import torch_npu

    q, scale, scale_t = torch_npu.npu_dynamic_block_mx_quant(
        weight.contiguous(), dst_type=torch.float8_e4m3fn, round_mode="rint"
    )
    return q, scale.view(torch.float8_e8m0fnu), scale_t.view(torch.float8_e8m0fnu)


def _weight_directions(source, weight_quant):
    if weight_quant == "1d":
        yield _quantize(source)
        yield _quantize(source.T)
        return
    q, scale, scale_t = _block_quant(source)
    # The same block scale applies to W and W.T. The NPU returns the latter's
    # expanded scales with the two matrix axes in source order.
    yield q, scale
    yield q.T, scale_t.transpose(-3, -2)


@torch.no_grad()
def _prepare_local_weight(weight, stream, weight_quant, legacy, allocate):
    experts, rows, cols = weight.shape

    def allocate_pair(n, k):
        # Activation offload recognizes frozen weight operands through Parameter.
        value_shape, scale_shape = (experts, n, k), (experts, n, k // 64, 2)
        if allocate is None:
            values = weight.new_empty(value_shape, dtype=torch.float8_e4m3fn)
            scales = weight.new_empty(scale_shape, dtype=torch.float8_e8m0fnu)
        else:
            values = allocate(weight, value_shape, torch.float8_e4m3fn)
            scales = allocate(weight, scale_shape, torch.float8_e8m0fnu)
        return torch.nn.Parameter(values, requires_grad=False), torch.nn.Parameter(scales, requires_grad=False)

    original = allocate_pair(rows, cols)
    transposed = allocate_pair(cols, rows)
    weight.record_stream(stream)
    for index in range(experts):
        source = weight[index].to(torch.bfloat16)
        for dest, (values, scales) in zip((original, transposed), _weight_directions(source, weight_quant)):
            dest[0][index].view(torch.uint8).copy_(values.view(torch.uint8))
            dest[1][index].view(torch.uint8).copy_(scales.view(torch.uint8))
            del values, scales
        del source
    forward, dgrad = (transposed, original) if legacy else (original, transposed)
    return PreparedW8A8Weight(forward, dgrad, stream, stream.record_event())


def prepare_weights(w1, w2, weight_quant, *, allocate=None):
    if weight_quant not in ("2d", "1d"):
        raise ValueError("weight_quant must be '2d' or '1d'")
    if w1.device != w2.device or any(
        w.ndim != 3
        or not w.shape[0]
        or w.dtype not in (torch.bfloat16, torch.float32)
        or any(size == 0 or size % 64 for size in w.shape[-2:])
        for w in (w1, w2)
    ):
        raise ValueError("Expected local BF16 or FP32 expert weights with 64-aligned matrix dimensions")
    legacy, _ = _routed_weight_layout(w1, w2)
    stream = torch.npu.current_stream(w1.device)
    return tuple(_prepare_local_weight(w, stream, weight_quant, legacy, allocate) for w in (w1, w2))


@torch.no_grad()
def prepare_shared_weights(w1, w2):
    if not all(isinstance(weight, PreparedW8A8Weight) for weight in (w1, w2)):
        raise TypeError("Expected two prepared W8A8 weights for the shared expert")
    w2_value = w2.forward_pair[0]
    if w2_value.ndim != 3:
        raise ValueError("Expected canonical shared W2 [1,H,F_shared]")
    _, h, f = w2_value.shape
    if h == 0 or f == 0 or h % 64 or f % 64:
        raise ValueError("Shared H and F_shared must be positive multiples of 64")
    device = w2_value.device

    def validate_pair(pair, rows, width):
        value, scale = pair
        if (
            value.shape != (1, rows, width) or scale.shape != (1, rows, width // 64, 2)
            or value.dtype != torch.float8_e4m3fn or scale.dtype != torch.float8_e8m0fnu
            or value.device != device or scale.device != device
            or not value.is_contiguous() or not scale.is_contiguous()
        ):
            raise ValueError("Invalid prepared shared MXFP8 values or scales")

    validate_pair(w1.forward_pair, 2 * f, h)
    validate_pair(w2.forward_pair, h, f)
    validate_pair(w1.dgrad_pair, h, 2 * f)
    validate_pair(w2.dgrad_pair, f, h)
    stream = torch.npu.current_stream(device)
    for weight in (w1, w2):
        if stream != weight.stream:
            stream.wait_event(weight.ready)

    def native_pair(pair):
        value, scale = pair
        return value[0], scale[0].view(torch.uint8).flatten(1)

    gate_up, gate_up_scale = native_pair(w1.dgrad_pair)
    # The shared kernel consumes Gate.T and Up.T as two consecutive matrices.
    gate_up.record_stream(stream)
    gate_up_scale.record_stream(stream)
    dgrad_w1 = torch.cat(gate_up.view(torch.uint8).chunk(2, dim=1), dim=0).view(gate_up.dtype)
    dgrad_w1_scale = torch.cat(gate_up_scale.chunk(2, dim=1), dim=0)
    forward = (*native_pair(w1.forward_pair), *native_pair(w2.forward_pair))
    dgrad = (dgrad_w1, dgrad_w1_scale, *native_pair(w2.dgrad_pair))
    return PreparedSharedW8A8Weights(forward, dgrad, stream, stream.record_event())


def _shared_operand(value):
    q, s = _quantize(value.reshape(-1, value.shape[-1]))
    return q, s.view(torch.uint8).flatten(1)


def _shared_weight_operand(weight):
    matrix = weight.reshape(-1, weight.shape[-1])
    values, scales, _ = _block_quant(matrix)
    return values, scales.view(torch.uint8).flatten(1)


def _shared_w1_transposed(w1):
    gate, up = w1[0].chunk(2)
    return _shared_weight_operand(torch.cat((gate.T, up.T)))


def _token_operand(x):
    from torch.nn.functional import pad

    return _shared_operand(pad(x.T.contiguous(), (0, -x.shape[0] % 64)))


def _shared_matmul(left, right):
    import torch_npu

    a, sa = left
    w, sw = right
    return torch_npu.npu_quant_matmul(
        a,
        w.T,
        sw.view(w.shape[0], -1, 2).transpose(0, 1),
        pertoken_scale=sa.view(a.shape[0], -1, 2),
        output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )


def shared_expert_backward(x, w1, w2, gate_up, dy, activation):
    """Framework-side MXFP8 adjoint. The caller supplies its SwiGLU and clip gradient."""
    gate_weight, up_weight = w1[0].chunk(2)
    if gate_up is None:
        qx = _shared_operand(x)
        gate, up = (_shared_matmul(qx, _shared_weight_operand(w)) for w in (gate_weight, up_weight))
    else:
        gate, up = gate_up.unbind()
    dh = _shared_matmul(_shared_operand(dy), _shared_weight_operand(w2[0].T))
    with torch.enable_grad():
        gate = gate.detach().requires_grad_()
        up = up.detach().requires_grad_()
        hp = activation(gate.float(), up.float()).bfloat16()
        dg, du = torch.autograd.grad(hp, (gate, up), dh)
    dw2 = _shared_matmul(_token_operand(dy), _token_operand(hp.detach()))
    xt = _token_operand(x)
    dw1 = torch.cat([_shared_matmul(_token_operand(dz), xt) for dz in (dg, du)])
    dxg = _shared_matmul(_shared_operand(dg), _shared_weight_operand(gate_weight.T))
    dxu = _shared_matmul(_shared_operand(du), _shared_weight_operand(up_weight.T))
    return dxg + dxu, dw1.unsqueeze(0), dw2.unsqueeze(0)


def enqueue_shared_backward(stream, activation, x, w1, w2, gate_up, dy):
    caller = torch.npu.current_stream(x.device)
    stream.wait_stream(caller)
    with torch.npu.stream(stream):
        for value in (x, w1, w2, gate_up, dy):
            if value is not None:
                value.record_stream(stream)
        grads = shared_expert_backward(x, w1, w2, gate_up, dy, activation)
        done = stream.record_event()

    def finish():
        caller.wait_event(done)
        for grad in grads:
            grad.record_stream(caller)
        return grads

    return finish


def enqueue_shared_forward(stream, activation, x, w1, w2, save):
    """Run external shared projections, optionally handing Gate/Up to native backward."""
    caller = torch.npu.current_stream(x.device)
    stream.wait_stream(caller)
    with torch.npu.stream(stream):
        for value in (x, w1, w2):
            value.record_stream(stream)
        qx = _shared_operand(x)
        gate, up = (_shared_matmul(qx, _shared_weight_operand(w)) for w in w1[0].chunk(2))
        hp = activation(gate.float(), up.float()).bfloat16()
        y = _shared_matmul(_shared_operand(hp), _shared_weight_operand(w2[0]))
        z = torch.stack((gate, up)) if save else None
        done = stream.record_event()

    def finish():
        caller.wait_event(done)
        y.record_stream(caller)
        if z is not None:
            z.record_stream(caller)
        return y, z

    return finish


def _launch_forward(owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, prepared=None):
    allocations = _extension()._StreamAllocations()
    if prepared is None:
        legacy, _ = _routed_weight_layout(w1, w2)
        if legacy:
            w1, w2 = w1.transpose(-1, -2), w2.transpose(-1, -2)
        q1, q2 = _block_quant(w1)[:2], _block_quant(w2)[:2]
        allocations.remember((*q1, *q2))
    else:
        caller = torch.npu.current_stream(x.device)
        for operand in prepared:
            if caller == operand.stream:
                allocations.remember((*operand.forward_pair, *operand.dgrad_pair))
            else:
                caller.wait_event(operand.ready)
        q1, q2 = (operand.forward_pair for operand in prepared)
    state = owner._plan.training_forward(
        x,
        ids,
        p,
        q1[0],
        q2[0],
        q1[1],
        q2[1],
        out,
        limit,
        save_gate_up,
        save_dispatch,
        capture,
        p.dtype == torch.float32,
        allocations,
        shared,
        owner.dispatch_bf16,
        owner._udma_stages,
    )
    return state, q1, allocations


def _saved_gate_up_planes(raw, rows, ffn, limit):
    # Planes are capacity-strided; autograd keeps their active row prefix.
    capacity = raw.shape[0]
    widths = (ffn, ffn, ffn // 32, ffn // 32) + ((ffn // 8,) * 3 if limit else ())
    pieces = raw.view(-1).split([capacity * width for width in widths])
    gate, up, gs, us, *masks = [plane.view(capacity, width)[:rows] for plane, width in zip(pieces, widths)]
    return (
        gate.view(torch.float8_e4m3fn),
        gs.view(torch.float8_e8m0fnu),
        up.view(torch.float8_e4m3fn),
        us.view(torch.float8_e8m0fnu),
        *masks,
    )


def quantize_dispatched_x(x, expert_counts, recompute):
    """Pack expert-local X for wgrad. Each expert starts a new 32-row scale group."""
    import torch.nn.functional as F

    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("Expected contiguous canonical BF16 X [rows, hidden]")
    if sum(expert_counts) != x.shape[0] or any(n < 0 for n in expert_counts):
        raise ValueError("Expert counts must partition the dispatched rows")
    width = x.shape[1]
    data, scales = [], []
    for part in x.split(expert_counts):
        if part.shape[0]:
            padded = F.pad(part.T.contiguous(), (0, -part.shape[0] % 64))
            q, scale = _quantize(padded)
            data.append(q.reshape(-1).view(torch.uint8))
            scales.append(scale.reshape(-1).view(torch.uint8))
    token = (torch.cat(data) if data else x.new_empty(0, dtype=torch.uint8)).view(torch.float8_e4m3fn)
    token_scale = (torch.cat(scales) if scales else x.new_empty(0, dtype=torch.uint8)).view(torch.float8_e8m0fnu)
    h, hs = None, None
    if recompute:
        if x.numel():
            h, hs = _quantize(x)
            hs = hs.reshape(-1, width // 32)
        else:
            h = x.new_empty((0, width), dtype=torch.float8_e4m3fn)
            hs = x.new_empty((0, width // 32), dtype=torch.float8_e8m0fnu)
    return h, hs, token, token_scale


def _validate_rebuilt_dispatch(result, owner, rows, padded_rows, p_dtype, recompute):
    # Framework callbacks may provide raw rows, H-axis packets, or prepared GEMM operands.
    if not isinstance(result, (tuple, list)) or len(result) not in (2, 3, 5):
        raise ValueError("Expected canonical (BF16 X, p) or two MXFP8 directions and p")

    def check(value, name, shape, dtype):
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype != dtype
            or value.device != owner._device
            or not value.is_contiguous()
        ):
            raise ValueError(f"Rebuilt W8A8 {name} must be contiguous {dtype} {shape} on the buffer's NPU")

    hidden = owner.hidden
    p = result[-1]
    check(p, "topk_weight", (rows,), p_dtype)
    if len(result) == 2:
        check(result[0], "BF16 X", (rows, hidden), torch.bfloat16)
        return result[0], None, (), p
    x, scale = result[:2]
    if len(result) == 3 or recompute or x is not None or scale is not None:
        check(x, "H-axis X", (rows, hidden), torch.float8_e4m3fn)
        check(scale, "H-axis scale", (rows, hidden // 32), torch.float8_e8m0fnu)
    if len(result) == 3:
        return x, scale, (), p
    token, ts = result[2:4]
    check(token, "token-axis X", (padded_rows * hidden,), torch.float8_e4m3fn)
    check(ts, "token-axis scale", (padded_rows * hidden // 32,), torch.float8_e8m0fnu)
    return x if x is not None else token, scale, (token, ts), p


class W8A8Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, owner, limit, x, ids, p, w1, w2, out, sw1, sw2, prepared,
        weight_grad_dtype, weight_grad_out, prepared_shared,
    ):
        ctx.weight_grad_dtype = weight_grad_dtype
        ctx.weight_grad_out = weight_grad_out
        ctx.legacy_weights, _ = _routed_weight_layout(w1, w2)
        ctx.rebuild_dispatch = None if owner.save_dispatched_x else owner.dispatch_rebuilder
        replay_x = not owner.save_dispatched_x and ctx.rebuild_dispatch is None
        capture = getattr(owner, "_timer_capture", None)
        ctx.capture = capture
        if capture is not None:
            capture.claim()
        recompute = owner.gmm1_save_type == "none"
        external_forward = getattr(owner, "shared_forward", None)
        finish_forward = None
        if sw1 is not None and external_forward is not None:
            finish_forward = external_forward(x, sw1, sw2, owner.save_shared_gate_up)
        shared = () if finish_forward is not None else _shared_forward_inputs(x, sw1, sw2, owner, prepared_shared)
        ctx.shared_backward = getattr(owner, "shared_backward", None)
        ctx.shared_mx = sw1 is not None and owner.shared_precision == "mxfp8"
        shared_z = shared[3] if shared and owner.save_shared_gate_up else None
        state, w1_forward, allocations = _launch_forward(
            owner,
            x,
            ids,
            p,
            w1,
            w2,
            out,
            limit,
            not recompute,
            owner.save_dispatched_x,
            capture is not None,
            shared,
            prepared,
        )
        if finish_forward is not None:
            sy, shared_z = finish_forward()
            out.copy_((out.float() + sy.float()).to(out.dtype))
        if capture is not None:
            capture.forward = state.timer
        offsets = torch.cat((state.counts.new_zeros(1), state.counts.cumsum(0, dtype=torch.int32)))
        ctx.dispatch_bf16 = owner.dispatch_bf16
        ctx.source_replay = replay_x
        routes = state.routes
        buffers = [routes, offsets]
        dispatch = state.dispatch if owner.save_dispatched_x else (x if replay_x else None)
        scales = state.scales if owner.save_dispatched_x else None
        token = ts = None
        ctx.expert_counts = state.counts.to("cpu", non_blocking=True)
        ctx.counts_ready = torch.npu.current_stream().record_event()
        if owner.save_dispatched_x:
            buffers.extend(t for t in (dispatch, scales, token, ts) if t is not None)
        if shared_z is not None:
            buffers.append(shared_z)
        if not recompute:
            buffers.append(state.gate_up)
        allocations.remember(buffers)
        ctx.allocations = allocations
        ctx.owner, ctx.limit, ctx.recompute, ctx.p_dtype = owner, limit, recompute, p.dtype
        dgrad = (*prepared[0].dgrad_pair, *prepared[1].dgrad_pair) if prepared is not None else ()
        ctx.has_prepared_shared = prepared_shared is not None
        shared_weights = (*prepared_shared.forward[:2], *prepared_shared.dgrad) if ctx.has_prepared_shared else ()
        ctx.save_for_backward(
            w1 if prepared is None else None,
            w2 if prepared is None else None,
            dispatch,
            scales,
            token,
            ts,
            routes,
            offsets,
            x if sw1 is not None and not replay_x else None,
            sw1,
            sw2,
            shared_z,
            *dgrad,
            *(w1_forward if recompute else (state.gate_up,)),
            *shared_weights,
        )
        ctx.mark_non_differentiable(state.counts)
        ctx.mark_dirty(out)
        return out, state.counts

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None):
        w1, w2, dispatch, scales, token, ts, routes, offsets, shared_x, sw1, sw2, shared_z, *saved = ctx.saved_tensors
        prepared_shared = ()
        if ctx.has_prepared_shared:
            prepared_shared, saved = saved[-6:], saved[:-6]
        if w1 is None:
            weights, saved = saved[:4], saved[4:]
        owner = ctx.owner
        source = dispatch if shared_x is None else shared_x
        finish_shared = None
        if sw1 is not None and ctx.shared_backward is not None:
            finish_shared = ctx.shared_backward(source, sw1, sw2, shared_z, dy, ctx.limit)
        capture = ctx.capture
        runtime = owner._runtime
        destinations = ctx.weight_grad_out
        shared_destinations = destinations[2:]
        with owner._lock:
            runtime.ensure_alive()
            counts = ctx.expert_counts
            if isinstance(counts, torch.Tensor):
                ctx.counts_ready.synchronize()
                counts = counts.tolist()
            rows = sum(counts)
            maps = routes[:rows]
            if not ctx.recompute:
                saved = _saved_gate_up_planes(saved[0], rows, owner.intermediate_hidden, ctx.limit)
            token_pair = () if token is None else (token, ts)
            if ctx.rebuild_dispatch is not None:
                padded_rows = sum((n + 63) // 64 * 64 for n in counts)
                rebuilt = ctx.rebuild_dispatch()
                if ctx.dispatch_bf16 and isinstance(rebuilt, (tuple, list)) and len(rebuilt) == 3:
                    raise ValueError("dispatch_bf16 requires raw BF16 X or a directly quantized token-axis X")
                dispatch, scales, token_pair, p = _validate_rebuilt_dispatch(
                    rebuilt, owner, rows, padded_rows, ctx.p_dtype, ctx.recompute
                )
            else:
                p = maps[:, 3].contiguous().view(torch.float32).to(ctx.p_dtype)
                if dispatch is None:
                    dispatch = token
                elif not ctx.source_replay:
                    dispatch = dispatch[:rows]
                    if scales is not None:
                        scales = scales[:rows]
            caller = runtime.use_caller_stream()
            plan = owner._prepare_w8a8_backward(dy)
            contiguous_dy = dy.contiguous()
            if contiguous_dy is not dy:
                dy.record_stream(caller)
                ctx.allocations.remember((contiguous_dy,))
            if w1 is not None:
                w1.record_stream(caller)
                w2.record_stream(caller)
                dgrad_w1, dgrad_w2 = (w1, w2) if ctx.legacy_weights else (w1.transpose(-1, -2), w2.transpose(-1, -2))
                weights = (*_block_quant(dgrad_w1)[:2], *_block_quant(dgrad_w2)[:2])
                ctx.allocations.remember(weights)
            shared = ()
            recompute_shared = sw1 is not None and shared_z is None
            dsw1 = dsw2 = None
            if sw1 is not None and ctx.shared_backward is None:
                if recompute_shared:
                    shared_z = source.new_empty((2, source.shape[0], sw2.shape[-1]))
                if shared_destinations:
                    dsw1, dsw2 = shared_destinations
                else:
                    dsw1 = torch.empty_like(sw1, dtype=ctx.weight_grad_dtype)
                    dsw2 = torch.empty_like(sw2, dtype=ctx.weight_grad_dtype)
                shared = (source, sw1, sw2, shared_z, dsw1, dsw2)
                if ctx.shared_mx:
                    forward_operands = ()
                    if recompute_shared:
                        mx_source = _shared_operand(source)
                        forward_w1 = prepared_shared[:2] if prepared_shared else _shared_weight_operand(sw1)
                        forward_operands = (*mx_source, *forward_w1)
                    mx_dy = _shared_operand(contiguous_dy)
                    dgrad_weights = prepared_shared[2:] if prepared_shared else (
                        *_shared_w1_transposed(sw1), *_shared_weight_operand(sw2[0].T)
                    )
                    shared += (
                        *forward_operands,
                        *mx_dy,
                        *dgrad_weights,
                        *_token_operand(source),
                        *_token_operand(contiguous_dy),
                    )
            if capture is not None:
                capture.begin_backward()
            if finish_shared is not None:
                shared_dx, dsw1, dsw2 = finish_shared()
            dx, dp, dw1, dw2, timer = plan.backward(
                contiguous_dy,
                p,
                dispatch,
                scales,
                maps,
                offsets,
                () if ctx.recompute else saved,
                (*weights, *saved) if ctx.recompute else weights,
                ctx.limit,
                capture is not None,
                ctx.allocations,
                shared,
                recompute_shared,
                ctx.source_replay,
                token_pair,
                ctx.dispatch_bf16,
                owner._udma_stages,
                ctx.legacy_weights,
                fp32_weight_grad=ctx.weight_grad_dtype == torch.float32,
                weight_grad_out=destinations[:2],
            )
            if destinations:
                # The kernel writes the storage outside PyTorch dispatch.
                torch.autograd.graph.increment_version(destinations)
            if capture is not None:
                capture.backward = timer
        if finish_shared is not None:
            dx = (dx.float() + shared_dx.float()).to(dx.dtype)
        if destinations:
            dw1 = dw2 = None
        if shared_destinations:
            dsw1 = dsw2 = None
        return None, None, dx, None, dp, dw1, dw2, None, dsw1, dsw2, None, None, None, None


def validate_inputs(buffer, bs, x, ids, p):
    def match(value, shape, dtype, name, *, contiguous=True):
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype not in dtype
            or value.device != buffer._device
            or (contiguous and not value.is_contiguous())
        ):
            layout = "contiguous " if contiguous else ""
            raise ValueError(f"{name} must be a {layout}{dtype} tensor with shape {shape} on the buffer's NPU")

    if not 0 < bs <= buffer.num_max_tokens_per_rank:
        raise ValueError("BS is outside the W8A8 buffer capacity")
    match(x, (bs, buffer.hidden), (torch.bfloat16,), "x")
    match(ids, (bs, buffer.num_topk), (torch.int32,), "topk_idx")
    match(p, (bs, buffer.num_topk), (torch.bfloat16, torch.float32), "topk_weights")
    return match


def _shared_forward_inputs(x, w1, w2, owner, prepared_shared):
    if w1 is None:
        return ()
    state = (x, w1, w2, x.new_empty((2, x.shape[0], w2.shape[-1])))
    if prepared_shared is not None:
        caller = torch.npu.current_stream(x.device)
        if caller != prepared_shared.stream:
            caller.wait_event(prepared_shared.ready)
        state += prepared_shared.forward
    elif owner.shared_precision == "mxfp8":
        state += (*_shared_weight_operand(w1), *_shared_weight_operand(w2))
    return state


def validate_shared(buffer, sw1, sw2, match, prepared_shared):
    if buffer.num_shared_experts == 0:
        if sw1 is not None or sw2 is not None or prepared_shared is not None:
            raise ValueError("Configure num_shared_experts=1 to supply shared weights")
        return ()
    if not isinstance(sw2, torch.Tensor) or sw2.ndim != 3 or sw2.shape[-1] == 0 or sw2.shape[-1] % 64:
        raise ValueError("shared_l2_weights must be [1,H,F_shared] with F_shared divisible by 64")
    f = sw2.shape[-1]
    h = buffer.hidden
    if prepared_shared is not None:
        if not isinstance(prepared_shared, PreparedSharedW8A8Weights):
            raise TypeError("prepared_shared_weights must be built by prepare_shared_w8a8_weights")
        if buffer.shared_precision != "mxfp8" or buffer.shared_forward is not None or buffer.shared_backward is not None:
            raise ValueError("prepared_shared_weights requires fused MXFP8 shared forward and backward")
        q1, _, q2, _ = prepared_shared.forward
        if q1.shape != (2 * f, h) or q2.shape != (h, f) or q1.device != buffer._device:
            raise ValueError("Prepared shared weights must match the local layer shape and device")
    types = (torch.bfloat16,) if prepared_shared is None else (torch.bfloat16, torch.float32)
    match(sw1, (1, 2 * f, h), types, "shared_l1_weights", contiguous=prepared_shared is None)
    match(sw2, (1, h, f), types, "shared_l2_weights", contiguous=prepared_shared is None)
    return sw1, sw2


def run(y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1=None, sw2=None, prepared=None, *,
        weight_grad_dtype=None, weight_grad_out=None, prepared_shared=None):
    limit = 0.0 if activation_clamp is None else float(activation_clamp)
    if not math.isfinite(limit) or not 0 <= limit <= torch.finfo(torch.float32).max:
        raise ValueError("activation_clamp must be a finite, nonnegative FP32 value")
    bs, h, f = y.shape[0], buffer.hidden, buffer.intermediate_hidden
    runtime = buffer._runtime
    e = buffer.num_experts // runtime.world_size
    match = validate_inputs(buffer, bs, x, ids, p)
    match(y, (bs, h), (torch.bfloat16,), "y")
    weight_types = (torch.bfloat16,) if prepared is None else (torch.float32, torch.bfloat16)
    legacy, _ = _routed_weight_layout(w1, w2, (e, h, f))
    forward_shapes = ((e, 2 * f, h), (e, h, f))
    for weight, (experts, n, k), name in zip((w1, w2), forward_shapes, ("l1_weights", "l2_weights")):
        match(weight, (experts, k, n) if legacy else (experts, n, k), weight_types, name, contiguous=prepared is None)
    if prepared is not None:
        if len(prepared) != 2 or not all(isinstance(w, PreparedW8A8Weight) for w in prepared):
            raise ValueError("prepared_weights must contain the two outputs of prepare_w8a8_weights")
        for operand, shape in zip(prepared, forward_shapes):
            if tuple(operand.forward_pair[0].shape) != shape or operand.forward_pair[0].device != buffer._device:
                raise ValueError("Prepared routed weights must match the local layer shape and device")
    shared = validate_shared(buffer, sw1, sw2, match, prepared_shared)
    inputs = (x, ids, p, w1, w2, *shared)
    if prepared_shared is not None:
        inputs += (*prepared_shared.forward, *prepared_shared.dgrad)
    input_storage = {t.untyped_storage().data_ptr() for t in inputs}
    y_storage = y.untyped_storage().data_ptr()
    if y.requires_grad or y_storage in input_storage:
        raise ValueError("y must be separate storage without an existing autograd history")
    if stats is not None:
        match(stats, (e,), (torch.int32,), "cumulative_local_expert_recv_stats")
        if stats.untyped_storage().data_ptr() in (input_storage | {y_storage}):
            raise ValueError("Cumulative stats must not alias inputs or output")
    gradients = torch.is_grad_enabled() and any(t.requires_grad for t in (x, p, w1, w2, *shared))
    weight_grad_dtype = resolve_weight_grad_dtype(weight_grad_dtype, weight_grad_out)
    destinations = ()
    if weight_grad_out is not None:
        if not gradients:
            raise ValueError("weight_grad_out requires an autograd-enabled W8A8 training call")
        saved_inputs = (*inputs, y)
        if prepared is not None:
            saved_inputs += tuple(t for operand in prepared for t in (*operand.forward_pair, *operand.dgrad_pair))
        if stats is not None:
            saved_inputs += (stats,)
        destinations = _validate_weight_grad_out(
            weight_grad_out, weight_grad_dtype, (w1, w2, *shared), saved_inputs,
            bool(shared) and getattr(buffer, "shared_backward", None) is None,
        )
    with buffer._lock:
        runtime.ensure_alive()
        caller = runtime.use_caller_stream()
        buffer._prepare(bs)
        # Record the original weights used by the Python quantization fallback.
        if prepared is None:
            w1.record_stream(caller)
            w2.record_stream(caller)
        if gradients:
            y, counts = W8A8Function.apply(
                buffer, limit, x, ids, p, w1, w2, y, sw1, sw2, prepared, weight_grad_dtype, destinations,
                prepared_shared,
            )
        else:
            provider = getattr(buffer, "shared_forward", None)
            finish = provider(x, sw1, sw2, False) if sw1 is not None and provider is not None else None
            shared_inputs = () if finish is not None else _shared_forward_inputs(x, sw1, sw2, buffer, prepared_shared)
            state, _, _ = _launch_forward(
                buffer, x, ids, p, w1, w2, y, limit, False, False, False, shared_inputs, prepared
            )
            counts = state.counts
            if finish is not None:
                sy, _ = finish()
                y.copy_((y.float() + sy.float()).to(y.dtype))
        if stats is not None:
            stats.add_(counts)
            stats.record_stream(caller)
    return y, counts
