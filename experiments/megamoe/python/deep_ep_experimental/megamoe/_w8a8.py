# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026

"""Autograd and per-call state for the W8A8 training path."""

import math
from typing import NamedTuple
from weakref import ref

import torch
from torch.autograd.function import once_differentiable

from .api import _extension, _routed_weight_layout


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
def _prepare_local_weight(weight, stream, weight_quant, legacy):
    experts, rows, cols = weight.shape

    def allocate_pair(n, k):
        # Activation offload recognizes frozen weight operands through Parameter.
        values = weight.new_empty((experts, n, k), dtype=torch.float8_e4m3fn)
        scales = weight.new_empty((experts, n, k // 64, 2), dtype=torch.float8_e8m0fnu)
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


def prepare_weights(w1, w2, weight_quant):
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
    return tuple(_prepare_local_weight(w, stream, weight_quant, legacy) for w in (w1, w2))


def _shared_operand(value):
    q, s = _quantize(value.reshape(-1, value.shape[-1]))
    return q, s.view(torch.uint8).flatten(1)


def _shared_w1_transposed(w1):
    gate, up = w1[0].chunk(2)
    return _shared_operand(torch.cat((gate.T, up.T)))


def _shared_weight_snapshot(owner, weights, backward):
    if any(weight.is_inference() for weight in weights):
        return None, None
    snapshot = tuple((weight._version, weight.data_ptr()) for weight in weights)
    cached = owner._mx_shared_weight_planes.get(backward)
    if cached is not None:
        sources, saved_snapshot, _, _, _ = cached
        if snapshot == saved_snapshot and all(source() is weight for source, weight in zip(sources, weights)):
            return snapshot, cached
    return snapshot, None


def _shared_weight_planes(owner, w1, w2, *, cacheable, backward=False):
    weights = (w1, w2)
    snapshot, cached = _shared_weight_snapshot(owner, weights, backward) if cacheable else (None, None)
    if cached is not None:
        _, _, planes, producer, ready = cached
        stream = torch.npu.current_stream(w1.device)
        if stream != producer:
            stream.wait_event(ready)
            for plane in planes:
                plane.record_stream(stream)
        return planes

    if backward:
        planes = (*_shared_w1_transposed(w1), *_shared_operand(w2[0].T))
    else:
        planes = (*_shared_operand(w1), *_shared_operand(w2))
    if snapshot is not None:
        # The two layouts are immutable snapshots with separate readiness events.
        stream = torch.npu.current_stream(w1.device)
        owner._mx_shared_weight_planes[backward] = (
            tuple(ref(weight) for weight in weights), snapshot, planes, stream, stream.record_event()
        )
    return planes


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
        gate, up = (_shared_matmul(qx, _shared_operand(w)) for w in (gate_weight, up_weight))
    else:
        gate, up = gate_up.unbind()
    dh = _shared_matmul(_shared_operand(dy), _shared_operand(w2[0].T))
    with torch.enable_grad():
        gate = gate.detach().requires_grad_()
        up = up.detach().requires_grad_()
        hp = activation(gate.float(), up.float()).bfloat16()
        dg, du = torch.autograd.grad(hp, (gate, up), dh)
    dw2 = _shared_matmul(_token_operand(dy), _token_operand(hp.detach()))
    xt = _token_operand(x)
    dw1 = torch.cat([_shared_matmul(_token_operand(dz), xt) for dz in (dg, du)])
    dxg = _shared_matmul(_shared_operand(dg), _shared_operand(gate_weight.T))
    dxu = _shared_matmul(_shared_operand(du), _shared_operand(up_weight.T))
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
        gate, up = (_shared_matmul(qx, _shared_operand(w)) for w in w1[0].chunk(2))
        hp = activation(gate.float(), up.float()).bfloat16()
        y = _shared_matmul(_shared_operand(hp), _shared_operand(w2[0]))
        z = torch.stack((gate, up)) if save else None
        done = stream.record_event()

    def finish():
        caller.wait_event(done)
        y.record_stream(caller)
        if z is not None:
            z.record_stream(caller)
        return y, z

    return finish


def _publish_mx(owner, q1, q2, mapping, admission=None, *, cacheable=False, backward=False, replica_ready=None):
    planes = q1[0], q2[0], q1[1], q2[1]
    epoch = 0
    if cacheable and all(not plane.is_inference() for plane in planes):
        backward = backward and owner._udma_replica_cache
        publications = owner._mx_publications
        current = tuple((plane._version, plane.data_ptr()) for plane in planes)
        epoch, references, versions = publications.get(backward, (0, (), ()))
        if versions != current or not all(pointer() is plane for pointer, plane in zip(references, planes)):
            # The owner window holds the last published layout. A switch must rewrite it,
            # while a receiver can retain a prior copy of the exact same snapshot.
            epoch = 1 + max((entry[0] for entry in publications.values()), default=0)
            publications[backward] = epoch, tuple(ref(plane) for plane in planes), current
    owner._balance.publish_mx(*planes, mapping, admission, epoch, replica_ready)


def _physical_weight_planes(owner, mapping, q1, q2, *, owner_push=False, direct_home=False, cacheable=False,
                            backward=False, defer_ready=False):
    balance = owner._balance
    home = q1[0].shape[0]
    ready_shape = (2, 2 * home, balance.aic_workers, 16)
    # The admitted publication initializes these lines before the consumer launches.
    ready = mapping.new_empty(ready_shape) if defer_ready else mapping.new_zeros(ready_shape)
    inputs = (*q1, *q2)
    shapes = tuple((2 * home, *value.shape[1:]) for value in inputs)
    tags = None
    transport_mask = owner._udma_stages
    udma_cache = (
        transport_mask == 31 and getattr(owner, "_udma_replica_cache", False)
        and owner._runtime.world_size == 8 and home == 8
        and owner.num_max_tokens_per_rank == 4096 and owner.num_topk == 8
        and owner.hidden == 7168 and owner.intermediate_hidden == 2560
        and not owner.save_dispatched_x and not owner.dispatch_bf16
        and all(not plane.is_inference() for plane in inputs)
    )
    if (cacheable and direct_home and not owner_push and owner.fuse_shared_and_redispatch
            and owner.gmm1_save_type == "mxfp8" and (not transport_mask or udma_cache)
            and all(length % 256 == 0 for length in q1[0].shape[1:])):
        # Home experts read the original tensors. Forward replicas use the upper half
        # of each allocation; compact dgrad replicas use its otherwise idle lower half.
        if owner._mx_replica_scratch is None:
            scratch = tuple(value.new_empty((value.numel() * 2,)) for value in inputs)
            directions = 2 if udma_cache else 1
            tags = mapping.new_zeros((directions, 2, home, balance.aic_workers, 8), dtype=torch.int64)
            owner._mx_replica_scratch = scratch, tags.unbind(0)
        scratch, by_direction = owner._mx_replica_scratch
        compact_dgrad = backward and udma_cache
        tags = by_direction[int(compact_dgrad)]
        if compact_dgrad:
            planes = tuple(storage[:value.numel()].view_as(value) for storage, value in zip(scratch, inputs))
        else:
            planes = tuple(value.view(shape) for value, shape in zip(scratch, shapes))
    else:
        planes = tuple(value.new_empty(shape) for value, shape in zip(inputs, shapes))
        if not direct_home:
            for result, source in zip(planes, inputs):
                result[:home].view(torch.uint8).copy_(source.view(torch.uint8))
    descriptor = balance.make_forward_descriptor(mapping, ready, owner_push, tags)
    return planes[:2], planes[2:], (descriptor, ready) if tags is None else (descriptor, ready, tags)


def _execution_weights(owner, q1, q2, placement, allocations, *, owner_push=False, direct_home=False,
                       cacheable=False, publish=True, backward=False):
    if placement is None or not placement.uses_physical:
        allocations.remember((*q1, *q2))
        return q1, q2, ()
    if not owner_push and publish:
        _publish_mx(owner, q1, q2, placement.mapping, cacheable=cacheable, backward=backward)
    first, second, replica = _physical_weight_planes(
        owner, placement.mapping, q1, q2, owner_push=owner_push, direct_home=direct_home,
        cacheable=cacheable, backward=backward, defer_ready=not publish,
    )
    allocations.remember((*first, *second, *replica))
    placement.mapping.record_stream(torch.npu.current_stream())
    return first, second, replica


def _launch_forward(owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, placement=None, prepared=None):
    allocations = _extension()._StreamAllocations()
    pending = getattr(placement, "forward_weights", None)
    if prepared is not None:
        caller = torch.npu.current_stream(x.device)
        for operand in prepared:
            if caller != operand.stream:
                caller.wait_event(operand.ready)
            for value in (*operand.forward_pair, *operand.dgrad_pair):
                value.record_stream(caller)
        q1, q2 = (operand.forward_pair for operand in prepared)
    elif pending is not None:
        q1, q2, ready = pending
        placement.forward_weights = None
        caller = torch.npu.current_stream(x.device)
        caller.wait_event(ready)
        for value in (*q1, *q2):
            value.record_stream(caller)
    else:
        legacy, _ = _routed_weight_layout(w1, w2)
        if legacy:
            w1, w2 = w1.transpose(-1, -2), w2.transpose(-1, -2)
        q1, q2 = _block_quant(w1)[:2], _block_quant(w2)[:2]
    execution = getattr(placement, "forward_execution", None)
    home = ()
    admission = None
    if execution is None:
        q1, q2, replica = _execution_weights(owner, q1, q2, placement, allocations,
                                             owner_push=owner.flexbal_owner_push, cacheable=prepared is not None)
    else:
        # Home slots read the original planes. Only replica slots are filled by the wave.
        home = (*q1, *q2)
        admission = placement._work[-8:]
        q1, q2, replica = execution
        placement.forward_execution = None
        allocations.remember((*q1, *q2, *replica))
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
        replica[0] if replica else None,
        home,
        admission,
    )
    if execution is not None:
        # Only synchronize the planner stream for the public admission result.
        # Both already-submitted consumers check this invocation's status on device.
        with torch.npu.stream(owner._planner_stream):
            placement.check_status()
    return state, q1, allocations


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
    def forward(ctx, owner, limit, x, ids, p, w1, w2, out, sw1, sw2, placement=None, sequence=0, prepared=None):
        ctx.placement, ctx.sequence = placement, sequence
        ctx.legacy_weights, _ = _routed_weight_layout(w1, w2)
        ctx.rebuild_dispatch = None if owner.save_dispatched_x else owner.dispatch_rebuilder
        factory = getattr(owner, "dispatch_rebuilder_factory", None)
        if not owner.save_dispatched_x and factory is not None:
            ctx.rebuild_dispatch = factory(ids, w1.shape[0] * (2 if placement and placement.uses_physical else 1))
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
        shared = () if finish_forward is not None else _shared_forward_inputs(x, sw1, sw2, owner, placement)
        ctx.shared_backward = getattr(owner, "shared_backward", None)
        ctx.shared_mx = sw1 is not None and owner.shared_precision == "mxfp8"
        shared_z = shared[3] if shared and owner.save_shared_gate_up else None
        state, w1_forward, allocations = _launch_forward(
            owner, x, ids, p, w1, w2, out, limit, not recompute, owner.save_dispatched_x, capture is not None, shared,
            placement, prepared
        )
        if placement is not None:
            placement.physical_counts = state.counts
        if finish_forward is not None:
            sy, shared_z = finish_forward()
            out.copy_((out.float() + sy.float()).to(out.dtype))
        if capture is not None:
            capture.forward = state.timer
        offsets = state.offsets
        ctx.dispatch_bf16 = owner.dispatch_bf16
        ctx.source_replay = replay_x
        routes = state.routes
        buffers = [routes, offsets]
        dispatch = state.dispatch if owner.save_dispatched_x else (x if replay_x else None)
        scales = state.scales if owner.save_dispatched_x else None
        token = ts = None
        layout = state.counts if ctx.rebuild_dispatch is not None else offsets[-1:]
        ctx.backward_layout = layout.to("cpu", non_blocking=True)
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
        )
        ctx.mark_non_differentiable(state.counts)
        ctx.mark_dirty(out)
        return out, state.counts

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None):
        w1, w2, dispatch, scales, token, ts, routes, offsets, shared_x, sw1, sw2, shared_z, *saved = ctx.saved_tensors
        if w1 is None:
            weights, saved = saved[:4], saved[4:]
        owner = ctx.owner
        capture = ctx.capture
        runtime = owner._runtime
        placement = ctx.placement
        physical = placement is not None and placement.uses_physical
        with owner._lock:
            runtime.ensure_alive()
            caller = runtime.use_caller_stream()
            admission = None
            admission_stream = None
            # Plan creation on the first backward still uses synchronous admission.
            replica_pipeline = not owner._udma_stages or (
                owner._udma_replica_cache and w1 is None and dy.shape[0] == 4096
            )
            if placement:
                from ._rank_plan import call_signature, check_admission, rank_control
                if (physical and ctx.shared_mx and owner.fuse_shared_and_redispatch
                        and ctx.source_replay and not ctx.dispatch_bf16 and replica_pipeline
                        and not ctx.recompute and ctx.shared_backward is None and shared_z is not None
                        and w1 is None and owner._w8a8_backward_plan is not None):
                    admission_stream = owner._planner_stream
                    admission_stream.wait_stream(caller)
                else:
                    rank_control(owner, "W8A8 backward", None, ctx.sequence)
            try:
                source = dispatch if shared_x is None else shared_x
                finish_shared = None
                if sw1 is not None and ctx.shared_backward is not None:
                    finish_shared = ctx.shared_backward(source, sw1, sw2, shared_z, dy, ctx.limit)
                ctx.counts_ready.synchronize()
                if ctx.rebuild_dispatch is not None:
                    counts = ctx.backward_layout.tolist()
                    rows = sum(counts)
                else:
                    rows = int(ctx.backward_layout.item())
                maps = routes[:rows]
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
                    if admission_stream is not None:
                        p = dy.new_empty((0,), dtype=ctx.p_dtype)
                    else:
                        p = maps[:, 3].contiguous().view(torch.float32).to(ctx.p_dtype)
                    if dispatch is None:
                        dispatch = token
                    elif not ctx.source_replay:
                        dispatch = dispatch[:rows]
                        if scales is not None:
                            scales = scales[:rows]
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
                home_weights = weights if physical else ()
                q1, q2, replica = _execution_weights(
                    owner, weights[:2], weights[2:], placement, ctx.allocations,
                    direct_home=bool(home_weights), cacheable=w1 is None, publish=admission_stream is None,
                    backward=True,
                )
                weights = (*q1, *q2)
                shared = ()
                recompute_shared = sw1 is not None and shared_z is None
                dsw1 = dsw2 = None
                if sw1 is not None and ctx.shared_backward is None:
                    if recompute_shared:
                        shared_z = source.new_empty((2, source.shape[0], sw2.shape[-1]))
                    dsw1, dsw2 = torch.empty_like(sw1), torch.empty_like(sw2)
                    shared = (source, sw1, sw2, shared_z, dsw1, dsw2)
                    if ctx.shared_mx:
                        forward_operands = (*_shared_operand(source), *_shared_operand(sw1)) if recompute_shared else ()
                        dgrad_planes = _shared_weight_planes(
                            owner, sw1, sw2, backward=True,
                            cacheable=w1 is None and owner.flexbal and owner.fuse_shared_and_redispatch,
                        )
                        native_tokens = (placement and placement.uses_physical and owner.fuse_shared_and_redispatch
                                         and ctx.source_replay and not ctx.dispatch_bf16 and replica_pipeline
                                         and not ctx.recompute and not recompute_shared and source.shape[0] % 64 == 0)
                        routed_dy = (native_tokens and owner._udma_replica_cache and admission_stream is not None and source.shape[0] % 256 == 0
                                     and source.shape[0] % (2 * owner._balance.aic_workers) == 0
                                     and source.shape[1] % 256 == 0)
                        dy_planes = () if routed_dy else _shared_operand(contiguous_dy)
                        shared += (*forward_operands, *dy_planes, *dgrad_planes)
                        if not native_tokens:
                            shared += (*_token_operand(source), *_token_operand(contiguous_dy))
                if capture is not None:
                    capture.begin_backward()
            except Exception as failure:
                if admission_stream is not None:
                    with torch.npu.stream(admission_stream):
                        rank_control(owner, "W8A8 backward", str(failure), ctx.sequence)
                raise
            if admission_stream is not None:
                with torch.npu.stream(admission_stream):
                    signature = call_signature("W8A8 backward", ctx.sequence)
                    admission = owner._balance.rank_control(signature, False, True)
                    _publish_mx(owner, home_weights[:2], home_weights[2:], placement.mapping, admission,
                                cacheable=True, backward=True, replica_ready=replica[1])
                caller.wait_stream(admission_stream)
            if finish_shared is not None:
                shared_dx, dsw1, dsw2 = finish_shared()
            balance_args = ()
            if physical:
                balance_args = (
                    placement.mapping, owner._balance_offset, owner._gradient_epoch + 1, replica[0], home_weights
                )
            admission_args = {"admission": admission, "route_weights_from_maps": True} if admission is not None else {}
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
                *balance_args,
                transpose_weight_grad=ctx.legacy_weights and not physical,
                **admission_args,
            )
            if admission is not None:
                # Both collectives were submitted with the same device predicate.
                with torch.npu.stream(admission_stream):
                    status = int(admission[0].item())
                plan.finish_admission(status == 0)
                check_admission(status)
            if balance_args:
                owner._gradient_epoch += 1
            if capture is not None:
                capture.backward = timer
        if finish_shared is not None:
            dx = (dx.float() + shared_dx.float()).to(dx.dtype)
        if ctx.legacy_weights and physical:
            # Replica gradients are reduced in the canonical tile layout.
            dw1, dw2 = dw1.transpose(-1, -2).contiguous(), dw2.transpose(-1, -2).contiguous()
        return None, None, dx, None, dp, dw1, dw2, None, dsw1, dsw2, None, None, None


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


def _shared_forward_inputs(x, w1, w2, owner, placement=None):
    if w1 is None:
        return ()
    state = (x, w1, w2, x.new_empty((2, x.shape[0], w2.shape[-1])))
    if owner.shared_precision == "mxfp8":
        prepared = getattr(placement, "shared_weight_planes", None)
        if prepared is None:
            state += (*_shared_operand(w1), *_shared_operand(w2))
        else:
            planes, ready = prepared
            placement.shared_weight_planes = None
            caller = torch.npu.current_stream()
            caller.wait_event(ready)
            for tensor in planes:
                tensor.record_stream(caller)
            state += planes
    return state


def validate_shared(buffer, sw1, sw2, match):
    if buffer.num_shared_experts == 0:
        if sw1 is not None or sw2 is not None:
            raise ValueError("Configure num_shared_experts=1 to supply shared weights")
        return ()
    if not isinstance(sw2, torch.Tensor) or sw2.ndim != 3 or sw2.shape[-1] == 0 or sw2.shape[-1] % 64:
        raise ValueError("shared_l2_weights must be BF16 [1,H,F_shared] with F_shared divisible by 64")
    f = sw2.shape[-1]
    match(sw1, (1, 2 * f, buffer.hidden), (torch.bfloat16,), "shared_l1_weights")
    match(sw2, (1, buffer.hidden, f), (torch.bfloat16,), "shared_l2_weights")
    return sw1, sw2


def run(y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1=None, sw2=None, prepared=None):
    runtime = buffer._runtime
    with buffer._lock:
        runtime.ensure_alive()
        caller = runtime.use_caller_stream()
        sequence = buffer._sequence
        try:
            limit = 0.0 if activation_clamp is None else float(activation_clamp)
            if not math.isfinite(limit) or not 0 <= limit <= torch.finfo(torch.float32).max:
                raise ValueError("activation_clamp must be a finite, nonnegative FP32 value")
            bs, h, f = y.shape[0], buffer.hidden, buffer.intermediate_hidden
            e = buffer.num_experts // runtime.world_size
            match = validate_inputs(buffer, bs, x, ids, p)
            match(y, (bs, h), (torch.bfloat16,), "y")
            weight_types = (torch.bfloat16,) if prepared is None else (torch.float32, torch.bfloat16)
            legacy, _ = _routed_weight_layout(w1, w2, (e, h, f))
            shapes = ((e, 2 * f, h), (e, h, f))
            for weight, (_, n, k), name in zip((w1, w2), shapes, ("l1_weights", "l2_weights")):
                match(weight, (e, k, n) if legacy else (e, n, k), weight_types, name, contiguous=prepared is None)
            if prepared is not None:
                if len(prepared) != 2 or not all(isinstance(w, PreparedW8A8Weight) for w in prepared):
                    raise ValueError("prepared_weights must contain the two outputs of prepare_w8a8_weights")
                for operand, shape in zip(prepared, shapes):
                    if operand.forward_pair[0].shape != shape or operand.forward_pair[0].device != w1.device:
                        raise ValueError("Prepared routed weights must match the local layer shape and device")
            shared = validate_shared(buffer, sw1, sw2, match)
            inputs = (x, ids, p, w1, w2, *shared)
            input_storage = {t.untyped_storage().data_ptr() for t in inputs}
            y_storage = y.untyped_storage().data_ptr()
            if y.requires_grad or y_storage in input_storage:
                raise ValueError("y must be separate storage without an existing autograd history")
            if stats is not None:
                match(stats, (e,), (torch.int32,), "cumulative_local_expert_recv_stats")
                if stats.untyped_storage().data_ptr() in (input_storage | {y_storage}):
                    raise ValueError("Cumulative stats must not alias inputs or output")
            gradients = torch.is_grad_enabled() and any(t.requires_grad for t in (x, p, w1, w2, *shared))
            placement = None
            experts = e
            if buffer.fuse_shared_and_redispatch and (buffer.shared_forward or buffer.shared_backward
                    or buffer.dispatch_rebuilder or buffer.dispatch_rebuilder_factory or buffer.save_dispatched_x):
                raise ValueError("Fused shared and redispatch requires native shared forward/backward and source replay")
            if buffer.flexbal:
                from ._rank_plan import DeviceRankPlan, call_signature
                if buffer.dispatch_rebuilder is not None and buffer.dispatch_rebuilder_factory is None:
                    raise ValueError("Use dispatch_rebuilder_factory(physical_ids, local_slots) with FlexBal")
                if ids.numel() > buffer.max_recv_tokens:
                    raise ValueError("Average execution count exceeds max_recv_tokens")
                timer_capture = getattr(buffer, "_timer_capture", None)
                outputs = buffer._balance.rank_outputs(ids, timer_capture is not None)
                prepare_shared = bool(shared) and buffer.shared_forward is None and buffer.shared_precision == "mxfp8"
                cache_shared = prepare_shared and prepared is not None and buffer.fuse_shared_and_redispatch
                home_planes = shared_planes = weights_ready = None
                if cache_shared:
                    _, cached = _shared_weight_snapshot(buffer, (sw1, sw2), backward=False)
                    if cached is not None:
                        _, _, shared_planes, _, weights_ready = cached
                # Independent of placement. Quantize immutable home weights while the
                # caller runs the rank planner. Cached planes already carry a readiness event.
                if prepared is None or (prepare_shared and shared_planes is None):
                    stream = buffer._weight_stream
                    stream.wait_stream(caller)
                    with torch.no_grad(), torch.npu.stream(stream):
                        if prepared is None:
                            w1.record_stream(stream)
                            w2.record_stream(stream)
                            home = (w1.transpose(-1, -2), w2.transpose(-1, -2)) if legacy else (w1, w2)
                            home_planes = tuple(_block_quant(weight)[:2] for weight in home)
                        if prepare_shared:
                            sw1.record_stream(stream)
                            sw2.record_stream(stream)
                            shared_planes = _shared_weight_planes(buffer, sw1, sw2, cacheable=cache_shared)
                        weights_ready = stream.record_event()
                forward_weights = (*home_planes, weights_ready) if home_planes is not None else None
                parallel = (shared_planes is not None and buffer.fuse_shared_and_redispatch
                            and buffer.gmm1_save_type == "mxfp8" and not buffer.flexbal_owner_push
                            and not buffer.dispatch_bf16 and not buffer.flexbal_fixed_owner)
                if parallel:
                    buffer._planner_stream.wait_stream(caller)
                    buffer._prepare(bs, experts=2 * e)
                    pairs = home_planes if prepared is None else tuple(w.forward_pair for w in prepared)
                    execution = _physical_weight_planes(
                        buffer, outputs[1], *pairs, direct_home=True, cacheable=prepared is not None, defer_ready=True
                    )
        except Exception as failure:
            if buffer.flexbal:
                from ._rank_plan import rank_control
                rank_control(buffer, "W8A8 forward", str(failure), None)
            raise
        if buffer.flexbal:
            physical, mapping, workspace = outputs
            signature = (sequence, bs, limit, str(p.dtype), gradients, buffer.save_dispatched_x,
                         buffer.dispatch_rebuilder_factory is not None, buffer.shared_forward is not None,
                         buffer.shared_backward is not None, sw2.shape[-1] if shared else 0)
            planner_stream = buffer._planner_stream if parallel else caller
            with torch.npu.stream(planner_stream):
                buffer._balance.rank_plan(ids, physical, mapping, workspace, buffer.max_recv_tokens,
                                          buffer.flexbal_proportional, call_signature("W8A8 forward", signature),
                                          p, buffer.flexbal_fixed_owner)
                placement = DeviceRankPlan(physical, mapping, workspace, e, buffer.max_recv_tokens,
                                           buffer.flexbal_proportional, buffer.flexbal_fixed_owner, defer_status=parallel)
                if parallel:
                    if prepared is None:
                        planner_stream.wait_event(weights_ready)
                    else:
                        for weight in prepared:
                            planner_stream.wait_event(weight.ready)
                    q1, q2 = pairs
                    # Publish only after admission. The MegaMoE wave then uses
                    # its routed input quantization for the shared projections.
                    _publish_mx(buffer, q1, q2, mapping, workspace[-8:],
                                cacheable=prepared is not None, replica_ready=execution[2][1])
            if parallel:
                caller.wait_stream(planner_stream)
                placement.forward_execution = execution
            placement.forward_weights = forward_weights
            if shared_planes is not None:
                placement.shared_weight_planes = (shared_planes, weights_ready)
            if timer_capture is not None:
                timer_capture.rank_workspace = workspace
            if placement.uses_physical:
                ids, experts = physical, 2 * e
        buffer._prepare(bs, experts=experts)
        # Native forward records the tensors it reads; these originals are converted in Python.
        if prepared is None:
            w1.record_stream(caller)
            w2.record_stream(caller)
        if gradients:
            y, counts = W8A8Function.apply(buffer, limit, x, ids, p, w1, w2, y, sw1, sw2, placement, sequence, prepared)
        else:
            provider = getattr(buffer, "shared_forward", None)
            finish = provider(x, sw1, sw2, False) if sw1 is not None and provider is not None else None
            shared_inputs = () if finish is not None else _shared_forward_inputs(x, sw1, sw2, buffer, placement)
            counts = _launch_forward(buffer, x, ids, p, w1, w2, y, limit, False, False, False, shared_inputs, placement, prepared)[0].counts
            if finish is not None:
                sy, _ = finish()
                y.copy_((y.float() + sy.float()).to(y.dtype))
        if placement and placement.uses_physical:
            # Public counts describe logical home experts, including rows a replica executed.
            totals = placement._work[:runtime.world_size * buffer.num_experts].reshape(runtime.world_size, -1)
            counts = totals[:, runtime.rank * e:(runtime.rank + 1) * e].sum(0, dtype=torch.int32)
        if placement is not None:
            buffer._sequence += 1
            buffer.last_plan = placement
        if stats is not None:
            stats.add_(counts)
            stats.record_stream(caller)
    return y, counts
