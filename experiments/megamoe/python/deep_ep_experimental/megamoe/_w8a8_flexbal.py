# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""FlexBal training path for the shared W8A8 kernels."""

import math
from weakref import ref

import torch
from torch.autograd.function import once_differentiable

from .api import _extension, _routed_weight_layout
from ._w8a8 import (
    PreparedW8A8Weight,
    _block_quant,
    _quantize,
    _shared_operand,
    _token_operand,
    _validate_rebuilt_dispatch,
    _validate_weight_grad_out,
    quantize_dispatched_x,
    validate_inputs,
    validate_shared,
)


def _shared_block_operand(value):
    q, scale, _ = _block_quant(value.reshape(-1, value.shape[-1]))
    return q, scale.view(torch.uint8).flatten(1)


def _shared_w1_transposed(w1, operand=None):
    gate, up = w1[0].chunk(2)
    return (operand or _shared_operand)(torch.cat((gate.T, up.T)))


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
    cacheable = cacheable and not getattr(owner, "_w8a8_standalone", False)
    snapshot, cached = _shared_weight_snapshot(owner, weights, backward) if cacheable else (None, None)
    if cached is not None:
        _, _, planes, producer, ready = cached
        stream = torch.npu.current_stream(w1.device)
        if stream != producer:
            stream.wait_event(ready)
            for plane in planes:
                plane.record_stream(stream)
        return planes

    block_weights = getattr(owner, "_shared_weight_quant", "1d") == "2d"
    operand = _shared_block_operand if block_weights else _shared_operand
    if backward:
        first = _shared_w1_transposed(w1, operand) if block_weights else _shared_w1_transposed(w1)
        planes = (*first, *operand(w2[0].T))
    else:
        planes = (*operand(w1), *operand(w2))
    if snapshot is not None:
        # The two layouts are immutable snapshots with separate readiness events.
        stream = torch.npu.current_stream(w1.device)
        owner._mx_shared_weight_planes[backward] = (
            tuple(ref(weight) for weight in weights), snapshot, planes, stream, stream.record_event()
        )
    return planes


def _publish_mx(owner, q1, q2, mapping, admission=None, *, cacheable=False, replica_ready=None):
    planes = q1[0], q2[0], q1[1], q2[1]
    epoch = 0
    if (cacheable and not getattr(owner, "_w8a8_standalone", False)
            and all(not plane.is_inference() for plane in planes)):
        current = tuple((plane._version, plane.data_ptr()) for plane in planes)
        epoch, references, versions = owner._mx_publication
        if versions != current or not all(pointer() is plane for pointer, plane in zip(references, planes)):
            epoch += 1
            owner._mx_publication = epoch, tuple(ref(plane) for plane in planes), current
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
    staged_udma_pull = direct_home and not owner_push and getattr(owner, "_p1_udma_replica_pipeline", False)
    if (cacheable and not getattr(owner, "_w8a8_standalone", False)
            and direct_home and not owner_push and owner.fuse_shared_and_redispatch
            and owner.gmm1_save_type == "mxfp8" and not owner._udma_stages
            and all(length % 256 == 0 for length in q1[0].shape[1:])):
        if owner._mx_replica_scratch is None:
            scratch = tuple(value.new_empty((value.numel() * 2,)) for value in inputs)
            tags = mapping.new_zeros((2, home, balance.aic_workers, 8), dtype=torch.int64)
            owner._mx_replica_scratch = scratch, tags
        scratch, tags = owner._mx_replica_scratch
        planes = tuple(value.view(shape) for value, shape in zip(scratch, shapes))
    elif backward and staged_udma_pull:
        # The backward launcher takes direct Home weights separately and only
        # needs execution storage for the replica half.
        planes = tuple(torch.empty_like(value) for value in inputs)
    else:
        planes = tuple(value.new_empty(shape) for value, shape in zip(inputs, shapes))
        if not direct_home:
            for result, source in zip(planes, inputs):
                result[:home].view(torch.uint8).copy_(source.view(torch.uint8))
    descriptor = balance.make_forward_descriptor(mapping, ready, owner_push, tags, staged_udma_pull)
    return planes[:2], planes[2:], (descriptor, ready) if tags is None else (descriptor, ready, tags)


def _execution_weights(owner, q1, q2, placement, allocations, *, owner_push=False, direct_home=False,
                       cacheable=False, publish=True, backward=False):
    if placement is None or not placement.uses_physical:
        allocations.remember((*q1, *q2))
        return q1, q2, ()
    if not owner_push and publish:
        _publish_mx(owner, q1, q2, placement.mapping, cacheable=cacheable)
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
        admission = placement.admission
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


class W8A8Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, limit, x, ids, p, w1, w2, out, sw1, sw2, placement=None, sequence=0, prepared=None,
                weight_grad_dtype=torch.bfloat16, weight_grad_out=()):
        ctx.placement, ctx.sequence = placement, sequence
        ctx.weight_grad_dtype = weight_grad_dtype
        ctx.weight_grad_out = weight_grad_out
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
        if placement is not None and placement.uses_physical:
            offsets = state.offsets
        else:
            offsets = torch.cat((state.counts.new_zeros(1), state.counts.cumsum(0, dtype=torch.int32)))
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
        destinations = ctx.weight_grad_out
        shared_destinations = destinations[2:]
        transpose_output = ctx.legacy_weights and physical
        routed_destinations = () if transpose_output else destinations[:2]
        with owner._lock:
            runtime.ensure_alive()
            caller = runtime.use_caller_stream()
            admission = None
            admission_stream = None
            # Plan creation on the first backward still uses synchronous admission.
            replica_pipeline = not owner._udma_stages or (
                owner._p1_udma_replica_pipeline and w1 is None and dy.shape[0] % 64 == 0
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
            weight_stream = owner._weight_stream if admission_stream is not None and owner._w8a8_standalone else None
            dgrad_planes = None
            try:
                if weight_stream is not None:
                    # Prepare this call's local shared weights while the caller prepares routing.
                    weight_stream.wait_stream(caller)
                    with torch.npu.stream(weight_stream):
                        sw1.record_stream(weight_stream)
                        sw2.record_stream(weight_stream)
                        dgrad_planes = _shared_weight_planes(owner, sw1, sw2, backward=True, cacheable=False)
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
                    if shared_destinations:
                        dsw1, dsw2 = shared_destinations
                    else:
                        dsw1 = torch.empty_like(sw1, dtype=ctx.weight_grad_dtype)
                        dsw2 = torch.empty_like(sw2, dtype=ctx.weight_grad_dtype)
                    shared = (source, sw1, sw2, shared_z, dsw1, dsw2)
                    if ctx.shared_mx:
                        forward_operands = ()
                        if recompute_shared:
                            weight_operand = (
                                _shared_block_operand if getattr(owner, "_shared_weight_quant", "1d") == "2d"
                                else _shared_operand
                            )
                            forward_operands = (*_shared_operand(source), *weight_operand(sw1))
                        if dgrad_planes is None:
                            dgrad_planes = _shared_weight_planes(
                                owner, sw1, sw2, backward=True,
                                cacheable=w1 is None and owner.flexbal and owner.fuse_shared_and_redispatch,
                            )
                        native_tokens = (placement and placement.uses_physical and owner.fuse_shared_and_redispatch
                                         and ctx.source_replay and not ctx.dispatch_bf16 and replica_pipeline
                                         and not ctx.recompute and not recompute_shared and source.shape[0] % 64 == 0)
                        routed_dy = (native_tokens and owner._p1_udma_replica_pipeline and admission_stream is not None and source.shape[0] % 256 == 0
                                     and source.shape[0] % (2 * owner._balance.aic_workers) == 0
                                     and source.shape[1] % 256 == 0)
                        dy_planes = () if routed_dy else _shared_operand(contiguous_dy)
                        shared += (*forward_operands, *dy_planes, *dgrad_planes)
                        if not native_tokens:
                            shared += (*_token_operand(source), *_token_operand(contiguous_dy))
                if capture is not None:
                    capture.begin_backward()
            except Exception as failure:
                if weight_stream is not None:
                    caller.wait_stream(weight_stream)
                if admission_stream is not None:
                    with torch.npu.stream(admission_stream):
                        rank_control(owner, "W8A8 backward", str(failure), ctx.sequence)
                raise
            if admission_stream is not None:
                with torch.npu.stream(admission_stream):
                    signature = call_signature("W8A8 backward", ctx.sequence)
                    admission = owner._balance.rank_control(signature, False, True)
                    _publish_mx(owner, home_weights[:2], home_weights[2:], placement.mapping, admission,
                                cacheable=True, replica_ready=replica[1])
                caller.wait_stream(admission_stream)
            if weight_stream is not None:
                caller.wait_stream(weight_stream)
                for plane in dgrad_planes:
                    plane.record_stream(caller)
            if finish_shared is not None:
                shared_dx, dsw1, dsw2 = finish_shared()
            balance_args = {}
            if physical:
                balance_args = {
                    "balance_map": placement.mapping,
                    "balance_offset": owner._balance_offset,
                    "balance_epoch": owner._gradient_epoch + 1,
                    "replica": replica[0],
                    "home_weights": home_weights,
                }
            if admission is not None:
                balance_args.update(admission=admission, route_weights_from_maps=True)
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
                transpose_weight_grad=ctx.legacy_weights and not physical,
                fp32_weight_grad=ctx.weight_grad_dtype == torch.float32,
                weight_grad_out=routed_destinations,
                **balance_args,
            )
            if admission is not None:
                # Both collectives were submitted with the same device predicate.
                with torch.npu.stream(admission_stream):
                    status = int(admission[0].item())
                plan.finish_admission(status == 0)
                check_admission(status)
            if physical:
                owner._gradient_epoch += 1
            if routed_destinations or shared_destinations:
                torch.autograd.graph.increment_version((*routed_destinations, *shared_destinations))
            if capture is not None:
                capture.backward = timer
        if finish_shared is not None:
            dx = (dx.float() + shared_dx.float()).to(dx.dtype)
        if transpose_output:
            # Owner reduction writes the canonical tile layout.
            dw1, dw2 = dw1.transpose(-1, -2), dw2.transpose(-1, -2)
            if destinations:
                destinations[0].copy_(dw1)
                destinations[1].copy_(dw2)
            else:
                dw1, dw2 = dw1.contiguous(), dw2.contiguous()
        if destinations:
            dw1 = dw2 = None
        if shared_destinations:
            dsw1 = dsw2 = None
        return None, None, dx, None, dp, dw1, dw2, None, dsw1, dsw2, None, None, None, None, None


def _shared_forward_inputs(x, w1, w2, owner, placement=None):
    if w1 is None:
        return ()
    state = (x, w1, w2, x.new_empty((2, x.shape[0], w2.shape[-1])))
    if owner.shared_precision == "mxfp8":
        prepared = getattr(placement, "shared_weight_planes", None)
        if prepared is None:
            state += _shared_weight_planes(owner, w1, w2, cacheable=False)
        else:
            planes, ready = prepared
            placement.shared_weight_planes = None
            caller = torch.npu.current_stream()
            caller.wait_event(ready)
            for tensor in planes:
                tensor.record_stream(caller)
            state += planes
    return state


def run(y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1=None, sw2=None, prepared=None, *,
        weight_grad_dtype=None, weight_grad_out=None):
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
            if weight_grad_dtype is None:
                bf16_destination = (
                    isinstance(weight_grad_out, (tuple, list))
                    and bool(weight_grad_out)
                    and isinstance(weight_grad_out[0], torch.Tensor)
                    and weight_grad_out[0].dtype == torch.bfloat16
                )
                weight_grad_dtype = torch.bfloat16 if bf16_destination else torch.float32
            if weight_grad_dtype not in (torch.float32, torch.bfloat16):
                raise ValueError("weight_grad_dtype must be torch.float32 or torch.bfloat16")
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
                cache_shared = (prepare_shared and prepared is not None and buffer.fuse_shared_and_redispatch
                                and not buffer._w8a8_standalone)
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
                         buffer.shared_backward is not None, sw2.shape[-1] if shared else 0,
                         str(weight_grad_dtype), len(destinations))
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
                    _publish_mx(buffer, q1, q2, mapping, placement.admission,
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
            y, counts = W8A8Function.apply(
                buffer, limit, x, ids, p, w1, w2, y, sw1, sw2, placement, sequence, prepared,
                weight_grad_dtype, destinations,
            )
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
            totals = placement.source_counts()
            counts = totals[:, runtime.rank * e:(runtime.rank + 1) * e].sum(0, dtype=torch.int32)
        if placement is not None:
            buffer._sequence += 1
            buffer.last_plan = placement
        if stats is not None:
            stats.add_(counts)
            stats.record_stream(caller)
    return y, counts
