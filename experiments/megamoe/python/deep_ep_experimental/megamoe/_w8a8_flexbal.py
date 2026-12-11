# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""FlexBal training path for the shared W8A8 kernels."""

import math
from dataclasses import dataclass
from typing import Callable
from weakref import ref

import torch
from torch.autograd.function import once_differentiable

from ._rank_plan import Invocation, PlanDiagnostics
from .api import _extension, _routed_weight_layout
from ._w8a8 import (
    PreparedSharedW8A8Weights,
    PreparedW8A8Weight,
    _block_quant,
    _quantize,
    _shared_forward_inputs as _prepared_shared_forward_inputs,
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


def _shared_dgrad_from_blocks(first, second):
    q1, _, st1 = first
    q2, _, st2 = second
    # Treat Gate/Up as a batch of two matrices. Transpose directly into
    # consumer order so neither plane needs a separate transpose and concat.
    rows, hidden = q1.shape
    w1 = q1.view(torch.uint8).view(2, rows // 2, hidden).transpose(1, 2).contiguous()
    s1 = st1.view(torch.uint8).reshape(2, -1, hidden, 2).transpose(1, 2).contiguous()
    return (
        w1.view(2 * hidden, rows // 2).view(q1.dtype),
        s1.view(2 * hidden, -1),
        q2.view(torch.uint8).T.contiguous().view(q2.dtype),
        st2.view(torch.uint8).transpose(0, 1).contiguous().flatten(1),
    )


class _PreparedSharedWeights:
    def __init__(self, weights, operands):
        self.weights = weights
        self.versions = tuple(t._version for t in weights)
        self.operands = operands

    def validate(self, w1, w2):
        if any(expected is not actual or version != actual._version
               for expected, actual, version in zip(self.weights, (w1, w2), self.versions)):
            raise ValueError("Shared weights changed after prepare_w8a8_weights")
        return self.operands


class _PreparedWeightsWithShared(tuple):
    def __new__(cls, routed, shared):
        result = super().__new__(cls, routed)
        result.shared = shared
        return result


def _prepare_shared_planes(w1, w2):
    native = getattr(_extension(), "quantize_shared_w8a8_2d", None)
    if native is not None:
        forward, first, second = native(w1, w2)
        return tuple(forward), (tuple(first), tuple(second))
    blocks = tuple(_block_quant(value[0]) for value in (w1, w2))
    forward = tuple(operand for q, scale, _ in blocks
                    for operand in (q, scale.view(torch.uint8).flatten(1)))
    return forward, blocks


@torch.no_grad()
def prepare_shared_weights(routed, shared, device):
    if not isinstance(shared, (tuple, list)) or len(shared) != 2:
        raise ValueError("shared_weights must contain (shared W1, shared W2)")
    w1, w2 = shared
    if (any(not isinstance(t, torch.Tensor) or t.device != device or t.dtype != torch.bfloat16
            or t.ndim != 3 or t.shape[0] != 1 or not t.is_contiguous() or t.is_inference()
            for t in shared)
            or w1.shape[1] != 2 * w2.shape[2] or w1.shape[2] != w2.shape[1]
            or not w2.shape[1] or not w2.shape[2] or w2.shape[1] % 64 or w2.shape[2] % 64):
        raise ValueError("shared_weights must be local versioned BF16 [1, 2F, H] and [1, H, F] with H/F aligned to 64")
    stream = torch.npu.current_stream(device)
    w1.record_stream(stream)
    w2.record_stream(stream)
    forward, blocks = _prepare_shared_planes(w1, w2)
    operands = PreparedSharedW8A8Weights(forward, _shared_dgrad_from_blocks(*blocks), stream, stream.record_event())
    return _PreparedWeightsWithShared(routed, _PreparedSharedWeights((w1, w2), operands))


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


def _publish_mx(owner, q1, q2, mapping, *, cacheable=False):
    planes = q1[0], q2[0], q1[1], q2[1]
    epoch = 0
    if (cacheable and not getattr(owner, "_w8a8_standalone", False)
            and all(not plane.is_inference() for plane in planes)):
        current = tuple((plane._version, plane.data_ptr()) for plane in planes)
        epoch, references, versions = owner._mx_publication
        if versions != current or not all(pointer() is plane for pointer, plane in zip(references, planes)):
            epoch += 1
            owner._mx_publication = epoch, tuple(ref(plane) for plane in planes), current
    owner._balance.publish_mx(*planes, mapping, epoch)


def _physical_weight_planes(owner, mapping, q1, q2, *, owner_push=False, direct_home=False, cacheable=False,
                            backward=False, symmetric_weights=()):
    balance = owner._balance
    home = q1[0].shape[0]
    ready_shape = (2, 2 * home, balance.aic_workers, 16)
    ready = getattr(owner, "_mx_replica_ready", None)
    if ready is None:
        ready = mapping.new_empty(ready_shape)
        owner._mx_replica_ready = ready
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
    else:
        # The caller stream is serialized across launches. Every call overwrites
        # the slots it executes, with new readiness lines and no residency tags.
        compact = direct_home and not owner_push and (not backward or staged_udma_pull)
        if compact:
            shapes = tuple(value.shape for value in inputs)
        key = tuple((tuple(shape), value.dtype) for shape, value in zip(shapes, inputs))
        # GMM1 recompute saves the invocation's physical W1 in autograd.
        # Only launch-local buffers can be overwritten by the next invocation.
        save_for_recompute = not backward and not direct_home and owner.gmm1_save_type == "none"
        arena, views = (None, {}) if save_for_recompute else getattr(owner, "_replica_execution_arena", (None, {}))
        planes = views.get(key)
        if planes is None:
            sizes = tuple(math.prod(shape) * value.element_size() for shape, value in zip(shapes, inputs))
            strides = tuple((size + 511) // 512 * 512 for size in sizes)
            required = sum(strides)
            with torch.inference_mode(False):
                if arena is None or arena.numel() < required:
                    arena, views = inputs[0].new_empty((required,), dtype=torch.uint8), {}
                planes = []
                offset = 0
                for shape, value, size, stride in zip(shapes, inputs, sizes, strides):
                    planes.append(arena[offset:offset + size].view(value.dtype).view(shape))
                    offset += stride
                planes = views[key] = tuple(planes)
                if not save_for_recompute:
                    owner._replica_execution_arena = arena, views
        if not direct_home:
            for result, source in zip(planes, inputs):
                result[:home].view(torch.uint8).copy_(source.view(torch.uint8))
    descriptor = balance.make_forward_descriptor(mapping, ready, owner_push, tags, staged_udma_pull, symmetric_weights)
    return planes[:2], planes[2:], (descriptor, ready) if tags is None else (descriptor, ready, tags)


def _execution_weights(owner, q1, q2, mapping, allocations, *, owner_push=False, direct_home=False,
                       cacheable=False, backward=False):
    if mapping is None:
        allocations.remember((*q1, *q2))
        return q1, q2, ()
    symmetric_weights = owner._symmetric_weight_addresses((*q1, *q2)) if not owner_push else ()
    if not owner_push and not symmetric_weights:
        _publish_mx(owner, q1, q2, mapping, cacheable=cacheable)
    first, second, replica = _physical_weight_planes(
        owner, mapping, q1, q2, owner_push=owner_push, direct_home=direct_home,
        cacheable=cacheable and not symmetric_weights, backward=backward, symmetric_weights=symmetric_weights,
    )
    caller = torch.npu.current_stream()
    if len(replica) == 2:
        # The four views share one backing allocation, which can be used by
        # alternating caller streams before the arena grows or is released.
        first[0].record_stream(caller)
        allocations.remember((first[0], replica[1]))
    else:
        allocations.remember((*first, *second, *replica[1:]))
    mapping.record_stream(caller)
    return first, second, replica


def _launch_forward(owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, invocation=None, prepared=None):
    allocations = _extension()._StreamAllocations()
    pending = invocation.forward_weights if invocation is not None else None
    rank_launch = invocation.rank_launch if invocation is not None else ()
    if prepared is not None:
        if not rank_launch:
            caller = torch.npu.current_stream(x.device)
            for operand in prepared:
                if caller != operand.stream:
                    caller.wait_event(operand.ready)
                for value in operand.forward_pair:
                    value.record_stream(caller)
        q1, q2 = (operand.forward_pair for operand in prepared)
    elif pending is not None:
        q1, q2, ready = pending
        invocation.forward_weights = None
        caller = torch.npu.current_stream(x.device)
        caller.wait_event(ready)
        for value in (*q1, *q2):
            value.record_stream(caller)
    else:
        legacy, _ = _routed_weight_layout(w1, w2)
        if legacy:
            w1, w2 = w1.transpose(-1, -2), w2.transpose(-1, -2)
        q1, q2 = _block_quant(w1)[:2], _block_quant(w2)[:2]
    mapping = invocation.body.mapping if invocation is not None else None
    direct_home = (mapping is not None
                   and owner.fuse_shared_and_redispatch and owner.gmm1_save_type == "mxfp8"
                   and not owner.flexbal_owner_push and not owner.dispatch_bf16)
    home = (*q1, *q2) if direct_home else ()
    q1, q2, replica = _execution_weights(
        owner, q1, q2, mapping, allocations, owner_push=owner.flexbal_owner_push,
        direct_home=direct_home, cacheable=prepared is not None,
    )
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
        *rank_launch,
    )
    if rank_launch:
        invocation.rank_launch = ()
    return state, q1, allocations


@dataclass(frozen=True)
class SavedExecution:
    sequence: int
    rebuild_dispatch: Callable | None
    source_replay: bool


class W8A8Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, limit, x, ids, p, w1, w2, out, sw1, sw2, invocation=None, sequence=0, prepared=None,
                weight_grad_dtype=torch.bfloat16, weight_grad_out=(), prepared_shared=None):
        mapping = invocation.body.mapping if invocation is not None else None
        ctx.weight_grad_dtype = weight_grad_dtype
        ctx.weight_grad_out = weight_grad_out
        ctx.legacy_weights, _ = _routed_weight_layout(w1, w2)
        rebuild_dispatch = None if owner.save_dispatched_x else owner.dispatch_rebuilder
        factory = getattr(owner, "dispatch_rebuilder_factory", None)
        if not owner.save_dispatched_x and factory is not None:
            rebuild_dispatch = factory(ids, w1.shape[0] * (2 if invocation is not None else 1))
        replay_x = not owner.save_dispatched_x and rebuild_dispatch is None
        capture = getattr(owner, "_timer_capture", None)
        ctx.capture = capture
        if capture is not None:
            capture.claim()
        recompute = owner.gmm1_save_type == "none"
        external_forward = getattr(owner, "shared_forward", None)
        finish_forward = None
        if sw1 is not None and external_forward is not None:
            finish_forward = external_forward(x, sw1, sw2, owner.save_shared_gate_up)
        shared = () if finish_forward is not None else _shared_forward_inputs(
            x, sw1, sw2, owner, invocation, prepared_shared,
        )
        ctx.shared_backward = getattr(owner, "shared_backward", None)
        ctx.shared_mx = sw1 is not None and owner.shared_precision == "mxfp8"
        shared_z = shared[3] if shared and owner.save_shared_gate_up else None
        state, w1_forward, allocations = _launch_forward(
            owner, x, ids, p, w1, w2, out, limit, not recompute, owner.save_dispatched_x, capture is not None, shared,
            invocation, prepared
        )
        shared_dgrad = ()
        ctx.shared_dgrad_ready = None
        blocks = invocation.shared_blocks if invocation is not None else None
        if blocks is not None:
            invocation.shared_blocks = None
            with torch.npu.stream(owner._weight_stream):
                shared_dgrad = _shared_dgrad_from_blocks(*blocks)
                ctx.shared_dgrad_ready = owner._weight_stream.record_event()
        if finish_forward is not None:
            sy, shared_z = finish_forward()
            out.copy_((out.float() + sy.float()).to(out.dtype))
        if capture is not None:
            capture.forward = state.timer
        if mapping is not None:
            offsets = state.offsets
        else:
            offsets = torch.cat((state.counts.new_zeros(1), state.counts.cumsum(0, dtype=torch.int32)))
        ctx.dispatch_bf16 = owner.dispatch_bf16
        ctx.execution = SavedExecution(sequence, rebuild_dispatch, replay_x)
        routes = state.routes
        buffers = [routes, offsets]
        dispatch = state.dispatch if owner.save_dispatched_x else (x if replay_x else None)
        scales = state.scales if owner.save_dispatched_x else None
        token = ts = None
        if not replay_x:
            layout = state.counts if rebuild_dispatch is not None else offsets[-1:]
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
        ctx.has_prepared_shared = prepared_shared is not None
        prepared_shared_planes = (*prepared_shared.forward[:2], *prepared_shared.dgrad) if ctx.has_prepared_shared else ()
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
            mapping,
            x if sw1 is not None and not replay_x else None,
            sw1,
            sw2,
            shared_z,
            *dgrad,
            *(w1_forward if recompute else (state.gate_up,)),
            *shared_dgrad,
            *prepared_shared_planes,
        )
        ctx.mark_non_differentiable(state.counts)
        ctx.set_materialize_grads(False)  # Backward never reads the counts gradient.
        ctx.mark_dirty(out)
        return out, state.counts

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None):
        w1, w2, dispatch, scales, token, ts, routes, offsets, mapping, shared_x, sw1, sw2, shared_z, *saved = ctx.saved_tensors
        shared_dgrad = ()
        prepared_shared = ()
        if ctx.has_prepared_shared:
            saved, prepared_shared = saved[:-6], saved[-6:]
        if ctx.shared_dgrad_ready is not None:
            saved, shared_dgrad = saved[:-4], saved[-4:]
        if w1 is None:
            weights, saved = saved[:4], saved[4:]
        owner = ctx.owner
        capture = ctx.capture
        runtime = owner._runtime
        physical = mapping is not None
        rebuild_dispatch = ctx.execution.rebuild_dispatch
        source_replay = ctx.execution.source_replay
        destinations = ctx.weight_grad_out
        shared_destinations = destinations[2:]
        transpose_output = ctx.legacy_weights and physical
        routed_destinations = () if transpose_output else destinations[:2]
        with owner._lock:
            runtime.ensure_alive()
            caller = runtime.use_caller_stream()
            replica_pipeline = not owner._udma_stages or (
                owner._p1_udma_replica_pipeline and w1 is None and dy.shape[0] % 64 == 0
            )
            flexbal_fast_path = bool(
                physical and ctx.shared_mx and owner.fuse_shared_and_redispatch
                and source_replay and not ctx.dispatch_bf16 and replica_pipeline
                and not ctx.recompute and ctx.shared_backward is None and shared_z is not None
                and w1 is None
            )
            source = dispatch if shared_x is None else shared_x
            finish_shared = None
            if sw1 is not None and ctx.shared_backward is not None:
                finish_shared = ctx.shared_backward(source, sw1, sw2, shared_z, dy, ctx.limit)
            if source_replay:
                rows = owner.max_recv_tokens
            else:
                ctx.counts_ready.synchronize()
                if rebuild_dispatch is not None:
                    counts = ctx.backward_layout.tolist()
                    rows = sum(counts)
                else:
                    rows = int(ctx.backward_layout.item())
            maps = routes[:rows]
            token_pair = () if token is None else (token, ts)
            if rebuild_dispatch is not None:
                padded_rows = sum((n + 63) // 64 * 64 for n in counts)
                rebuilt = rebuild_dispatch()
                if ctx.dispatch_bf16 and isinstance(rebuilt, (tuple, list)) and len(rebuilt) == 3:
                    raise ValueError("dispatch_bf16 requires raw BF16 X or a directly quantized token-axis X")
                dispatch, scales, token_pair, p = _validate_rebuilt_dispatch(
                    rebuilt, owner, rows, padded_rows, ctx.p_dtype, ctx.recompute
                )
            else:
                if flexbal_fast_path:
                    p = dy.new_empty((0,), dtype=ctx.p_dtype)
                else:
                    p = maps[:, 3].contiguous().view(torch.float32).to(ctx.p_dtype)
                if dispatch is None:
                    dispatch = token
                elif not source_replay:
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
                owner, weights[:2], weights[2:], mapping, ctx.allocations,
                direct_home=bool(home_weights), cacheable=w1 is None,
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
                        if prepared_shared:
                            forward_w1 = prepared_shared[:2]
                        else:
                            weight_operand = (
                                _shared_block_operand if getattr(owner, "_shared_weight_quant", "1d") == "2d"
                                else _shared_operand
                            )
                            forward_w1 = weight_operand(sw1)
                        forward_operands = (*_shared_operand(source), *forward_w1)
                    if prepared_shared:
                        dgrad_planes = prepared_shared[2:]
                    elif shared_dgrad:
                        caller.wait_event(ctx.shared_dgrad_ready)
                        dgrad_planes = shared_dgrad
                        for plane in dgrad_planes:
                            plane.record_stream(caller)
                    else:
                        dgrad_planes = _shared_weight_planes(
                            owner, sw1, sw2, backward=True,
                            cacheable=w1 is None and owner.flexbal and owner.fuse_shared_and_redispatch,
                        )
                    native_tokens = (physical and owner.fuse_shared_and_redispatch
                                     and source_replay and not ctx.dispatch_bf16 and replica_pipeline
                                     and not ctx.recompute and not recompute_shared and source.shape[0] % 64 == 0)
                    routed_dy = (native_tokens and owner._p1_udma_replica_pipeline and flexbal_fast_path and source.shape[0] % 256 == 0
                                 and source.shape[0] % (2 * owner._balance.aic_workers) == 0
                                 and source.shape[1] % 256 == 0)
                    dy_planes = () if routed_dy else _shared_operand(contiguous_dy)
                    shared += (*forward_operands, *dy_planes, *dgrad_planes)
                    if not native_tokens:
                        shared += (*_token_operand(source), *_token_operand(contiguous_dy))
            if capture is not None:
                capture.begin_backward()
            if finish_shared is not None:
                shared_dx, dsw1, dsw2 = finish_shared()
            balance_args = {}
            if physical:
                balance_args = {
                    "balance_map": mapping,
                    "balance_offset": owner._balance_offset,
                    "balance_epoch": owner._gradient_epoch + 1,
                    "replica": replica[0],
                    "home_weights": home_weights,
                }
                balance_args.update(flexbal_fast_path=flexbal_fast_path,
                                    route_weights_from_maps=flexbal_fast_path)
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
                source_replay,
                token_pair,
                ctx.dispatch_bf16,
                owner._udma_stages,
                transpose_weight_grad=ctx.legacy_weights and not physical,
                fp32_weight_grad=ctx.weight_grad_dtype == torch.float32,
                weight_grad_out=routed_destinations,
                **balance_args,
            )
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
        return None, None, dx, None, dp, dw1, dw2, None, dsw1, dsw2, None, None, None, None, None, None


def _shared_forward_inputs(x, w1, w2, owner, invocation=None, prepared_shared=None):
    if w1 is None:
        return ()
    if prepared_shared is not None:
        return _prepared_shared_forward_inputs(x, w1, w2, owner, prepared_shared)
    state = (x, w1, w2, x.new_empty((2, x.shape[0], w2.shape[-1])))
    if owner.shared_precision == "mxfp8":
        prepared = invocation.shared_weight_planes if invocation is not None else None
        if prepared is None:
            state += _shared_weight_planes(owner, w1, w2, cacheable=False)
        else:
            planes, ready = prepared
            invocation.shared_weight_planes = None
            caller = torch.npu.current_stream()
            caller.wait_event(ready)
            for tensor in planes:
                tensor.record_stream(caller)
            state += planes
    return state


def _await_registered_weights(buffer, caller, prepared):
    if prepared is None or buffer._symmetric_weight_range is None:
        return False
    planes = tuple(t for weight in prepared for t in weight.forward_pair)
    if not buffer._symmetric_weight_addresses(planes):
        return False
    for weight in prepared:
        if caller != weight.stream:
            caller.wait_event(weight.ready)
    return True


def _publish_and_acquire_weights(buffer, logical_ids, capture, independent, defer_plan):
    if independent:
        buffer._balance.publish_and_acquire_weights()
        return None
    physical, mapping, workspace = buffer._balance.rank_outputs(logical_ids, capture)
    if not defer_plan:
        buffer._balance.rank_plan(logical_ids, physical, mapping, workspace, buffer.max_recv_tokens,
                                  buffer.flexbal_proportional, fixed_owner=buffer.flexbal_fixed_owner)
    return physical, mapping, workspace


def _validate_call(y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1, sw2, prepared,
                   weight_grad_dtype, weight_grad_out, prepared_shared):
    runtime = buffer._runtime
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
    if buffer.fuse_shared_and_redispatch and (buffer.shared_forward or buffer.shared_backward
            or buffer.dispatch_rebuilder or buffer.dispatch_rebuilder_factory or buffer.save_dispatched_x):
        raise ValueError("Fused shared and redispatch requires native shared forward/backward and source replay")
    if buffer.flexbal:
        if buffer.dispatch_rebuilder is not None and buffer.dispatch_rebuilder_factory is None:
            raise ValueError("Use dispatch_rebuilder_factory(physical_ids, local_slots) with FlexBal")
        if ids.numel() > buffer.max_recv_tokens:
            raise ValueError("Average execution count exceeds max_recv_tokens")
    return bs, e, limit, legacy, shared, gradients, weight_grad_dtype, destinations


def run(y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1=None, sw2=None, prepared=None, *,
        weight_grad_dtype=None, weight_grad_out=None, return_counts=True, prepared_shared=None,
        execution_plan=None):
    runtime = buffer._runtime
    with buffer._lock:
        runtime.ensure_alive()
        caller = runtime.use_caller_stream()
        sequence = buffer._sequence
        error = None
        try:
            bundled_shared = getattr(prepared, "shared", None)
            if bundled_shared is not None:
                if prepared_shared is not None:
                    raise ValueError("Supply shared weights in either prepared_weights or prepared_shared_weights")
                if (sw1 is None or sw2 is None or not buffer.fuse_shared_and_redispatch
                        or buffer.shared_precision != "mxfp8" or buffer._shared_weight_quant != "2d"):
                    raise ValueError("Bundled shared weights require fused FlexBal with native 2D MXFP8 shared weights")
                prepared_shared = bundled_shared.validate(sw1, sw2)
            call = _validate_call(y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1, sw2, prepared,
                                  weight_grad_dtype, weight_grad_out, prepared_shared)
        except (ValueError, TypeError, RuntimeError, IndexError) as exc:
            if execution_plan is None:
                raise
            error = str(exc)
        if execution_plan is not None:
            execution_plan.check(buffer, ids, error)
        bs, e, limit, legacy, shared, gradients, weight_grad_dtype, destinations = call
        invocation = None
        experts = e
        if buffer.flexbal:
            from ._rank_plan import DeviceRankPlan
            timer_capture = getattr(buffer, "_timer_capture", None)
            # Both controls release registered weights after the producer event.
            symmetric = _await_registered_weights(buffer, caller, prepared)
            # A native launch writes its physical IDs in place. An explicit plan
            # keeps the online rendezvous on scratch or selects the independent one.
            defer_plan = (execution_plan is None and symmetric and buffer.fuse_shared_and_redispatch
                          and buffer.gmm1_save_type == "mxfp8" and not buffer.flexbal_owner_push
                          and not buffer.dispatch_bf16)
            prepare_shared = (bool(shared) and prepared_shared is None
                              and buffer.shared_forward is None and buffer.shared_precision == "mxfp8")
            cache_shared = (prepare_shared and prepared is not None and buffer.fuse_shared_and_redispatch
                            and not buffer._w8a8_standalone)
            reuse_shared_dgrad = (prepare_shared and gradients and buffer.shared_backward is None
                                  and not cache_shared and buffer._shared_weight_quant == "2d"
                                  and sw1.shape[-2] % 128 == 0 and sw1.shape[-1] % 64 == 0
                                  and sw2.shape[-2] % 64 == 0 and sw2.shape[-1] % 64 == 0)
            home_planes = shared_planes = shared_blocks = weights_ready = None
            if cache_shared:
                _, cached = _shared_weight_snapshot(buffer, (sw1, sw2), backward=False)
                if cached is not None:
                    _, _, shared_planes, _, weights_ready = cached
            enqueue_weights = prepared is None or (prepare_shared and shared_planes is None)
            before_plan = caller.record_event() if enqueue_weights else None
            independent = execution_plan is not None and execution_plan.control == "independent"
            planner_ids = ids
            if execution_plan is not None:
                caller.wait_event(execution_plan._ready)
                planner_ids = execution_plan._logical_ids
            online_outputs = _publish_and_acquire_weights(
                buffer, planner_ids, timer_capture is not None, independent, defer_plan,
            )
            if enqueue_weights:
                stream = buffer._weight_stream
                stream.wait_event(before_plan)
                with torch.no_grad(), torch.npu.stream(stream):
                    if prepared is None:
                        w1.record_stream(stream)
                        w2.record_stream(stream)
                        home = (w1.transpose(-1, -2), w2.transpose(-1, -2)) if legacy else (w1, w2)
                        home_planes = tuple(_block_quant(weight)[:2] for weight in home)
                    if prepare_shared:
                        sw1.record_stream(stream)
                        sw2.record_stream(stream)
                        if reuse_shared_dgrad:
                            shared_planes, shared_blocks = _prepare_shared_planes(sw1, sw2)
                        else:
                            shared_planes = _shared_weight_planes(buffer, sw1, sw2, cacheable=cache_shared)
                    weights_ready = stream.record_event()
            forward_weights = (*home_planes, weights_ready) if home_planes is not None else None
            if execution_plan is not None and execution_plan.mode == "replay":
                body = execution_plan._execution_body
            else:
                physical, mapping, workspace = online_outputs
                online = DeviceRankPlan(physical, mapping, workspace, e, buffer.max_recv_tokens,
                                        buffer.flexbal_proportional, buffer.flexbal_fixed_owner)
                body = online.body(buffer._plan_spec(ids.shape[0]))
            invocation = Invocation(body, forward_weights=forward_weights, shared_blocks=shared_blocks,
                                    shared_weight_planes=(shared_planes, weights_ready) if shared_planes is not None else None)
            if defer_plan:
                invocation.rank_launch = (buffer._balance, (planner_ids, mapping, workspace),
                                          buffer.flexbal_proportional, buffer.flexbal_fixed_owner)
            if timer_capture is not None and online_outputs is not None:
                timer_capture.rank_workspace = online_outputs[-1]
            ids, experts = body.physical_ids, e + body.spec.replica_slots
        buffer._prepare(bs, experts=experts)
        # Native forward records the tensors it reads; these originals are converted in Python.
        if prepared is None:
            w1.record_stream(caller)
            w2.record_stream(caller)
        if gradients:
            y, counts = W8A8Function.apply(
                buffer, limit, x, ids, p, w1, w2, y, sw1, sw2, invocation, sequence, prepared,
                weight_grad_dtype, destinations, prepared_shared,
            )
        else:
            provider = getattr(buffer, "shared_forward", None)
            finish = provider(x, sw1, sw2, False) if sw1 is not None and provider is not None else None
            shared_inputs = () if finish is not None else _shared_forward_inputs(
                x, sw1, sw2, buffer, invocation, prepared_shared,
            )
            counts = _launch_forward(buffer, x, ids, p, w1, w2, y, limit, False, False, False, shared_inputs, invocation, prepared)[0].counts
            if finish is not None:
                sy, _ = finish()
                y.copy_((y.float() + sy.float()).to(y.dtype))
        if invocation is not None:
            invocation.physical_counts = counts
            buffer._sequence += 1
            buffer.last_plan = PlanDiagnostics(body, invocation.physical_counts, caller)
            if return_counts or stats is not None:
                # Public counts are logical, including rows executed by guest slots.
                totals = body.logical_counts
                counts = totals[:, runtime.rank * e:(runtime.rank + 1) * e].sum(0, dtype=torch.int32)
        if stats is not None:
            stats.add_(counts)
            stats.record_stream(caller)
    return y, counts if return_counts else None
