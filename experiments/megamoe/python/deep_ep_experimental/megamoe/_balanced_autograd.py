# Copyright (c) 2026, Wanhao Zhang

"""Per-invocation physical weights and fixed-owner gradients for BF16."""

import torch
from torch.autograd.function import once_differentiable
from .validation import collective_check
from ._rank_plan import RANK_PLANNERS


@torch.no_grad()
def prepare_execution(owner, has_replicas, physical_map, w1, w2, *, direct_home=False, peer_home_weights=None):
    slots, home = owner.physical_slots, owner.home_experts
    ready = descriptor = None
    if slots == home:
        execution_w1, execution_w2 = w1, w2
    else:
        execution_w1, execution_w2 = owner._get_shared_execution_weights(w1, w2, compact=direct_home)
        if not direct_home:
            execution_w1[:home].copy_(w1)
            execution_w2[:home].copy_(w2)
    if has_replicas:
        ready = torch.zeros((2, slots, owner._balance.aic_workers, 16), dtype=torch.int32, device=w1.device)
        if peer_home_weights is not None:
            descriptor = owner._balance.make_forward_descriptor(
                physical_map, ready, stream_weights=False, peer_home_weights=peer_home_weights
            )
        elif direct_home and owner.fuse_shared_and_redispatch and not getattr(owner._buffer, "_replica_weight_udma", False):
            descriptor = owner._balance.make_forward_descriptor(physical_map, ready, stream_weights=True)
        else:
            descriptor = owner._balance.make_forward_descriptor(physical_map, ready)
    return execution_w1, execution_w2, ready, descriptor


def forward_call(owner, native, call, physical_ids, physical_map, x, p, w1, w2, out, shared_weights=()):
    b = owner._buffer
    caller = b._runtime.use_bf16_caller_stream()
    execution = call.execution
    if execution is None:
        error = None
        try:
            execution = prepare_execution(
                owner, call.has_replicas, physical_map, w1, w2,
                direct_home=call.direct_home, peer_home_weights=call.peer_home_weights,
            )
        except Exception as failure:
            error = str(failure)
        collective_check(owner.group, "balanced execution buffers", error)
    execution_w1, execution_w2, ready, descriptor = execution
    pulls_weights = getattr(b, "_replica_weight_udma", False)
    if call.has_replicas and call.peer_home_weights is None and (pulls_weights or not (call.direct_home and shared_weights)):
        if call.execution is None and not pulls_weights:
            owner._balance.publish_weights(w1, w2)
        else:
            owner._balance.publish_weights(w1, w2, physical_map)
    shared = []
    if shared_weights:
        gate_up = x.new_empty((2, x.shape[0], shared_weights[1].shape[-1]))
        shared = [x, *shared_weights, gate_up]
    options = {}
    if call.direct_home:
        options["home_weights"] = [w1, w2]
        if owner.physical_slots > owner.home_experts and execution_w1 is not w1 and execution_w1.shape[0] == owner.replica_slots:
            options["compact_replica_weights"] = True
    if call.online_plan is not None:
        options["planner_status"] = call.online_plan._status_words
    result = native.forward(
        out, x, physical_ids, p, execution_w1, execution_w2,
        call.max_recv, call.limit, call.save_type, False,
        b.save_dispatched_x and not (shared and getattr(owner, "redispatch_x", True)), descriptor,
        *([shared] if shared else []), **options,
    )
    if call.online_plan is not None:
        # Report admission failure before publishing counts or attaching an autograd
        # node to out. The routed launch already has its unanimous device guard.
        with torch.npu.stream(owner._planner_stream):
            call.online_plan._check_status()
    owner._last_counts = (result.counts.detach(), caller)
    result.saved_state.gmm1_save_type = call.save_type
    # Native forward sees a descriptor containing raw pointers. Retain its
    # indirect allocations until the actual consumer stream is finished.
    for tensor in (physical_ids, physical_map, ready, descriptor, execution_w1, execution_w2, w1, w2):
        if tensor is not None:
            tensor.record_stream(caller)
    return result, shared


class BalancedBF16Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, native, call, physical_ids, physical_map, x, p, w1, w2, out, *shared_weights):
        result, shared = forward_call(
            owner, native, call, physical_ids, physical_map, x, p, w1, w2, out, shared_weights
        )
        ctx.owner, ctx.native, ctx.call = owner, native, call
        ctx.sequence = owner._sequence
        ctx.rebuild = None if owner._buffer.save_dispatched_x else owner.dispatch_rebuilder
        # Home tensors also retain autograd's version checking: an optimizer
        # update between this forward and its backward must not go unnoticed.
        # Reusable replica weight buffers are NOT retained across invocations;
        # backward restores active replicas into owner._shared_exec_weights.
        ctx.save_for_backward(
            p, w1, w2, result.counts,
            result.saved_state, result.dispatch_output, physical_map, physical_ids if ctx.rebuild is not None else None,
            *shared,
        )
        ctx.mark_dirty(out)
        return result.y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        owner, call = ctx.owner, ctx.call
        b = owner._buffer
        with b._lock:
            error = None
            try:
                b._runtime.ensure_alive()
                p, _w1, _w2, counts, saved, dispatch, physical_map, ids, *shared = ctx.saved_tensors
                if dy.dtype != torch.bfloat16 or dy.device != b._device or tuple(dy.shape) != (p.shape[0], owner.hidden):
                    raise ValueError("balanced backward requires BF16 dY matching the forward output")
                caller = b._runtime.use_bf16_caller_stream()
                contiguous_dy = dy.contiguous()
            except Exception as failure:
                error = str(failure)
            # Catch stale parameters and different microbatch backward order on
            # every rank before any rank enters a device collective.
            from ._rank_plan import rank_control
            signature = None if error else (ctx.sequence, call.save_type, call.limit, bool(shared))
            if owner.planner in RANK_PLANNERS:
                rank_control(owner, "balanced backward", error, signature)
            else:
                collective_check(owner.group, "balanced backward", error, signature)
            if contiguous_dy is not dy:
                dy.record_stream(caller)
            if ctx.rebuild is not None:
                dispatch = ctx.rebuild(ids)
            has_replicas = call.has_replicas if call.online_plan is None else not call.online_plan.is_identity
            tile_return = has_replicas and call.gradient_return == "tile"
            in_kernel_restore = (
                tile_return
                and owner.physical_slots > owner.home_experts
                and bool(getattr(owner, "in_kernel_backward_restore", False))
            )
            compact = call.direct_home and owner.physical_slots > owner.home_experts
            execution_w1, execution_w2 = owner._get_shared_execution_weights(_w1, _w2, compact=compact)
            if owner.physical_slots > owner.home_experts:
                if in_kernel_restore:
                    if not compact:
                        execution_w1[:owner.home_experts].copy_(_w1)
                        execution_w2[:owner.home_experts].copy_(_w2)
                    if call.peer_home_weights is None:
                        owner._balance.publish_weights(_w1, _w2, physical_map)
                elif has_replicas:
                    owner._balance.restore_replica_weights(_w1, _w2, physical_map, execution_w1, execution_w2)
                elif not compact:
                    execution_w1[:owner.home_experts].copy_(_w1)
                    execution_w2[:owner.home_experts].copy_(_w2)
            tile_args = (physical_map, owner._balance.base_offset, owner.home_experts) if tile_return else ()
            shared_grads = ()
            options = {}
            if shared:
                source_x, sw1, sw2, _ = shared
                shared_grads = (torch.empty_like(sw1), torch.empty_like(sw2))
                use_replay = bool(getattr(owner, "redispatch_x", True))
                if use_replay:
                    dispatch = source_x
                options = dict(shared=[*shared, *shared_grads], source_replay=use_replay)
            if compact:
                options["home_weights"] = [_w1, _w2]
                options["compact_replica_weights"] = True
            if in_kernel_restore:
                options["restore_replicas_in_kernel"] = True
            if call.peer_home_weights is not None:
                options["peer_home_weights"] = call.peer_home_weights
            result = ctx.native.backward(
                contiguous_dy, p, execution_w1, execution_w2, counts, saved, dispatch,
                call.max_recv, call.limit, call.save_type, False, *tile_args, **options,
            )
            # This is an EP SUM, not an average over replicas. The owner-only
            # shapes match the original Parameters and PyTorch accumulates GA.
            if tile_return:
                dw1, dw2 = result.dw1, result.dw2
            elif has_replicas:
                dw1, dw2 = owner._balance.reduce_gradients(result.dw1, result.dw2, physical_map)
            else:
                dw1, dw2 = result.dw1[:owner.home_experts], result.dw2[:owner.home_experts]
            for tensor in (physical_map, execution_w1, execution_w2):
                tensor.record_stream(caller)
        return None, None, None, None, None, result.dx, result.dtopk_weights, dw1, dw2, None, *shared_grads
