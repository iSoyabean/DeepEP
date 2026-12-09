# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""Per-call BF16 state retained by PyTorch until backward completes."""

import torch
from torch.autograd.function import once_differentiable


class BF16Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, plan, config, x, ids, p, w1, w2, out, grad_dtype, destinations, *shared_weights):
        capture = getattr(owner, "_timer_capture", None)
        ctx.capture = capture
        ctx.grad_dtype, ctx.destinations = grad_dtype, destinations
        ctx.rebuild_dispatch = None if owner.save_dispatched_x else owner.dispatch_rebuilder
        if ctx.rebuild_dispatch is not None and not callable(ctx.rebuild_dispatch):
            raise ValueError("dispatch_rebuilder must be a callable or None")
        ctx.replay_x = not owner.save_dispatched_x and ctx.rebuild_dispatch is None
        if capture is not None:
            capture.claim()
        ctx.shared_backward = owner.shared_backward if shared_weights else None
        shared = []
        if shared_weights:
            gate_up = x.new_empty((2, x.shape[0], shared_weights[1].shape[-1]))
            shared = [x, *shared_weights, gate_up]
        result = plan.forward(
            out,
            x,
            ids,
            p,
            w1,
            w2,
            config.max_recv,
            config.limit,
            config.save_type,
            capture is not None,
            owner.save_dispatched_x,
            *([shared] if shared else []),
        )
        if capture is not None:
            capture.forward = result.timer
        saved = result.saved_state
        saved.gmm1_save_type = config.save_type
        ctx.owner, ctx.plan, ctx.config = owner, plan, config
        if shared and not owner.save_shared_gate_up:
            shared[-1] = None
        # The shared branch already retains this microbatch's local source X.
        replay_x = x if ctx.replay_x and not shared else None
        ctx.save_for_backward(p, w1, w2, result.counts, saved, result.dispatch_output, replay_x, *shared)
        ctx.mark_dirty(out)
        ctx.mark_non_differentiable(result.counts)
        return result.y, result.counts

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None):
        p, w1, w2, counts, saved, dispatched, replay_x, *shared = ctx.saved_tensors
        b, config, capture = ctx.owner, ctx.config, ctx.capture
        runtime = b._runtime
        with b._lock:
            runtime.ensure_alive()
            caller = runtime.use_caller_stream()
            if capture is not None:
                capture.begin_backward()
            contiguous_dy = dy.contiguous()
            if contiguous_dy is not dy:
                dy.record_stream(caller)
            shared_grads = ()
            destinations = ctx.destinations
            options = {"fp32_weight_grad": ctx.grad_dtype == torch.float32, "weight_grad_out": destinations[:2]}
            finish = None
            if shared:
                x, sw1, sw2, gate_up = shared
                if ctx.shared_backward is not None:
                    finish = ctx.shared_backward(x, sw1, sw2, gate_up, contiguous_dy, config.limit)
                else:
                    recompute = gate_up is None
                    if recompute:
                        shared[-1] = x.new_empty((2, x.shape[0], sw2.shape[-1]))
                    shared_grads = destinations[2:] if len(destinations) == 4 else (
                        torch.empty_like(sw1, dtype=ctx.grad_dtype), torch.empty_like(sw2, dtype=ctx.grad_dtype)
                    )
                    options.update(shared=[*shared, *shared_grads], recompute_shared=recompute)
            if ctx.replay_x:
                dispatched = shared[0] if shared else replay_x
                options["source_replay"] = True
            elif dispatched is None:
                dispatched = ctx.rebuild_dispatch()
            result = ctx.plan.backward(
                contiguous_dy,
                p,
                w1,
                w2,
                counts,
                saved,
                dispatched,
                config.max_recv,
                config.limit,
                config.save_type,
                capture is not None,
                **options,
            )
            if destinations:
                torch.autograd.graph.increment_version(destinations)
            if capture is not None:
                capture.backward = result.timer
            dx = result.dx
            if finish is not None:
                shared_dx, *shared_grads = finish()
                dx = (dx.float() + shared_dx.float()).to(dx.dtype)
        return None, None, None, dx, None, result.dtopk_weights, result.dw1, result.dw2, None, None, None, *shared_grads
