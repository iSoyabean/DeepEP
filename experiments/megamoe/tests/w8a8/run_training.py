# Copyright (c) 2026, Lu Lu

"""Run W8A8 training precision, timing and optional Timer capture with torchrun."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for field, default in (
        ("seq", 4096),
        ("hidden", 7168),
        ("ffn", 3072),
        ("topk", 6),
        ("expert-per-rank", 4),
        ("seed", 20260825),
        ("warmup", 5),
        ("loops", 20),
    ):
        parser.add_argument("--" + field, type=int, default=default)
    parser.add_argument("--routing-mode", choices=("balanced", "random", "imbalanced", "rank-balanced-random", "rank-balanced-empty", "rank-balanced-tails"), default="balanced")
    parser.add_argument("--flexbal", action="store_true")
    parser.add_argument("--check-rank-admission", action="store_true",
                        help="Reject one invalid rank before running the valid microbatches")
    parser.add_argument("--check-backward-admission", action="store_true",
                        help="Reject a different backward order on rank 3 and check that a retry is bitwise exact")
    parser.add_argument("--flexbal-fixed-owner", action="store_true")
    parser.add_argument("--flexbal-owner-push", action="store_true", help="Use the experimental forward MX replica owner push")
    parser.add_argument("--flexbal-proportional", action="store_true")
    parser.add_argument("--fuse-shared-and-redispatch", action="store_true")
    parser.add_argument("--routes", type=Path, help="Replay logical [rank,token,topk] NPY or [microbatch,rank,token,topk] NPZ routes")
    parser.add_argument("--compare-fixed-dw", action="store_true", help="Compare each home gradient to the unsplit W8A8 reference")
    parser.add_argument("--route-key", choices=("balanced", "skew"), default="skew")
    parser.add_argument(
        "--weight-quant",
        choices=("2d", "1d"),
        default="2d",
        help="MXFP8 weight scale per 32x32 block (2d) or per 32 values along K (1d)",
    )
    parser.add_argument("--routed-master-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--weight-grad-dtype", choices=("bf16", "fp32"),
                        help="Native weight gradient dtype (defaults to fp32)")
    parser.add_argument("--weight-grad-out", action="store_true", help="Write into a reusable framework gradient slab")
    parser.add_argument("--data-profile", choices=("random", "normal", "equal_weights"), default="random")
    parser.add_argument("--routed-scaling-factor", type=float, default=1.0)
    parser.add_argument("--save-gmm1-output", choices=("mxfp8", "none"), default="mxfp8")
    parser.add_argument("--save-dispatched-x", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dispatch-bf16", action="store_true", help="Derive both MXFP8 directions directly from BF16")
    for stage in (
        "forward-dispatch",
        "forward-combine",
        "backward-redispatch",
        "backward-dispatch",
        "backward-combine",
    ):
        parser.add_argument("--" + stage, choices=("mte", "udma"))
    parser.add_argument(
        "--backward-dispatch-qp-weights",
        type=lambda value: value if value == "auto" else tuple(map(int, value.split(","))),
        help="auto from this rank's SHMEM route log, or comma-separated weights in physical QP order",
    )
    parser.add_argument("--shared-expert", choices=("off", "fused", "separate"), default="off")
    parser.add_argument("--shared-precision", choices=("mxfp8", "bf16"), default="mxfp8")
    parser.add_argument("--shared-backward", choices=("fused", "framework"), default="framework")
    parser.add_argument(
        "--shared-activation",
        choices=("swiglu", "fsdpturbo-clipped"),
        default="swiglu",
        help="Shared small-op reference for the model's use_fused_clipped_swiglu setting",
    )
    parser.add_argument("--save-shared-gate-up", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--framework-rebuild",
        action="store_true",
        help="Rebuild X and p in the selected wire format with the framework callback",
    )
    parser.add_argument("--swiglu-limit", type=float, default=0.0)
    parser.add_argument("--max-recv-tokens", type=int)
    parser.add_argument("--topk-weight-dtype", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--topk-weight-values", choices=("bf16-rounded", "full"))
    parser.add_argument("--skip", choices=("precision", "performance"))
    parser.add_argument(
        "--kernel-benchmark", choices=("host", "device"),
        help="Measure individual training kernels after host rendezvous; device adds a barrier on the launch stream",
    )
    parser.add_argument("--timer", action="store_true")
    parser.add_argument("--reverse-check", action="store_true", help="Bitwise-check three distinct microbatches in reverse backward order")
    parser.add_argument(
        "--microbatches",
        type=int,
        default=0,
        help="Grouped performance run with prepared weights: N forwards, then N backwards in reverse",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.fuse_shared_and_redispatch:
        if args.framework_rebuild or args.shared_expert == "separate":
            parser.error("Full fusion requires native shared and native redispatch")
        args.shared_expert, args.shared_backward, args.save_dispatched_x = "fused", "fused", False
    if args.kernel_benchmark and args.microbatches:
        parser.error("--kernel-benchmark uses one independent forward/backward pair")
    if args.timer and not args.microbatches and not args.kernel_benchmark:
        args.microbatches = 3
    if args.reverse_check and args.skip == "precision":
        parser.error("--reverse-check requires precision validation")
    if args.microbatches < 0:
        parser.error("--microbatches must be nonnegative")
    if args.framework_rebuild and args.save_dispatched_x:
        parser.error("--framework-rebuild requires --no-save-dispatched-x")
    if args.topk_weight_values is None:
        args.topk_weight_values = "bf16-rounded" if args.topk_weight_dtype == "bf16" else "full"
    if args.topk_weight_dtype == "bf16" and args.topk_weight_values != "bf16-rounded":
        parser.error("BF16 TopK weights require bf16-rounded values")
    if min(args.loops, args.seq, args.topk, args.expert_per_rank) < 1 or args.warmup < 0:
        parser.error("Shape and sample counts must be positive; warmup may be zero")
    return args


def kernel_samples(step, warmup, loops, path, microbatches=1):
    import torch
    import torch.distributed as dist
    from torch_npu import profiler

    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]) as prof:
        dist.barrier()
        for _ in range(warmup + loops):
            step()
            torch.npu.synchronize()
    prof.export_chrome_trace(str(path))
    data = json.loads(path.read_bytes())
    events = data if isinstance(data, list) else data["traceEvents"]
    samples = {}
    for scope, name in (("forward", "mega_moe_w8a8_training_forward"), ("backward", "mega_moe_w8a8_backward")):
        launches = [
            ev
            for ev in events
            if ev.get("ph") == "X"
            and name in ev.get("name", "")
            and ev.get("args", {}).get("Task Type", "").startswith("KERNEL")
        ]
        if len(launches) != (warmup + loops) * microbatches:
            raise ValueError(f"{path}: unexpected number of {name} launches: {len(launches)}")
        ordered = sorted(launches, key=lambda ev: float(ev["ts"]))
        durations = [float(ev["dur"]) / 1000 for ev in ordered[warmup * microbatches :]]
        if scope == "backward" and microbatches > 1:
            durations = [
                t for i in range(0, len(durations), microbatches) for t in reversed(durations[i : i + microbatches])
            ]
        samples[scope] = durations
    samples["complete"] = [a + b for a, b in zip(samples["forward"], samples["backward"], strict=True)]
    return samples


def regression_routes(inputs, args, world):
    """Random expert counts with a provable per-rank receive bound.

    One selected expert per rank preserves EP8/TopK8 and the frozen32768-row
    receive allocation while exercising expert skew, empty experts and tails.
    """
    import torch
    if args.topk != world or args.expert_per_rank != 8:
        raise ValueError("Rank-balanced regression routes require TopK=EP and8 local experts")
    rows = world * args.seq
    generator = torch.Generator().manual_seed(args.seed + 81273)
    local = torch.randint(8, (rows, world), generator=generator)
    if args.routing_mode == 'rank-balanced-empty':
        local.remainder_(7)
    elif args.routing_mode == 'rank-balanced-tails':
        counts = [0, 1, 31, 32, 63, 64, 127, rows - 318]
        if counts[-1] < 0: raise ValueError('Tail routing requires at least318 global tokens')
        values = torch.repeat_interleave(torch.arange(8), torch.tensor(counts))
        for peer in range(world): local[:, peer] = values[torch.randperm(rows, generator=generator)]
    ids = local + torch.arange(world)[None, :] * args.expert_per_rank
    order = torch.rand((rows, world), generator=generator).argsort(1)
    ids = ids.gather(1, order).to(torch.int32)
    counts = torch.bincount(ids.long().flatten(), minlength=world * args.expert_per_rank)
    received = counts.reshape(world, args.expert_per_rank).sum(1)
    if args.max_recv_tokens is not None and int(received.max()) > args.max_recv_tokens:
        raise ValueError('Regression routes exceed the declared receive allocation')
    inputs['ids'] = ids
    inputs['all_counts'] = counts
    inputs['source_to_destination_rows'] = torch.stack([
        torch.bincount(part.long().flatten() // args.expert_per_rank, minlength=world)
        for part in ids.split(args.seq)
    ])
    return inputs


def main():
    args = arguments()
    # Run the public wheel with the same CPU input snapshots and route combine as the BF16 device suite.
    test_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(test_dir.parents[2]))
    sys.path.insert(0, str(test_dir / "bf16"))
    import torch
    import torch.distributed as dist
    from deep_ep_experimental.megamoe import SymmBuffer, fp8_fp4_mega_moe, prepare_w8a8_weights
    from experiments.megamoe.tests.bf16.test_mega_moe import make_inputs
    from experiments.megamoe.tests.bf16.accuracy import combine_baseline
    from experiments.megamoe.tests.bf16.npu_baseline import run_shared_bf16_reference
    from experiments.megamoe.tests.bf16.perf_compare import event_stats
    from experiments.megamoe.tests.w8a8.dispatch_rebuild import digest, make_rebuilder
    from experiments.megamoe.tests.w8a8.training_reference import SharedMXLinear, run_reference
    from experiments.megamoe.tests.w8a8.grouped_timing import BranchTimers, aligned_native_launches, grouped_samples
    from experiments.megamoe.tests.w8a8.block_weights import BlockWeights, block_quant

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    report_group = dist.new_group(backend="gloo")
    rank, world = group.rank(), group.size()
    args.output.mkdir(exist_ok=True, parents=True)
    args.inference = False
    precision = args.skip != "precision"
    branch = BranchTimers()
    op = None
    weight_hooks = ExitStack()
    try:
        regression_routing = args.routing_mode.startswith('rank-balanced-')
        routing_mode = args.routing_mode
        if regression_routing: args.routing_mode = 'balanced'
        inputs = make_inputs(args, rank, world, global_tokens=precision)
        args.routing_mode = routing_mode
        if regression_routing:
            if not precision: raise ValueError('Rank-balanced regression requires precision mode')
            regression_routes(inputs, args, world)
        selection = slice(rank * args.seq, (rank + 1) * args.seq) if precision else slice(None)
        x, ids, p, dy = (inputs[name][selection].npu() for name in ("x", "ids", "p", "dy"))
        master_dtype = torch.float32 if args.routed_master_dtype == "fp32" else torch.bfloat16
        w1, w2 = (inputs[name].to(device=x.device, dtype=master_dtype) for name in ("w1", "w2"))
        route_batches = None
        if args.routes:
            import numpy as np

            replay = np.load(args.routes, allow_pickle=False)
            if isinstance(replay, np.lib.npyio.NpzFile):
                with replay:
                    route_batches = torch.from_numpy(replay[args.route_key])
            else:
                route_batches = torch.from_numpy(replay)
                if route_batches.ndim == 3:
                    route_batches = route_batches.unsqueeze(0).expand(max(1, args.microbatches), -1, -1, -1)
            shape = (world, args.seq, args.topk)
            if tuple(route_batches.shape[1:]) != shape or args.microbatches > len(route_batches):
                raise ValueError(f"Route archive must cover the microbatches with shape {shape}")
            if route_batches.dtype != torch.int32:
                raise ValueError("Replay routes must be int32")
            local_routes = tuple(batch[rank].to(x.device) for batch in route_batches)
            ids = local_routes[0]
            if precision:
                inputs["ids"] = route_batches[0].flatten(0, 1)
        shared_weights = ()
        if args.shared_expert != "off":
            g = torch.Generator().manual_seed(args.seed + 758)
            shared_weights = tuple(
                (torch.randn(shape, generator=g) / (shape[-1] ** 0.5)).bfloat16().npu()
                for shape in ((1, 2 * args.ffn, args.hidden), (1, args.hidden, args.ffn))
            )
        leaves = (x, p, w1, w2, *shared_weights)
        for tensor in leaves:
            tensor.requires_grad_()
        shared_blocks = reference_weight_quant = None
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        prepared_weights = prepare_w8a8_weights(w1, w2, weight_quant=args.weight_quant)
        if args.weight_quant == "2d":
            if shared_weights and args.shared_precision == "mxfp8":
                shared_blocks = BlockWeights()
                with torch.no_grad():
                    shared_blocks.prepare(shared_weights[0], shared_gate_up=True)
                    shared_blocks.prepare(shared_weights[1])
                shared_blocks.install(weight_hooks)

            # Independently quantize the original BF16 view, including W.T, for the oracle.
            def reference_weight_quant(weight):
                return block_quant(weight)[:2]

        end.record()
        end.synchronize()
        prepare_ms = start.elapsed_time(end)

        external_forward = args.shared_expert == "separate" and args.shared_backward == "fused"
        operator_shared = args.shared_expert == "fused" or external_forward
        op = SymmBuffer(
            group,
            world * args.expert_per_rank,
            args.seq,
            args.topk,
            args.hidden,
            args.ffn,
            mma_type="fp8xfp8",
            ranks_per_node=int(os.environ.get("LOCAL_WORLD_SIZE", "8")),
            need_grad=True,
            num_shared_experts=int(operator_shared),
            shared_precision=args.shared_precision,
            save_shared_gate_up=args.save_shared_gate_up,
            max_recv_tokens=args.max_recv_tokens,
            gmm1_save_type=args.save_gmm1_output,
            save_dispatched_x=args.save_dispatched_x,
            dispatch_bf16=args.dispatch_bf16,
            flexbal=args.flexbal,
            flexbal_proportional=args.flexbal_proportional,
            flexbal_fixed_owner=args.flexbal_fixed_owner,
            flexbal_owner_push=args.flexbal_owner_push,
            fuse_shared_and_redispatch=args.fuse_shared_and_redispatch,
            forward_dispatch=args.forward_dispatch,
            forward_combine=args.forward_combine,
            backward_redispatch=args.backward_redispatch,
            backward_dispatch=args.backward_dispatch,
            backward_combine=args.backward_combine,
            backward_dispatch_qp_weights=args.backward_dispatch_qp_weights,
        )
        op.x, op.topk_idx, op.topk_weights = x, ids, p
        if args.framework_rebuild:
            replay_stream = torch.npu.Stream()
            if not args.flexbal:
                rebuilders = [
                    make_rebuilder(group, x, routing, p, args.expert_per_rank, dispatch_bf16=args.dispatch_bf16)[0]
                    for routing in (local_routes if route_batches is not None else (ids,))
                ]

        def activate(gate, up):
            import torch_npu

            if args.shared_activation == "fsdpturbo-clipped" and args.swiglu_limit > 0:
                from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu

                return clipped_swiglu(torch.cat((gate, up), dim=-1), args.swiglu_limit)
            if args.swiglu_limit > 0:
                gate = gate.clamp(max=args.swiglu_limit)
                up = up.clamp(-args.swiglu_limit, args.swiglu_limit)
            return torch_npu.npu_swiglu(torch.cat((gate, up), dim=-1), dim=-1)

        shared_stream = torch.npu.Stream() if shared_weights else None
        if external_forward:
            from deep_ep_experimental.megamoe._w8a8 import enqueue_shared_forward

            if args.shared_precision != "mxfp8":
                raise ValueError("Independent shared forward uses MXFP8")

            def framework_forward(xx, a, b, save):
                with branch.on_stream("framework_shared_forward", shared_stream):
                    return enqueue_shared_forward(shared_stream, activate, xx, a, b, save)

            op.shared_forward = framework_forward
        if args.shared_expert == "fused" and args.shared_backward == "framework":
            from deep_ep_experimental.megamoe._w8a8 import enqueue_shared_backward

            if args.shared_precision != "mxfp8":
                raise ValueError("Use --shared-backward fused for the BF16 shared baseline")

            def framework_backward(xx, a, b, z, grad, limit):
                with branch.on_stream("framework_shared_backward", shared_stream):
                    return enqueue_shared_backward(shared_stream, activate, xx, a, b, z, grad)

            op.shared_backward = framework_backward
        op.prepare(args.seq)

        grad_mode = args.weight_grad_dtype or ("bf16" if args.flexbal else "fp32")
        grad_dtype = torch.float32 if grad_mode == "fp32" else torch.bfloat16
        grad_destinations = ()
        weight_options = {"weight_grad_dtype": grad_dtype}
        if args.weight_grad_out:
            fused_shared = operator_shared and args.shared_backward == "fused"
            weights = (w1, w2, *shared_weights) if fused_shared else (w1, w2)
            slab = torch.empty(sum(w.numel() for w in weights), dtype=grad_dtype, device=x.device)
            grad_destinations = tuple(
                dest.view(w.shape) for dest, w in zip(slab.split([w.numel() for w in weights]), weights, strict=True)
            )
            weight_options["weight_grad_out"] = grad_destinations

        def get_gradients(output, params, grad):
            if not grad_destinations:
                return torch.autograd.grad(output, params, grad)
            skip = 2 + len(grad_destinations)
            dx, dp, *remaining = torch.autograd.grad(output, (*params[:2], *params[skip:]), grad)
            return dx, dp, *grad_destinations, *remaining

        def local_mlp(local_x, local_w1, local_w2, *, reference=False):
            import torch.nn.functional as F

            gate_weight, up_weight = local_w1[0].chunk(2)
            if args.shared_precision == "mxfp8":
                quant = reference_weight_quant if reference else (shared_blocks.get if shared_blocks else None)

                def project(x, w):
                    return SharedMXLinear.apply(x, w, quant)
            else:
                project = F.linear
            activation = activate(project(local_x, gate_weight).float(), project(local_x, up_weight).float())
            return project(activation.bfloat16(), local_w2[0])

        class SharedBackwardOrder(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, routed, caller, shared_stream):
                ctx.caller, ctx.shared_stream = caller, shared_stream
                return x.view_as(x)

            @staticmethod
            def backward(ctx, grad):
                ctx.caller.wait_stream(ctx.shared_stream)
                return grad, None, None, None

        def forward(with_counts=False, microbatch=0):
            if route_batches is not None:
                op.topk_idx = local_routes[microbatch]
            y = torch.empty_like(x)
            counts = torch.zeros(args.expert_per_rank, dtype=torch.int32, device=x.device) if with_counts else None
            if args.framework_rebuild:
                rebuilt = completion = None
                rebuild = None if args.flexbal else rebuilders[microbatch if route_batches is not None else 0]

                def prefetch(grad=None):
                    nonlocal rebuilt, completion
                    if rebuilt is None:
                        replay_stream.wait_stream(torch.npu.current_stream())
                        with torch.npu.stream(replay_stream), branch.on_stream("redispatch", replay_stream):
                            rebuilt = rebuild()
                            completion = replay_stream.record_event()
                    return grad

                def consume():
                    prefetch()
                    caller = torch.npu.current_stream()
                    caller.wait_event(completion)
                    for tensor in rebuilt:
                        tensor.record_stream(caller)
                    return rebuilt

                if args.flexbal:
                    def factory(physical_ids, slots):
                        nonlocal rebuild
                        rebuild, _ = make_rebuilder(group, x, physical_ids, p, slots, dispatch_bf16=args.dispatch_bf16)
                        return consume

                    op.dispatch_rebuilder_factory = factory
                else:
                    op.dispatch_rebuilder = consume
            if shared_weights and not operator_shared:
                caller = torch.npu.current_stream()
                shared_stream.wait_stream(caller)
            fp8_fp4_mega_moe(
                y,
                w1,
                w2,
                op,
                *(shared_weights if operator_shared else ()),
                cumulative_local_expert_recv_stats=counts,
                activation_clamp=args.swiglu_limit,
                prepared_weights=prepared_weights,
                **weight_options,
            )
            if shared_weights and not operator_shared:
                with torch.npu.stream(shared_stream), branch.on_stream("framework_shared_forward", shared_stream):
                    # The framework accumulates the two shared input gradients before the routed residual.
                    shared_x = SharedBackwardOrder.apply(x, y, caller, shared_stream)
                    sw = tuple(w.view_as(w) for w in shared_weights) if args.microbatches else shared_weights
                    if args.save_shared_gate_up:
                        sy = local_mlp(shared_x, *sw)
                    else:
                        from torch.utils.checkpoint import checkpoint

                        sy = checkpoint(local_mlp, shared_x, *sw, use_reentrant=False)
                    if args.microbatches:
                        branch.watch_shared_backward(sy, (shared_x, *sw), shared_stream)
                caller.wait_stream(shared_stream)
                sy.record_stream(caller)
                y = (y.float() + sy.float()).bfloat16()
            if args.framework_rebuild:
                y.register_hook(prefetch)
                op.dispatch_rebuilder = op.dispatch_rebuilder_factory = None
            return y, counts

        names = ("y", "dx", "dtopk_weights", "dw1", "dw2") + (("shared_dw1", "shared_dw2") if shared_weights else ())

        def step(with_counts=False):
            y, counts = forward(with_counts)
            result = dict(zip(names, (y, *get_gradients(y, leaves, dy)), strict=True))
            if with_counts:
                result["counts"] = counts
            return result

        report = {
            "rank": rank,
            "symmetric_window_bytes": op._runtime.native.capacity,
            "udma_stages": op._udma_stages,
        }
        if args.check_rank_admission:
            if not args.flexbal:
                raise ValueError("--check-rank-admission requires --flexbal")
            # Poison exactly one rank. All ranks must return the same error and
            # leave visible state intact before the following valid microbatch.
            seq = op._sequence
            op.topk_idx = ids.clone()
            if rank == 3:
                op.topk_idx[0, 0] = -1
            with torch.no_grad():
                sentinel = torch.full_like(x, 3)
                stats = torch.zeros(args.expert_per_rank, dtype=torch.int32, device=x.device)
                try:
                    fp8_fp4_mega_moe(sentinel, w1, w2, op, *shared_weights,
                                     cumulative_local_expert_recv_stats=stats,
                                     activation_clamp=args.swiglu_limit, prepared_weights=prepared_weights)
                except ValueError as exc:
                    assert "rank=3" in str(exc) and "logical expert ID out of range" in str(exc), str(exc)
                    report["admission_error"] = str(exc)
                else:
                    raise AssertionError("An invalid distributed route was accepted")
                assert op._sequence == seq and bool(sentinel.eq(3).all()) and not bool(stats.any())
            op.topk_idx = ids
        if args.check_backward_admission:
            if not args.flexbal or not args.fuse_shared_and_redispatch or args.microbatches < 2:
                raise ValueError("The backward admission check requires fused FlexBal with two or more microbatches")
            expected = {name: digest(value) for name, value in step(with_counts=True).items()}
            first, _ = forward(microbatch=0)
            second, _ = forward(microbatch=1)
            epoch = op._gradient_epoch
            try:
                get_gradients(second if rank == 3 else first, leaves, dy)
            except ValueError as exc:
                assert "rank=3" in str(exc) and "microbatch order" in str(exc), str(exc)
                report["backward_admission_error"] = str(exc)
            else:
                raise AssertionError("A mismatched backward order was accepted")
            assert op._gradient_epoch == epoch
            del first, second
            actual = {name: digest(value) for name, value in step(with_counts=True).items()}
            assert actual == expected
            report["backward_admission_retry_bitwise"] = len(actual)
        if regression_routing:
            report['regression_expert_counts'] = inputs['all_counts'].reshape(world, args.expert_per_rank)[rank].tolist()
            report['regression_receive_bound'] = world * args.seq
        report["weight_quant_ms"] = {"prepare_both_directions": [prepare_ms]}

        def comparable(name, value, expected):
            # The reference wgrad GEMM writes BF16. Preserve the raw dW hash for FP32 A/B.
            if "dw" in name and value.dtype == torch.float32 and expected.dtype == torch.bfloat16:
                return value.to(expected.dtype)
            return value

        def matches(name, value, expected, raw_hash=None):
            converted = comparable(name, value, expected)
            return converted.dtype == expected.dtype and converted.shape == expected.shape and (
                (raw_hash if raw_hash is not None and converted is value else digest(converted)) == digest(expected)
            )

        def check_microbatch(values, placement, check):
            ref_inputs, expert_start = inputs, rank * args.expert_per_rank
            if placement:
                import numpy as np

                snapshot = placement.snapshot
                observed = placement.physical_counts.detach().cpu().numpy()
                np.testing.assert_array_equal(observed, snapshot.execution_counts[rank, :len(observed)])
                check["physical_slot_counts"] = observed.tolist()
                check["flexbal_receive_counts"] = snapshot.receive_counts.tolist()
                check["replica_copies"] = snapshot.copies.tolist()
                check["plan_digest"] = snapshot.digest
                check["identity_execution"] = placement.is_identity
            if placement and not placement.is_identity:
                from experiments.megamoe.tests.w8a8.flexbal_reference import physical_inputs, owner_gradients

                ref_inputs = physical_inputs(inputs, placement.snapshot, rank, report_group)
                expert_start = rank * placement.snapshot.physical_slots
            partial = run_reference(
                ref_inputs,
                x.device,
                expert_start,
                args.save_gmm1_output,
                args.swiglu_limit,
                x_wire="bf16" if args.dispatch_bf16 else "mxfp8",
                weight_quant=reference_weight_quant,
            )
            if placement and not placement.is_identity:
                owner_gradients(partial, placement.snapshot, rank, report_group)
                import numpy as np
                np.testing.assert_array_equal(ref_inputs["ids"].reshape(world, args.seq, args.topk)[rank].numpy(),
                                              placement.physical_ids.cpu().numpy())
            reference = combine_baseline(partial, args, rank, world, x.device, group=report_group)
            reference["counts"] = partial["counts"].int()
            if shared_weights:
                if operator_shared and args.shared_precision == "bf16":
                    sy, sdx, sdw1, sdw2 = run_shared_bf16_reference(x, *shared_weights, dy, activate)
                else:
                    sy = local_mlp(x, *shared_weights, reference=True)
                    sdx, sdw1, sdw2 = torch.autograd.grad(sy, (x, *shared_weights), dy)
                reference["y"] = (reference["y"].float() + sy.detach().cpu().float()).bfloat16()
                reference["dx"] = (reference["dx"].float() + sdx.cpu().float()).bfloat16()
                reference["shared_dw1"], reference["shared_dw2"] = sdw1.cpu(), sdw2.cpu()
                del sy, sdx, sdw1, sdw2
            del ref_inputs
            check["output_sha256"] = {name: digest(value) for name, value in values.items()}
            check["weight_grad_dtypes"] = {name: str(value.dtype) for name, value in values.items() if "dw" in name}
            check["bitwise_equal"] = {
                name: matches(name, value, reference[name], check["output_sha256"][name])
                for name, value in values.items()
            }
            for name, same in check["bitwise_equal"].items():
                if same:
                    continue
                actual = comparable(name, values[name], reference[name]).detach().contiguous().cpu()
                expected = reference[name].detach().contiguous().cpu()
                if actual.dtype != expected.dtype or actual.shape != expected.shape:
                    check.setdefault("mismatch", {})[name] = {
                        "actual": str((actual.shape, actual.dtype)),
                        "expected": str((expected.shape, expected.dtype)),
                    }
                    continue
                width = actual.element_size()
                a, b = actual.view(torch.uint8).reshape(-1, width), expected.view(torch.uint8).reshape(-1, width)
                count, first, max_error, difference_sq, reference_sq = 0, None, 0.0, 0.0, 0.0
                for start in range(0, len(a), 1 << 20):
                    end = start + (1 << 20)
                    different = (a[start:end] != b[start:end]).any(dim=1)
                    n = int(different.sum())
                    if n and first is None:
                        first = start + int(different.nonzero()[0].item())
                    count += n
                    target = expected.flatten()[start:end].float()
                    error = actual.flatten()[start:end].float() - target
                    max_error = max(max_error, error.abs().max().item())
                    difference_sq += error.square().sum(dtype=torch.float64).item()
                    reference_sq += target.square().sum(dtype=torch.float64).item()
                check.setdefault("mismatch", {})[name] = {
                    "elements": count,
                    "max_abs": max_error,
                    "relative_l2": (difference_sq / max(reference_sq, 1e-30)) ** 0.5,
                    "first_flat_index": first,
                    "actual": actual.flatten()[first].item(),
                    "expected": expected.flatten()[first].item(),
                }
            del reference, partial
            if args.compare_fixed_dw and placement and not placement.is_identity:
                from experiments.megamoe.tests.w8a8.flexbal_reference import compare_home_gradients

                fixed = run_reference(inputs, x.device, rank * args.expert_per_rank, args.save_gmm1_output,
                                      args.swiglu_limit, x_wire="bf16" if args.dispatch_bf16 else "mxfp8", weight_quant=reference_weight_quant)
                check["fixed_owner_dw"] = compare_home_gradients(values, fixed, rank * args.expert_per_rank)
                del fixed

        if precision:
            n_batches = len(route_batches) if route_batches is not None else 1
            original = inputs, x, p, dy, leaves
            if args.reverse_check:
                n_batches = max(3, n_batches)
            pending = []
            for mb in range(n_batches):
                batch = mb % len(route_batches) if route_batches is not None else 0
                inputs = dict(original[0])
                if args.reverse_check and mb:
                    cpu = original[0]
                    inputs["x"] = -cpu["x"] if mb == 1 else (cpu["x"].roll(17, 0).float() * 32).bfloat16()
                    inputs["p"] = cpu["p"].flip(1) if mb == 1 else cpu["p"].roll(1, 1)
                    inputs["dy"] = -cpu["dy"] if mb == 1 else cpu["dy"].roll(5, 0)
                    x, p, dy = (inputs[name][selection].npu().detach() for name in ("x", "p", "dy"))
                    x.requires_grad_()
                    p.requires_grad_()
                    leaves = (x, p, w1, w2, *shared_weights)
                    op.x, op.topk_weights = x, p
                if route_batches is not None:
                    inputs["ids"] = route_batches[batch].flatten(0, 1)
                y, counts = forward(with_counts=True, microbatch=batch)
                pending.append((y, counts, op.last_plan if args.flexbal else None, inputs, x, p, dy, leaves))
            checks = [{} for _ in pending]
            for mb in reversed(range(n_batches)):
                y, counts, placement, inputs, x, p, dy, leaves = pending.pop()
                gradients = get_gradients(y, leaves, dy)
                actual = dict(zip(names, (y, *gradients), strict=True), counts=counts)
                check_microbatch(actual, placement, checks[mb])
                del y, counts, gradients, actual
            inputs, x, p, dy, leaves = original
            op.x, op.topk_weights = x, p
            if args.reverse_check:
                report["reverse_microbatches"] = checks
                report["reverse_microbatches_passed"] = all(all(v["bitwise_equal"].values()) for v in checks)
            report.update(checks[0])
            if n_batches > 1:
                report["microbatch_checks"] = checks
                report["bitwise_equal"] = {key: all(check["bitwise_equal"][key] for check in checks)
                                           for key in checks[0]["bitwise_equal"]}
        del inputs
        if args.kernel_benchmark:
            from experiments.megamoe.tests.training_kernel_benchmark import device_entry, finish_previous, profile_calls

            def bench_forward():
                return forward()[0]

            def bench_backward(y):
                return get_gradients(y, leaves, dy)

            if args.skip != "performance":
                names = {"forward": "mega_moe_w8a8_training_forward", "backward": "mega_moe_w8a8_backward"}
                report["kernel_ms"] = profile_calls(
                    bench_forward, bench_backward, names, args, args.output / f"rank_{rank}_profiler.json", report_group
                )
                report["kernel_alignment"] = args.kernel_benchmark
            if args.timer:
                from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture

                def snapshot():
                    finish_previous(report_group)
                    y, counts = forward(with_counts=True)
                    finish_previous(report_group)
                    return tuple(digest(t) for t in (y, counts, *bench_backward(y)))

                if args.kernel_benchmark == "device":
                    with device_entry("host"):
                        host_result = snapshot()
                with device_entry(args.kernel_benchmark):
                    plain = snapshot()
                    if args.kernel_benchmark == "device":
                        report["entry_exact"] = plain == host_result
                    with TimerCapture(op) as capture:
                        timed = snapshot()
                capture.export(args.output / "timer")
                report["timer_exact"] = plain == timed
        elif args.microbatches and (args.skip != "performance" or args.timer):
            grouped_samples(
                args,
                report,
                forward,
                lambda y: get_gradients(y, leaves, dy),
                shared_weights,
                branch,
                report_group,
                kernel_samples,
                op,
            )
        elif args.skip != "performance":
            for _ in range(args.warmup):
                step()
                torch.npu.synchronize()
            dist.barrier()
            torch.npu.reset_peak_memory_stats()
            samples = {scope: [] for scope in ("forward", "backward", "complete")}
            for _ in range(args.loops):
                start, mid, end = (torch.npu.Event(enable_timing=True) for _ in range(3))
                start.record()
                y, _ = forward()
                mid.record()
                get_gradients(y, leaves, dy)
                end.record()
                end.synchronize()
                for scope, a, b in (("forward", start, mid), ("backward", mid, end), ("complete", start, end)):
                    samples[scope].append(a.elapsed_time(b))
            stats = torch.npu.memory_stats()
            report["peak_bytes"] = {
                k: stats[k] for k in ("allocated_bytes.all.peak", "active_bytes.all.peak", "reserved_bytes.all.peak")
            }
            report["event_ms"] = samples
            with aligned_native_launches(op, report_group):
                report["kernel_ms"] = kernel_samples(
                    step, args.warmup, args.loops, args.output / f"rank_{rank}_profiler.json"
                )
            report["kernel_alignment"] = "native_launch_after_rank_barrier"
        reports = [None] * world
        dist.all_gather_object(reports, report, group=report_group)
        passed = all(
            all(r.get("bitwise_equal", {}).values())
            and r.get("timer_exact", True)
            and r.get("entry_exact", True)
            and r.get("reverse_microbatches_passed", True)
            for r in reports
        )
        if rank == 0:
            if args.timer and world == 8:
                from experiments.megamoe.tests.w8a8.merge_rank_traces import export
                export(args.output / "timer", expect_planner=args.flexbal)
            summary = {}
            for kind in ("event_ms", "wall_ms", "kernel_ms", "weight_quant_ms"):
                if kind in report:
                    summary[kind] = {
                        scope: event_stats([max(v) for v in zip(*(r[kind][scope] for r in reports), strict=True)])
                        for scope in report[kind]
                    }
            if "peak_bytes" in report:
                summary["peak_bytes"] = {k: max(r["peak_bytes"][k] for r in reports) for k in report["peak_bytes"]}
            output = dict(passed=passed, ep=world, config=vars(args), rank_max_rounds=summary, ranks=reports)
            (args.output / "report.json").write_text(json.dumps(output, default=str, indent=2) + "\n")
            print(
                json.dumps(
                    dict(
                        passed=passed,
                        rank_max_p50_ms={
                            key: {scope: st["median"] for scope, st in scopes.items()}
                            for key, scopes in summary.items()
                            if key.endswith("_ms")
                        },
                    )
                ),
                flush=True,
            )
        if not passed:
            raise AssertionError(f"W8A8 validation failed: see {args.output / 'report.json'}")
    finally:
        weight_hooks.close()
        if op is not None:
            op.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
