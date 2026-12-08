# Copyright (c) 2026, Lu Lu
"""Paced per-layer benchmark with fixed weights and independent microbatch contexts."""

from collections import defaultdict
from contextlib import contextmanager, ExitStack
from time import perf_counter_ns, sleep
from unittest.mock import patch

import torch
import torch.distributed as dist


def stamp(stream=None):
    event = torch.npu.Event(enable_timing=True)
    event.record(stream or torch.npu.current_stream())
    return event


def record_group_samples(samples, forward, backward):
    """Store all scopes in forward microbatch order, including nested backward events."""
    samples["forward"].extend(forward)
    for name, durations in backward.items():
        samples[name].extend(reversed(durations))
    samples["complete"].extend(
        fwd + bwd for fwd, bwd in zip(forward, reversed(backward["backward"]), strict=True)
    )


class BranchTimers:
    def __init__(self):
        self.events = None

    @contextmanager
    def on_stream(self, name, stream):
        if self.events is None:
            yield
            return
        if stream != torch.npu.current_stream():
            stream.wait_stream(torch.npu.current_stream())
        start = stamp(stream)
        yield
        self.events[name] = start, stamp(stream)

    def record(self, origin, samples):
        intervals = []
        for name, (start, end) in self.events.items():
            samples[name].append(start.elapsed_time(end))
            if name in ("redispatch", "framework_shared_backward"):
                intervals.append((origin.elapsed_time(start), origin.elapsed_time(end)))
        if len(intervals) == 2:
            samples["shared_backward_and_redispatch_span"].append(
                max(b for a, b in intervals) - min(a for a, b in intervals)
            )
            samples["shared_backward_redispatch_overlap"].append(
                max(0.0, min(b for a, b in intervals) - max(a for a, b in intervals))
            )

    def watch_shared_backward(self, output, inputs, stream):
        # Each forward owns its three input views. The last input gradient
        # includes both shared projections and the accumulation of their dX.
        name = "framework_shared_backward"

        def begin(grad):
            if self.events is not None:
                self.events[name] = stamp(stream), None
            return grad

        def finish(grad):
            if self.events is not None:
                self.events[name] = self.events[name][0], stamp(stream)
            return grad

        output.register_hook(begin)
        for value in inputs:
            value.register_hook(finish)


@contextmanager
def aligned_native_launches(op, report_group):
    """Release native launches after every rank completes its framework prerequisites."""

    def aligned(method):
        def launch(*args, **kwargs):
            torch.npu.synchronize()
            dist.barrier(group=report_group)
            return method(*args, **kwargs)

        return launch

    with ExitStack() as stack:
        for plan, method in ((op._plan, "training_forward"), (op._w8a8_backward_plan, "backward")):
            cls = type(plan)
            stack.enter_context(patch.object(cls, method, aligned(getattr(cls, method))))
        yield


def grouped_samples(args, report, forward, backward, weights, branch, report_group, kernel_samples, op):
    from deep_ep_experimental.megamoe import _w8a8
    from experiments.megamoe.tests.w8a8 import training_reference

    # Routed weights use the public preparation API. Only framework/shared
    # weights may need a timing cache here; activations are quantized per call.
    pointers = {w.untyped_storage().data_ptr() for w in weights}
    cache, weight_views = {}, defaultdict(list)
    priming = True
    phase = "forward"

    def cached(original):
        def quantize(x):
            ptr = x.untyped_storage().data_ptr()
            if ptr not in pointers:
                return original(x)
            key = (original, ptr, x.storage_offset(), tuple(x.shape), x.stride())
            if key not in cache:
                if not priming:
                    raise RuntimeError("A weight direction was missing at benchmark setup")
                cache[key] = original(x)
                weight_views[phase].append((original, x))
            return cache[key]

        return quantize

    def pace(seconds):
        torch.npu.synchronize()
        dist.barrier(group=report_group)
        sleep(seconds)
        # Release the next call after even the last host has woken up.
        dist.barrier(group=report_group)

    def timed_native(original, name):
        def launch(*args, **kwargs):
            with branch.on_stream(name, torch.npu.current_stream()):
                return original(*args, **kwargs)

        return launch

    samples = defaultdict(list)
    wall_samples = defaultdict(list)

    def group(measure=False, capture=None, check=False):
        from experiments.megamoe.tests.w8a8.dispatch_rebuild import digest

        outputs, forward_ms, backward_ms = [], [], defaultdict(list)
        forward_wall, backward_wall = [], []
        for i in range(args.microbatches):
            pace(0.002)
            branch.events = {} if measure else None
            if measure:
                wall_start = perf_counter_ns()
                start = stamp()
            selected = check and i == args.microbatches - 1
            if selected and capture is not None:
                with capture, torch.profiler.record_function("P1/full_forward"):
                    y, counts = forward(with_counts=True, microbatch=i)
                    torch.npu.synchronize()
            else:
                y, counts = forward(with_counts=selected, microbatch=i)
            if selected:
                selected_y, selected_counts = y, counts
            outputs.append(y)
            if measure:
                end = stamp()
                end.synchronize()
                forward_wall.append((perf_counter_ns() - wall_start) / 1e6)
                forward_ms.append(start.elapsed_time(end))
                branch.record(start, samples)
        for i in range(args.microbatches):
            pace(0.010 if i == 0 else 0.002)
            branch.events = {} if measure else None
            if measure:
                wall_start = perf_counter_ns()
                start = stamp()
            if capture is not None and i == 0:
                with torch.profiler.record_function("P1/full_backward"):
                    grads = backward(outputs.pop())
                    torch.npu.synchronize()
            else:
                grads = backward(outputs.pop())
            if check and i == 0:
                selected_grad_hashes = tuple(digest(tensor) for tensor in grads)
            del grads
            if measure:
                end = stamp()
                end.synchronize()
                backward_wall.append((perf_counter_ns() - wall_start) / 1e6)
                backward_ms["backward"].append(start.elapsed_time(end))
                branch.record(start, backward_ms)
        branch.events = None
        if measure:
            record_group_samples(wall_samples, forward_wall, {"backward": backward_wall})
            record_group_samples(samples, forward_ms, backward_ms)

        if check:
            return digest(selected_y), digest(selected_counts), *selected_grad_hashes

    with ExitStack() as stack:
        hooks = [(_w8a8, "_quantize"), (training_reference, "feature_quant")]
        if hasattr(_w8a8, "_shared_w1_transposed"):
            hooks.append((_w8a8, "_shared_w1_transposed"))
        if args.weight_quant == "2d" or not weights:
            hooks = []
        for module, name in hooks:
            stack.enter_context(patch.object(module, name, cached(getattr(module, name))))
        y, _ = forward()
        phase = "backward"
        backward(y)
        del y
        torch.npu.synchronize()
        priming = False
        if args.skip != "performance":
            for plan, method, name in (
                (op._plan, "training_forward", "native_forward"),
                (op._w8a8_backward_plan, "backward", "native_backward"),
            ):
                cls = type(plan)
                stack.enter_context(patch.object(cls, method, timed_native(getattr(cls, method), name)))
            report.setdefault("weight_quant_ms", {})
            for direction, views in weight_views.items():
                times = []
                for i in range(1 + args.loops):
                    pace(0.002)
                    start = stamp()
                    prepared = [quantize(value) for quantize, value in views]
                    end = stamp()
                    end.synchronize()
                    del prepared
                    if i:
                        times.append(start.elapsed_time(end))
                report["weight_quant_ms"][direction] = times
            for _ in range(args.warmup):
                group()
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            for _ in range(args.loops):
                group(measure=True)
            stats = torch.npu.memory_stats()
            report["peak_bytes"] = {
                k: stats[k] for k in ("allocated_bytes.all.peak", "active_bytes.all.peak", "reserved_bytes.all.peak")
            }
            report["event_ms"] = dict(samples)
            report["event_ms_order"] = "forward_microbatch"
            report["wall_ms"] = dict(wall_samples)
            with aligned_native_launches(op, report_group):
                report["kernel_ms"] = kernel_samples(
                    group,
                    args.warmup,
                    args.loops,
                    args.output / f"rank_{report['rank']}_profiler.json",
                    args.microbatches,
                )
            report["kernel_alignment"] = "native_launch_after_rank_barrier"

        if args.timer:
            from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture

            from torch_npu import profiler

            plain = group(check=True)
            capture = TimerCapture(op)
            # Preserve the real planner-to-forward handoff in this pass. The
            # separate kernel benchmark still aligns native launches across ranks.
            with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]) as prof:
                timed = group(capture=capture, check=True)
            directory = args.output / "timer"
            capture.export(directory, parse=False)
            prof.export_chrome_trace(str(directory / f"rank_{report['rank']}_linked.json"))
            report["timer_exact"] = plain == timed
