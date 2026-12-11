"""Capture the online EP8 planner, using the same frozen inputs and BF16 Timer as openpangu_ep8."""
import argparse
from contextlib import ExitStack
import inspect
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from openpangu_ep8 import error_metrics, measure_plan_frontend, run
from openpangu_ep8_diagnostics import HostTimeline, timers


def host(args, rank, buf, step, report):
    import deep_ep_experimental.megamoe._rank_plan as adapter

    timeline = HostTimeline()
    original = buf._balance
    origin = timeline.origin
    def marked(fn, mapping):
        lines, first = inspect.getsourcelines(fn)
        pinned = {}
        for fragment, name in mapping.items():
            matches = [first + i for i, line in enumerate(lines) if line.strip().startswith(fragment)]
            if len(matches) != 1:
                raise RuntimeError((fragment, matches))
            pinned[matches[0]] = name
        return timeline.statements(fn, pinned)

    class Balance:
        def __getattr__(self, name):
            fn = getattr(original, name)
            return timeline.wrap(fn, name) if name in ("rank_outputs", "rank_plan") else fn

    results = []
    with ExitStack() as ctx:
        def replace(obj, name, value):
            ctx.enter_context(patch.object(obj, name, value))
        validate = marked(type(buf)._validate_inputs, {
            "validate_buffer_inputs(b": "buffer_metadata",
            "if bool(((ids": "id_range_and_item",
            "sorted_ids =": "sort_topk",
            "if self.num_topk >": "duplicate_and_item",
            "if not bool(torch.isfinite": "finite_and_item"})
        init = marked(adapter.DeviceRankPlan._check_status, {"status =": "status_D2H_and_wait"})
        replace(buf, "_balance", Balance())
        replace(adapter, "rank_control", timeline.wrap(adapter.rank_control, "device_rank_control"))
        replace(adapter.DeviceRankPlan, "_check_status", init)
        runtime = buf._buffer._runtime
        replace(type(runtime), "use_bf16_caller_stream",
                timeline.wrap(type(runtime).use_bf16_caller_stream, "select_stream"))

        def start(bs, **kwargs):
            torch.npu.synchronize()
            window[0] = time.perf_counter_ns() - origin
            return validate(buf, bs, **kwargs)
        plan = buf._rank_plan
        def finish(bs, outputs, *args, **kwargs):
            with timeline.span("sync_before_online_plan"):
                torch.npu.synchronize()
            result = plan(bs, outputs, *args, **kwargs)
            with timeline.span("sync_after_online_plan"):
                torch.npu.synchronize()
            window[1] = time.perf_counter_ns() - origin
            return result
        replace(buf, "_validate_inputs", start)
        replace(buf, "_rank_plan", finish)
        for sample in range(args.samples):
            window = [None, None]
            timeline.sample = sample
            timeline.events.clear()
            step()
            a, b = window
            spans = [e for e in timeline.events if a <= e["start_ns"] < b]
            results.append(dict(start_ns=a, end_ns=b, spans=spans))
    # Unmarked control on the identical wheel, with the historical synchronizations.
    control = {}
    def timed(name, fn):
        def call(*a, **kw):
            torch.npu.synchronize()
            begin = time.perf_counter()
            value = fn(*a, **kw)
            torch.npu.synchronize()
            control.setdefault(name, []).append((time.perf_counter()-begin)*1000)
            return value
        return call
    with measure_plan_frontend(buf, "rank", control, timed):
        for _ in range(args.samples):
            step()
    report.update(windows=results, control=control, perf_counter_origin_ns=origin)


def device(args, rank, buf, step, leaves, report):
    import torch_npu.profiler as prof
    from deep_ep_experimental.megamoe.api import _extension
    ext = _extension()
    names = list(ext.rank_timer_marks)
    lanes = int(ext.rank_timer_lanes)
    original = buf._balance

    class Recorder:
        enabled = False

        def __getattr__(self, name):
            return getattr(original, name)

        def rank_outputs(self, ids):
            return original.rank_outputs(ids, self.enabled)
    recorder = Recorder()
    def decode(work):
        raw = work[-8 - 2 * lanes * len(names):-8].cpu().contiguous().view(torch.int64).reshape(lanes, len(names))
        if raw.min().item() <= 0 or (raw[:, 1:] < raw[:, :-1]).any().item():
            raise ValueError("missing or nonmonotonic AIV cycles")
        return raw.tolist()

    with patch.object(buf, "_balance", recorder):
        y, _ = step(verify=True)
        expected = [v.detach().clone() for v in (y, *(x.grad for x in leaves))]
        recorder.enabled = True
        y, _ = step(verify=True)
        report["capture_equal"] = [torch.equal(a, b) for a, b in zip(expected, (y, *(x.grad for x in leaves)))]
        if not all(report["capture_equal"]):
            actual = (y, *(x.grad for x in leaves))
            metrics = {key: error_metrics(a.detach().cpu(), b.detach().cpu())
                       for key, a, b, equal in zip(("Y", "dX", "dP", "dW1", "dW2"),
                                                   expected, actual, report["capture_equal"]) if not equal}
            report["capture_errors"] = metrics
            if not all(v["passed"] for v in metrics.values()):
                raise RuntimeError(("capture changed output or owner gradients beyond BF16 tolerances", metrics))
        del expected, y
        works = []
        modes = []
        for i in range(2):
            recorder.enabled = bool(i)
            step()
        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU]) as profiler:
            for sample in range(args.samples):
                for enabled in ((False, True) if sample % 2 == 0 else (True, False)):
                    recorder.enabled = enabled
                    step(profile=True)
                    modes.append(enabled)
                    if enabled:
                        works.append(buf.last_plan._work)
        path = args.out / f"profiler-rank{rank}.json"
        profiler.export_chrome_trace(str(path))
        raw = json.loads(path.read_bytes())
        events = raw["traceEvents"] if isinstance(raw, dict) else raw
        kernels = sorted((e for e in events if "mega_moe_moonep_rank" in e.get("name", "").lower()
                          and e.get("ph") == "X" and "dur" in e
                          and str(e.get("args", {}).get("Task Type", "")).startswith("KERNEL")),
                         key=lambda e: float(e["ts"]))
        if len(kernels) != len(modes):
            raise ValueError(("profiler planner event count", len(kernels), len(modes),
                              [(e.get("name"), e.get("cat")) for e in events if "moonep_rank" in e.get("name","")][:12]))
        report["profile"] = [dict(capture=m, ts_us=float(e["ts"]), dur_us=float(e["dur"])) for m, e in zip(modes, kernels)]
        report["marks"] = names
        report["cycles"] = [decode(work) for work in works]
        recorder.enabled = True
        timers(args, rank, buf, True, step, report)
        report["linked_cycles"] = decode(buf.last_plan._work)


def diagnose(args, rank, buf, on, step, leaves, report):
    step(verify=True)
    for _ in range(3):
        step()
    if args.phase == "host":
        host(args, rank, buf, step, report)
    else:
        device(args, rank, buf, step, leaves, report)
    (args.out / f"rank{rank}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", choices=("host","device"), required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.set_defaults(arm="rank")
    run(parser.parse_args(), diagnostic=diagnose)
