"""Export eight ranks with 32 groups and three lanes per group from one device capture."""
import argparse
import json
import struct
from decimal import Decimal
from pathlib import Path

from deep_ep_experimental.megamoe.timer.bf16 import protocol
from deep_ep_experimental.megamoe.timer.bf16.trace_parser import chrome_events, decode


def timestamp(event):
    # The profiler uses large epoch microseconds and sometimes serializes strings.
    return Decimal(str(event["ts"]))


def span(event):
    return timestamp(event), timestamp(event) + Decimal(str(event["dur"]))


def linked_call(events, phase):
    calls = [e for e in events if e.get("ph") == "X" and e.get("name") == f"P1/full_{phase}"]
    if len(calls) != 1:
        raise ValueError(f"Expected one profiled {phase} call, got {len(calls)}")
    begin, end = span(calls[0])
    def device_work(event):
        kind = event.get("args", {}).get("Task Type", "")
        return kind.startswith("KERNEL") or kind in ("UBDMA", "SDMA", "MEMCPY", "MEMSET")

    kernels = sorted((e for e in events if e.get("ph") == "X" and device_work(e)
                      and begin <= timestamp(e) < end), key=timestamp)
    main_name = "mega_moe_w8a8_training_forward" if phase == "forward" else "mega_moe_w8a8_backward"
    main, = [e for e in kernels if main_name in e["name"]]
    start, finish = span(main)
    if finish > end:
        raise ValueError(f"{phase} call ends before its device work")
    controls = [(kind, event) for kind, symbol in (
        ("planner", "mega_moe_moonep_rank"), ("weight_rendezvous", "mega_moe_moonep_weight_rendezvous"),
    ) for event in kernels if symbol in event["name"]]
    parts = {}
    handoff = []
    preparation = []
    def add(name, a, b):
        if b < a:
            raise ValueError(f"Invalid {name} timestamps")
        parts[name] = float(b-a)
    if controls:
        (kind, control), = controls
        a, b = span(control)
        add(f"entry_to_{kind}", begin, a)
        add(kind, a, b)
        add(f"{kind}_to_megamoe", b, start)
        for e in kernels:
            left, right = span(e)
            if left >= start or e is control:
                continue
            item = dict(name=e["name"], start_us=float(left-begin), duration_us=float(right-left),
                        stream=e["tid"], task_type=e["args"]["Task Type"])
            item[f"{kind}_overlap_us"] = float(max(0, min(right, b) - max(left, a)))
            preparation.append(item)
            if b <= left:
                handoff.append(item)
    else:
        add("entry_to_megamoe", begin, start)
    add("megamoe", start, finish)
    add("megamoe_to_return", finish, end)
    return dict(call_us=float(end-begin), parts_us=parts, handoff_kernels=handoff, preparation_kernels=preparation,
                main_start_us=float(start-begin), profiler_start_us=str(begin))


def track(rank, group, lane):
    return 1 + group * 3 + lane


def layout(rank, phase):
    yield dict(ph="M", name="process_name", pid=rank, tid=0, args=dict(name=f"Rank {rank} / {phase}"))
    for group in range(32):
        for lane, name in enumerate(("AIC", "AIV0", "AIV1")):
            tid = track(rank, group, lane)
            yield dict(ph="M", name="thread_name", pid=rank, tid=tid, args=dict(name=f"group_{group:02d} {name}"))
            yield dict(ph="M", name="thread_sort_index", pid=rank, tid=tid, args=dict(sort_index=tid))


def export(directory, world=8, *, expect_planner=None):
    directory = Path(directory)
    for phase in ("forward", "backward"):
        events, metrics = [], {}
        for rank in range(world):
            rows, header = decode(directory / f"rank_{rank}_{phase}_time.bin", rank)
            if header["phase"] != phase or header["lanes"] != 96:
                raise ValueError(f"Incorrect phase or core topology for rank {rank}")
            kernel = min(row["start_cycle"] for row in rows if row["name"] == "KERNEL_TIMING")
            planner = directory / f"rank_{rank}_planner_time.bin"
            lanes = []
            if phase == "forward" and expect_planner is not None and expect_planner != planner.exists():
                raise ValueError(f"Unexpected planner capture state on rank {rank}")
            if phase == "forward" and planner.exists():
                marks = protocol.RANK_PLANNER_MARKS
                lanes = list(struct.iter_unpack("<" + "Q" * len(marks), planner.read_bytes()))
                if len(lanes) != 32 or any(l[0] <= 0 or list(l) != sorted(l) for l in lanes):
                    raise ValueError(f"Invalid planner timeline on rank {rank}")
            origin = min([kernel] + [l[0] for l in lanes])
            linked = directory / f"rank_{rank}_linked.json"
            clock = {}
            offset = 0.0
            if linked.exists():
                profile = json.loads(linked.read_bytes())
                clock = linked_call(profile if isinstance(profile, list) else profile["traceEvents"], phase)
                del profile
                if bool(lanes) != ("planner" in clock["parts_us"]):
                    raise ValueError(f"Profiler and device disagree on planner for rank {rank}")
                offset = clock["main_start_us"] - (kernel-origin)/protocol.CYCLE_TO_US
            events.extend(layout(rank, phase))
            for e in chrome_events(rows, origin, include_wait=False):
                family = e["args"]["event_family"]
                if family in ("KERNEL_TIMING", "AIV_INPUT_CROSS_RANK_SYNC"):
                    continue
                e["tid"] = e["args"]["core_id"] + 1
                e["ts"] = round(e["ts"] + offset, 3)
                events.append(e)
            for lane, clocks in enumerate(lanes):
                for name, start, end in zip(marks[1:], clocks, clocks[1:]):
                    if name.endswith(("_JOIN", "_PEER")) or end <= start:
                        continue
                    events.append(dict(ph="X", name=name, cat="planner", pid=rank, tid=track(rank,lane,1),
                                       ts=round((start-origin)/protocol.CYCLE_TO_US+offset, 3),
                                       dur=(end-start)/protocol.CYCLE_TO_US,
                                       args=dict(logical_planner_block=lane, start_cycle=start, end_cycle=end)))
            if lanes:
                last = max(l[-1] for l in lanes)
                if last > kernel:
                    raise ValueError(f"Planner overlaps dependent forward on rank {rank}")
                clock["planner_to_megamoe_counter_us"] = (kernel-last)/protocol.CYCLE_TO_US
                # Rank-wide interval on group 0 for display. It does not denote AIV occupancy.
                events.append(dict(ph="X", name="Planner end to MegaMoE entry", cat="call_handoff", pid=rank,
                                   tid=track(rank,0,1), ts=round((last-origin)/protocol.CYCLE_TO_US+offset,3),
                                   dur=(kernel-last)/protocol.CYCLE_TO_US,
                                   args=dict(scope="rank", kernels=clock.get("handoff_kernels", []))))
                for e in clock.get("preparation_kernels", []):
                    if "wait" not in e["name"].lower():
                        events.append(dict(ph="X", name=e["name"], cat="preparation_kernel", pid=rank, tid=track(rank,0,2),
                                           ts=e["start_us"], dur=e["duration_us"], args=dict(scope="rank", stream=e["stream"], task_type=e["task_type"],
                                               planner_overlap_us=e["planner_overlap_us"])))
            metrics[rank] = dict(clock, origin_cycle=origin, main_cycle=kernel)
        path = directory / f"w8a8_all_ranks_{phase}_trace.json"
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(dict(displayTimeUnit="ns", traceEvents=events, otherData=dict(
                phase=phase, ranks=metrics, tracks="32 x (AIC, AIV0, AIV1) per rank. Pure-vector planner block indices mapped to AIV0 for display; handoff slices are rank-wide.",
                clock="Rank-local full-call entry when linked profiler exists, otherwise first captured device stage.")),
                stream, separators=(",", ":"))
        temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
