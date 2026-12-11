"""Test ordered physical plans, collective preflight, and replay lifetimes."""

from dataclasses import FrozenInstanceError
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import threading
from weakref import ref

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deep_ep_experimental.megamoe import _w8a8_flexbal as flexbal
from deep_ep_experimental.megamoe._execution_plan import ReplayBinding, explicit_snapshot, load_execution_plan
from deep_ep_experimental.megamoe._rank_plan import (
    EXPLICIT_IDS, DeviceRankPlan, Invocation, PlanDiagnostics, PlanSpec, _PlanDiagnosticView,
)
from experiments.megamoe.tests.w8a8.flexbal_reference import ordered_physical_ids, owner_gradients, physical_inputs


def _case(ranks=(0, 1)):
    spec = PlanSpec(ranks, 1, 1, 1, 1, 2, 4, EXPLICIT_IDS)
    logical = np.array([[[0], [0]], [[1], [1]]], dtype=np.int32)
    physical = np.array([[[0], [3]], [[2], [2]]], dtype=np.int32)
    mapping = np.array([[0, -1], [1, 0]], dtype=np.int32)
    return spec, logical, physical, mapping


def test_identical_quota_keeps_different_ordered_routes():
    spec, logical, physical, mapping = _case()
    swapped = physical.copy()
    swapped[0] = swapped[0, ::-1]
    quota = np.array([[[1, 1], [0, 0]], [[0, 0], [0, 2]]], dtype=np.int32)
    first, second = (explicit_snapshot(spec, logical, ids, mapping, metadata={"source_quota": quota})
                     for ids in (physical, swapped))
    np.testing.assert_array_equal(first.execution_counts, second.execution_counts)
    np.testing.assert_array_equal(first.source_counts, second.source_counts)
    assert first.digest != second.digest
    source_values = np.array([[7], [11]], dtype=np.int32)
    for snapshot, home_value in ((first, 7), (second, 11)):
        actual = ordered_physical_ids(torch.from_numpy(logical), snapshot)
        assert source_values[actual[0] == 0].item() == home_value
    physical[0, 0, 0] = 3
    assert first.physical_ids[0, 0, 0] == 0
    with pytest.raises(ValueError):
        first.physical_ids.flags.writeable = True
    with pytest.raises(FrozenInstanceError):
        first.digest = second.digest


@pytest.mark.parametrize(("world", "home"), [(16, 8), (32, 8), (64, 6), (128, 3)])
def test_large_explicit_plan_retains_zero_home_and_ordered_remote_assignments(tmp_path, world, home):
    tokens, topk, capacity = 256, 8, 4096
    experts, slots = world * home, 2 * home
    sources = np.arange(world, dtype=np.int32)[:, None, None]
    rows = np.arange(tokens, dtype=np.int32)[None, :, None]
    choices = np.arange(topk, dtype=np.int32)[None, None, :]
    logical = (37 * sources + 13 * rows + 11 * choices) % experts
    physical = logical // home * slots + logical % home
    mapping = np.full((world, slots), -1, dtype=np.int32)
    mapping[:, :home] = np.arange(experts, dtype=np.int32).reshape(world, home)
    helpers = (8, world - 1)
    mapping[list(helpers), home] = 0
    assignment = np.flatnonzero(logical.ravel() == 0)
    physical.ravel()[assignment[::2]] = helpers[0] * slots + home
    physical.ravel()[assignment[1::2]] = helpers[1] * slots + home
    execution = np.bincount(physical.ravel(), minlength=world * slots).reshape(world, slots)
    quota = np.zeros((world, experts, world), dtype=np.int32)
    np.add.at(quota, (sources, logical, physical // slots), 1)
    spec = PlanSpec(tuple(17 + 2 * rank for rank in range(world)), 8, home, home,
                    topk, tokens, capacity, EXPLICIT_IDS)
    metadata = dict(source_quota=quota, execution_counts=execution, group_ranks=np.array(spec.group_ranks))
    archive = tmp_path / "plan.npz"
    np.savez_compressed(archive, physical_ids=physical, mapping=mapping, **metadata)
    first = load_execution_plan(archive, spec, logical)
    assert first.contributors[0] == tuple((rank, home) for rank in helpers)
    assert first.execution_counts[0, 0] == 0
    np.testing.assert_array_equal(first.source_counts, quota.sum(axis=2))
    np.testing.assert_array_equal(first.receive_counts, quota.sum(axis=(0, 1)))
    np.testing.assert_array_equal(first.physical_to_logical.ravel()[first.physical_ids], logical)

    # The two assignments resolve to the same logical expert and keep quotas.
    a, b = assignment[:2]
    assert a // (tokens * topk) == b // (tokens * topk)
    swapped = physical.copy()
    swapped.ravel()[[a, b]] = physical.ravel()[[b, a]]
    second = explicit_snapshot(spec, logical, swapped, mapping, metadata=metadata)
    assert second.digest != first.digest and second.logical_digest == first.logical_digest
    np.testing.assert_array_equal(second.execution_counts, first.execution_counts)


@pytest.mark.parametrize("error", ("bad_order", "wrong_counts", "unused_guest", "over_capacity", "wrong_dtype"))
def test_execution_plan_rejects_incompatible_input(error):
    spec, logical, physical, mapping = _case()
    metadata = {}
    if error == "bad_order":
        physical[0, 0, 0] = 2
        expected = "logical token order"
    elif error == "wrong_counts":
        metadata["execution_counts"] = np.zeros_like(mapping)
        expected = "execution_counts"
    elif error == "unused_guest":
        physical[0] = 0
        expected = "exactly when unused"
    elif error == "over_capacity":
        spec = PlanSpec(spec.group_ranks, 1, 1, 1, 1, 2, 2, EXPLICIT_IDS)
        expected = "Receive capacity"
    else:
        physical = physical.astype(np.int64)
        expected = "int32"
    with pytest.raises(ValueError, match=expected):
        explicit_snapshot(spec, logical, physical, mapping, metadata=metadata)


def _group_worker(rank, path):
    dist.init_process_group("gloo", rank=rank, world_size=3, init_method=f"file://{path}",
                            timeout=timedelta(seconds=20))
    try:
        group = dist.new_group([1, 2], backend="gloo", timeout=timedelta(seconds=20))
        if rank:
            own_rank = group.rank()
            spec, logical, physical, mapping = _case((1, 2))
            snapshot = explicit_snapshot(spec, logical, physical, mapping)
            local = torch.from_numpy(logical[own_rank])
            stream = SimpleNamespace(record_event=object)
            binding = ReplayBinding.prepare("replay", group, snapshot, local, own_rank, stream)
            buffer = SimpleNamespace(_plan_spec=lambda *_: spec, dispatch_bf16=False, _udma_stages=0,
                                     _runtime=SimpleNamespace(rank=own_rank),
                                     _balance=SimpleNamespace(publish_and_acquire_weights=lambda: None),
                                     flexbal_proportional=True, flexbal_fixed_owner=False,
                                     flexbal_owner_push=False, fuse_shared_and_redispatch=False)
            binding.check(buffer, local)
            view = binding.body
            alias = view.mapping
            alias.fill_(-1)
            alias.data.fill_(-2)
            view.physical_ids.data.fill_(-1)
            view.status.fill_(-2)
            view.logical_counts.data.zero_()
            assert torch.equal(binding.body.mapping, torch.from_numpy(mapping))
            assert torch.equal(binding.body.physical_ids, torch.from_numpy(physical[own_rank]))
            binding.check(buffer, local)

            inputs = dict(ids=torch.from_numpy(logical).flatten(0, 1),
                          w1=torch.full((1, 1), rank), w2=torch.full((1, 1), rank * 10))
            placed = physical_inputs(inputs, snapshot, own_rank, group)
            assert placed["w1"][:, 0].tolist() == ([1, 0] if own_rank == 0 else [2, 1])
            assert placed["w2"][:, 0].tolist() == ([10, 0] if own_rank == 0 else [20, 10])
            partial = {"dw1": torch.tensor([[1.0], [8.0]]), "dw2": torch.tensor([[3.0], [9.0]])}
            owner_gradients(partial, snapshot, own_rank, group)
            assert partial["dw1"].item() == (9.0 if own_rank == 0 else 1.0)
            assert partial["dw2"].item() == (12.0 if own_rank == 0 else 3.0)
            assert partial["counts"].item() == 2

            from experiments.megamoe.tests.bf16.accuracy import combine_baseline

            rows = torch.arange(2)
            value = torch.tensor([2, 3], dtype=torch.bfloat16) * rank
            reference = dict(
                routes=[dict(rows=rows, slots=torch.full_like(rows, own_rank), y=value[:, None],
                             dx=(value * 3)[:, None], dp=-value)],
                ids=torch.tensor([[0, 1], [0, 1]]), weights=torch.tensor([[.25, .75], [.25, .75]]),
                dw1=partial["dw1"], dw2=partial["dw2"], reference="w8a8", topk_weight_dtype=torch.bfloat16,
            )
            args = SimpleNamespace(seq=1, hidden=1, topk=2, inference=False)
            result = combine_baseline(reference, args, own_rank, 2, "cpu", group=group)
            assert result["y"].item() == (own_rank + 2) * 3
            assert result["dx"].item() == (own_rank + 2) * 9
            assert result["dtopk_weights"].tolist() == [[-(own_rank + 2), -2 * (own_rank + 2)]]
            args.inference = True
            result = combine_baseline(reference, args, own_rank, 2, "cpu", group=group)
            assert result["y"].item() == (own_rank + 2) * 1.75

            control = "independent" if own_rank else "online"
            different_control = ReplayBinding.prepare("replay", group, snapshot, local, own_rank, stream, control=control)
            with pytest.raises(ValueError, match="ranks disagree"):
                different_control.check(buffer, local)
            if own_rank:
                physical[0] = physical[0, ::-1].copy()
            other = explicit_snapshot(spec, logical, physical, mapping)
            disagree = ReplayBinding.prepare("replay", group, other, local, own_rank, stream)
            with pytest.raises(ValueError, match="ranks disagree"):
                disagree.check(buffer, local)

            original = ref(local)
            del local
            assert original() is None
            replacement = binding.logical_ids
            binding.check(buffer, replacement)
            different_route = torch.full_like(replacement, 1 - own_rank) if own_rank else replacement
            with pytest.raises(ValueError, match="bound to a different logical tensor"):
                binding.check(buffer, different_route)
            if own_rank:
                replacement.add_(0)
            with pytest.raises(ValueError, match="changed after validation"):
                binding.check(buffer, replacement)
            replacement = binding.logical_ids
            replacement.data.fill_(-1)
            assert torch.equal(binding.logical_ids, torch.from_numpy(logical[own_rank]))
            binding.check(buffer, replacement)
            # Deliberately corrupt a trusted internal producer to exercise the
            # collective version gate even though public views cannot do so.
            if own_rank:
                binding._execution_body.physical_ids[0, 0] = -1
            with pytest.raises(ValueError, match="changed after validation"):
                binding.check(buffer, replacement)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_subgroup_preflight_and_reference_use_global_rank_endpoints(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bf16"))
    mp.spawn(_group_worker, args=(str(tmp_path / "rendezvous"),), nprocs=3)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("online_plan", [False, True])
def test_repeated_body_saves_routes_and_mapping_across_backward_order(monkeypatch, interleaved, retain, online_plan):
    spec, logical, physical, mapping = _case()
    swapped = physical.copy()
    swapped[0, 0], swapped[0, 1] = physical[0, 1], physical[0, 0]

    def prepare(ids):
        if online_plan:
            scratch = torch.zeros(64, dtype=torch.int32)
            pids = scratch[:2].reshape(2, 1).copy_(torch.from_numpy(ids[0]))
            shared_map = scratch[8:12].reshape(2, 2).copy_(torch.from_numpy(mapping))
            return DeviceRankPlan(pids, shared_map, scratch[16:], spec.home, spec.max_recv_tokens).body(spec)
        return ReplayBinding.prepare("replay", None, explicit_snapshot(spec, logical, ids, mapping),
                                     torch.from_numpy(logical[0]), 0, SimpleNamespace(record_event=object))._execution_body

    body_a, body_b = prepare(physical), prepare(swapped)
    x = torch.ones((2, 64), dtype=torch.bfloat16, requires_grad=True)
    p = torch.ones((2, 1), dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.ones((1, 128, 64), dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.ones((1, 64, 64), dtype=torch.bfloat16, requires_grad=True)
    calls = []
    allocations = SimpleNamespace(remember=lambda _: None)

    def launch(owner, source, ids, probs, first, second, out, *args):
        out.copy_(source)
        routes = torch.zeros((2, 8), dtype=torch.int32)
        routes[:, 0] = ids[:, 0]
        routes[:, 3] = probs.float().view(torch.int32)[:, 0]
        state = SimpleNamespace(counts=torch.tensor([2, 0], dtype=torch.int32), routes=routes,
                                offsets=torch.tensor([0, 2, 2], dtype=torch.int32), gate_up=source)
        return state, (), allocations

    def backward(dy, probs, dispatched, scales, routes, offsets, *args, balance_map, balance_epoch, **kwargs):
        calls.append((routes[:, 0].tolist(), balance_map.data_ptr(), balance_map.tolist(), offsets.tolist(), balance_epoch))
        return dy, torch.zeros_like(p), torch.zeros_like(w1), torch.zeros_like(w2), None

    monkeypatch.setattr(flexbal, "_launch_forward", launch)
    monkeypatch.setattr(flexbal, "_execution_weights", lambda owner, q1, q2, mapping, allocations, **kw: (q1, q2, (0,)))
    monkeypatch.setattr(flexbal, "_block_quant", lambda weight: (weight, weight))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    owner = SimpleNamespace(
        _lock=threading.Lock(), _udma_stages=0, _balance_offset=0, _gradient_epoch=0,
        _runtime=SimpleNamespace(ensure_alive=lambda: None, use_caller_stream=object),
        _prepare_w8a8_backward=lambda _: SimpleNamespace(backward=backward),
        dispatch_bf16=False, gmm1_save_type="mxfp8", max_recv_tokens=2,
        save_dispatched_x=False, dispatch_rebuilder=None, shared_backward=None,
    )
    pending = {}
    retired = []

    def retire(sequence, keep=False):
        y = pending[sequence] if keep else pending.pop(sequence)
        torch.autograd.grad(y, (x, p, w1, w2), torch.ones_like(y), retain_graph=keep)
        if keep:
            assert y.grad_fn.saved_tensors[8].data_ptr() == body_a.mapping.data_ptr()
        else:
            with pytest.raises(RuntimeError, match="saved tensors"):
                y.grad_fn.saved_tensors
        retired.append(sequence)

    diagnostics = []
    for sequence, body in enumerate((body_a, body_b, body_a)):
        invocation = Invocation(body)
        y, counts = flexbal.W8A8Function.apply(owner, 0, x, body.physical_ids, p, w1, w2, torch.empty_like(x),
                                              None, None, invocation, sequence)
        owner.last_plan = PlanDiagnostics(body, counts)
        diagnostics.append(owner.last_plan)
        for previous in diagnostics:
            previous.body.mapping.data.fill_(-2)
            previous.body.physical_ids.fill_(-1)
            previous.body.status.data.fill_(-2)
            previous.body.logical_counts.zero_()
            previous.physical_counts.data.zero_()
        assert counts.tolist() == [2, 0]
        pending[sequence] = y
        if retain and sequence == 1:
            retire(0, keep=True)
        if interleaved and sequence == 1:
            retire(0)
    for sequence in sorted(pending, reverse=not interleaved):
        retire(sequence)
    assert retired == ([0] if retain else []) + ([0, 1, 2] if interleaved else [2, 1, 0])
    for epoch, (routes, ptr, actual_map, offsets, generation) in enumerate(calls, start=1):
        source = retired[epoch - 1]
        expected_body = body_b if source == 1 else body_a
        assert routes == expected_body.physical_ids.flatten().tolist()
        assert ptr == expected_body.mapping.data_ptr()
        assert actual_map == mapping.tolist()
        assert offsets == [0, 2, 2]
        assert generation == epoch


@pytest.mark.parametrize("use_event", [False, True])
def test_diagnostic_clone_acquires_producer_on_the_reading_stream(monkeypatch, use_event):
    calls = []
    producer, event = object(), object()
    reader = SimpleNamespace(wait_stream=lambda stream: calls.append(("stream", stream)),
                             wait_event=lambda ready: calls.append(("event", ready)))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: reader), raising=False)
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu"), record_stream=lambda s: calls.append(("record", s)),
                             detach=lambda: SimpleNamespace(clone=lambda: calls.append("clone")))
    view = _PlanDiagnosticView(SimpleNamespace(mapping=tensor), producer, event if use_event else None)
    assert calls == []
    _ = view.mapping
    assert calls == [("event", event) if use_event else ("stream", producer), ("record", reader), "clone"]
