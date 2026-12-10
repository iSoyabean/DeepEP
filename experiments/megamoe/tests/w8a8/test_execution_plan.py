"""Test ordered physical plans, collective preflight, and replay lifetimes."""

from dataclasses import FrozenInstanceError
from datetime import timedelta
from types import SimpleNamespace
import threading

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deep_ep_experimental.megamoe import _w8a8_flexbal as flexbal
from deep_ep_experimental.megamoe._execution_plan import ReplayBinding, explicit_snapshot
from deep_ep_experimental.megamoe._rank_plan import EXPLICIT_IDS, Invocation, PlanSpec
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
            if own_rank:
                local.add_(0)
            with pytest.raises(ValueError, match="changed after validation"):
                binding.check(buffer, local)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_subgroup_preflight_and_reference_use_global_rank_endpoints(tmp_path):
    mp.spawn(_group_worker, args=(str(tmp_path / "rendezvous"),), nprocs=3)


@pytest.mark.parametrize("interleaved", [False, True])
def test_repeated_body_saves_routes_and_mapping_across_backward_order(monkeypatch, interleaved):
    spec, logical, physical, mapping = _case()
    body_a = ReplayBinding.prepare("replay", None, explicit_snapshot(spec, logical, physical, mapping),
                                   torch.from_numpy(logical[0]), 0, SimpleNamespace(record_event=object)).body
    swapped = physical.copy()
    swapped[0, 0], swapped[0, 1] = physical[0, 1], physical[0, 0]
    body_b = ReplayBinding.prepare("replay", None, explicit_snapshot(spec, logical, swapped, mapping),
                                   torch.from_numpy(logical[0]), 0, SimpleNamespace(record_event=object)).body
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
        calls.append((routes[:, 0].tolist(), balance_map.data_ptr(), offsets.tolist(), balance_epoch))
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

    def retire(sequence):
        y = pending.pop(sequence)
        torch.autograd.grad(y, (x, p, w1, w2), torch.ones_like(y))
        retired.append(sequence)

    for sequence, body in enumerate((body_a, body_b, body_a)):
        owner.last_plan = body
        invocation = Invocation(body)
        y, _ = flexbal.W8A8Function.apply(owner, 0, x, body.physical_ids, p, w1, w2, torch.empty_like(x),
                                         None, None, invocation, sequence)
        pending[sequence] = y
        if interleaved and sequence == 1:
            retire(0)
    for sequence in sorted(pending, reverse=not interleaved):
        retire(sequence)
    assert retired == ([0, 1, 2] if interleaved else [2, 1, 0])
    for epoch, (routes, ptr, offsets, generation) in enumerate(calls, start=1):
        source = retired[epoch - 1]
        expected_body = body_b if source == 1 else body_a
        assert routes == expected_body.physical_ids.flatten().tolist()
        assert ptr == expected_body.mapping.data_ptr()
        assert offsets == [0, 2, 2]
        assert generation == epoch
