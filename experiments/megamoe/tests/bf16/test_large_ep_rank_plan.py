"""CPU regressions for large-rank placement, status and per-source remapping."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deep_ep_experimental.megamoe._rank_plan import DeviceRankPlan, copy_diagnostic_tensor
from deep_ep_experimental.megamoe.balancing_plan import proportional_rank_plan, remap_physical_ids


@pytest.mark.parametrize("world", [32, 64])
def test_bypass_and_capacity(world):
    target = 100
    source = np.eye(world, dtype=np.int32) * target
    source[0, 0] -= 15
    source[0, -1] += 15
    def plan(capacity):
        return proportional_rank_plan(source, home_experts=1, max_recv_tokens=capacity)
    assert plan(115).is_identity
    assert not plan(114).is_identity
    source[0, 0] -= 1
    source[0, -1] += 1
    got = plan(116)
    assert got.copies[0, 0] == world - 1
    np.testing.assert_array_equal(got.receive_counts, np.full(world, target))
    with pytest.raises(ValueError, match="capacity"):
        plan(99)


@pytest.mark.parametrize("world", [32, 64])
def test_rank_snapshot_and_source_order(world):
    # Source totals tie. Every expert except the last is initially empty.
    sources = np.zeros((world, world), dtype=np.int32)
    sources[:, -1] = world
    expected = proportional_rank_plan(sources, home_experts=1, max_recv_tokens=world)
    allocation = expected.source_quota.sum(0).T
    assert np.all(expected.source_quota[:, -1, :] == 1)
    mapping = torch.tensor(expected.physical_to_logical.copy(), dtype=torch.int32)
    # Prefix, balance, transfer and workspace padding must not leak into diagnostics.
    work = torch.full((5*world*world + 2*world + 56*(world+8) + world,), 123, dtype=torch.int32)
    work[:sources.size] = torch.from_numpy(sources.ravel())
    start = sources.size + world + world + world*world
    work[start:start + sources.size] = torch.from_numpy(allocation.ravel().copy())
    work[-world:] = 0
    work[-1] = 1
    logical = np.full((world, 1), world - 1, dtype=np.int32)
    ids = remap_physical_ids(expected, world - 1, logical)
    np.testing.assert_array_equal(ids.ravel(), [2*r + int(r != world-1) for r in range(world)])
    result = DeviceRankPlan(torch.from_numpy(ids), mapping, work, 1, world, proportional=True)
    result.mapping.fill_(-1)
    result.status_words.zero_()
    assert not result.is_identity and result.snapshot.digest == expected.digest
    work[-1] = -(16 + (world - 1)*16 + 2)
    with pytest.raises(ValueError, match=f"rank={world-1}: duplicate"):
        result.check_status()


@pytest.mark.parametrize("cross_stream", [False, True])
def test_diagnostic_copy_orders_cross_stream_read(monkeypatch, cross_stream):
    events = []
    producer, result = object(), object()
    reader = SimpleNamespace(wait_stream=lambda stream: events.append(("wait", stream))) if cross_stream else producer
    device = SimpleNamespace(type="npu")

    def clone():
        events.append(("copy", reader))
        return result

    value = SimpleNamespace(
        device=device,
        record_stream=lambda stream: events.append(("record", stream)),
        detach=lambda: SimpleNamespace(clone=clone),
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: reader), raising=False)
    assert copy_diagnostic_tensor(value, producer) is result
    before_copy = [("wait", producer), ("record", reader)] if cross_stream else []
    assert events == [*before_copy, ("copy", reader)]

    events.clear()
    plan = DeviceRankPlan(None, None, value, 1, 1, defer_status=True, producer=producer)
    plan._check_status = lambda: events.append(("check", reader))
    plan.check_status()
    assert events == [*before_copy, ("check", reader)]
