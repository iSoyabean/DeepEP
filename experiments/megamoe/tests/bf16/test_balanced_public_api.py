# Copyright (c) 2026, FlexBal contributors

"""Real PyTorch autograd through the balanced API, with a CPU native double.

The separate semantics suite tests MoE mathematics. These tests exercise state
ownership, public validation, graph lifetime and collective error boundaries.
They do not simulate AIV instructions or claim native-kernel coverage.
"""

import importlib
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
api = importlib.import_module("deep_ep_experimental.megamoe.api")
balance = importlib.import_module("deep_ep_experimental.megamoe.balancing")
autograd = importlib.import_module("deep_ep_experimental.megamoe._balanced_autograd")
bf16 = importlib.import_module("deep_ep_experimental.megamoe._bf16")
StoreGroup = importlib.import_module("deep_ep._store").StoreGroup


@pytest.fixture
def owner(monkeypatch):
    events, snapshots, plans = [], {}, []
    stream = SimpleNamespace(wait_stream=lambda other: events.append("wait"))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(api, "npu_api", lambda: SimpleNamespace(current_stream=lambda device: stream))

    def check(group, stage, error, signature=None):
        events.append(("check", stage, signature))
        if error:
            raise ValueError(error)

    monkeypatch.setattr(balance, "collective_check", check)
    monkeypatch.setattr(autograd, "collective_check", check)
    monkeypatch.setattr(api, "collective_check", check)
    monkeypatch.setattr(balance, "_gather", lambda group, value, stage: [value, value])

    class Native:
        def __init__(self, *args):
            plans.append(self)

        def prepare(self, *args):
            self.mode = args[-2]

        def forward(self, out, x, ids, p, w1, w2, cap, limit, mode, timer, save_x, descriptor, shared=()):
            assert mode == self.mode
            mapping = descriptor.mapping if descriptor is not None else torch.tensor([[0, 1, -1], [2, 3, -1]])
            for slot, expert in enumerate(mapping[0]):
                if slot >= 2:
                    w1[slot].fill_(int(expert) + 10 if expert >= 0 else 0)
                    w2[slot].fill_(int(expert) + 20 if expert >= 0 else 0)
            index = len(snapshots)
            snapshots[index] = (w1.clone(), w2.clone(), mapping.clone())
            events.append(("forward", index, mode, p.dtype))
            if shared:
                assert shared[0] is x and not save_x
                shared[3].fill_(x[0, 0])
            out.copy_(x)
            return SimpleNamespace(
                y=out, counts=torch.ones(w1.shape[0], dtype=torch.int32),
                saved_state=torch.tensor([index], dtype=torch.int64),
                dispatch_output=torch.zeros(1, dtype=torch.uint8) if save_x else None,
            )

        def backward(self, dy, p, w1, w2, counts, saved, dispatch, cap, limit, mode, timer,
                     *tile_args, shared=(), source_replay=False):
            assert torch.equal(counts, torch.ones_like(counts))
            if shared:
                assert source_replay and dispatch is shared[0]
                assert torch.all(shared[3] == dispatch[0, 0])
                shared[4].fill_(31)
                shared[5].fill_(32)
                events.append(("replay", float(dispatch[0, 0])))
            index = int(saved[0])
            expected1, expected2, mapping = snapshots[index]
            assert torch.equal(w1, expected1) and torch.equal(w2, expected2)
            events.append(("backward", index))
            if tile_args:
                actual, offset, home = tile_args
                assert torch.equal(actual, mapping) and offset == 8192 and home == 2
                events.append(("tile", index))
                return SimpleNamespace(dx=dy.clone(), dtopk_weights=torch.full_like(p, 2),
                                       dw1=torch.full_like(w1[:home], 13), dw2=torch.full_like(w2[:home], 24))
            return SimpleNamespace(
                dx=dy.clone(), dtopk_weights=torch.full_like(p, 2),
                dw1=torch.full_like(w1, 3), dw2=torch.full_like(w2, 4),
            )

    class BalanceNative:
        aic_workers = 2
        base_offset = 8192

        def make_forward_descriptor(self, mapping, ready):
            assert tuple(ready.shape) == (2, 3, 2, 16) and not bool(ready.any())
            value = torch.zeros(8, dtype=torch.int64)
            value.mapping = mapping
            return value

        def publish_weights(self, w1, w2, mapping=None):
            events.append("publish")

        def restore_replica_weights(self, w1, w2, mapping, dst1, dst2):
            events.append("restore")
            compact = dst1.shape[0] == 1
            if not compact:
                dst1[:2].copy_(w1)
                dst2[:2].copy_(w2)
            for slot, expert in enumerate(mapping[0]):
                if slot >= 2:
                    dst_slot = slot - 2 if compact else slot
                    dst1[dst_slot].fill_(int(expert) + 10 if expert >= 0 else 0)
                    dst2[dst_slot].fill_(int(expert) + 20 if expert >= 0 else 0)

        def reduce_gradients(self, dw1, dw2, mapping):
            assert len(dw1) == len(dw2) == 3
            events.append(("reduce", mapping.clone()))
            # A distinguishable owner-only result verifies that the wrapper
            # returns reduction outputs, not a physical-gradient prefix.
            return dw1[:2].clone() + 10, dw2[:2].clone() + 20

        def close(self):
            events.append("balance close")

    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(BF16Plan=Native, bf16_forward_schedule=1))
    monkeypatch.setattr(bf16, "require_native", lambda _: SimpleNamespace(megamoe_workspace_address=lambda _: 4096))
    b = api.SymmBuffer.__new__(api.SymmBuffer)
    b._device, b._lock = torch.device("cpu"), threading.Lock()
    b.group = SimpleNamespace(size=lambda: 2)
    b.num_experts, b.num_max_tokens_per_rank, b.num_topk = 6, 3, 2
    b.hidden, b.intermediate_hidden, b.max_recv_tokens = 8, 4, 16
    b.need_grad, b.ranks_per_node, b.gmm1_save_type = True, 0, "bf16"
    b.mma_type, b.save_dispatched_x = "bf16xbf16", True
    b._plan = b._plan_key = b._plan_bs = None
    b._runtime = object.__new__(api._MegaRuntime)
    b._runtime.closed = False
    b._runtime.ensure_alive = lambda: None
    b._runtime.native = SimpleNamespace(capacity=2 << 20)
    b._runtime.rank, b._runtime.world_size, b._runtime.device = 0, 2, 0
    b._runtime.stream = stream
    b._runtime.close = lambda: events.append("runtime close")
    result = balance.BalancedBF16Buffer.__new__(balance.BalancedBF16Buffer)
    result._buffer, result._balance, result.group = b, BalanceNative(), b.group
    result.rank, result.world_size = 0, 2
    result.num_experts, result.home_experts, result.replica_slots, result.physical_slots = 4, 2, 1, 3
    result.num_max_tokens_per_rank, result.num_topk = 3, 2
    result.hidden, result.intermediate_hidden, result.max_recv_tokens = 8, 4, 16
    result.need_grad, result.gmm1_save_type = True, "bf16"
    result.tile_rows, result.min_transfer_rows, result.min_gain_rows = 1, 1, 0
    result.gradient_return = "staged"
    result.fuse_shared_and_redispatch = False
    result.planner, result.dispatch_rebuilder = "tile", None
    result.last_plan, result._sequence = None, 0
    result._shared_exec_weights = None
    return result, events, snapshots, plans


def inputs(owner, *, dtype=torch.float32, gradients=(True, True, True, True), value=1):
    owner.x = torch.full((3, 8), value, dtype=torch.bfloat16, requires_grad=gradients[0])
    owner.topk_idx = torch.tensor([[0, 1], [0, 2], [0, 3]], dtype=torch.int32)
    owner.topk_weights = torch.full((3, 2), 0.5, dtype=dtype, requires_grad=gradients[1])
    w1 = torch.full((2, 8, 8), value, dtype=torch.bfloat16, requires_grad=gradients[2])
    w2 = torch.full((2, 8, 4), value, dtype=torch.bfloat16, requires_grad=gradients[3])
    return owner.x, owner.topk_weights, w1, w2


def call(owner, w1, w2, **kwargs):
    out = torch.empty((3, 8), dtype=torch.bfloat16)
    assert balance.balanced_bf16_mega_moe(out, w1, w2, owner, **kwargs) is None
    return out


@pytest.mark.parametrize("mode", ["bf16", "mxfp8", "none"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_owner_only_gradients_and_logical_inputs_survive(owner, mode, dtype):
    b, events, _, _ = owner
    b.gmm1_save_type = mode
    x, p, w1, w2 = inputs(b, dtype=dtype)
    logical_ids = b.topk_idx.clone()
    y = call(b, w1, w2)
    y.backward(torch.ones_like(y))
    assert torch.equal(x.grad, torch.ones_like(x))
    assert torch.equal(p.grad, torch.full_like(p, 2)) and p.grad.dtype == dtype
    assert torch.equal(w1.grad, torch.full_like(w1, 13))
    assert torch.equal(w2.grad, torch.full_like(w2, 24))
    assert torch.equal(logical_ids, b.topk_idx) and b.last_plan is not None
    assert events.index("publish") > next(i for i, e in enumerate(events) if e[:2] == ("check", "balanced execution buffers"))


@pytest.mark.parametrize("which", range(4))
def test_independent_requires_grad(owner, which):
    b, _, _, _ = owner
    tensors = inputs(b, gradients=tuple(i == which for i in range(4)))
    call(b, *tensors[2:]).sum().backward()
    assert [t.grad is not None for t in tensors] == [i == which for i in range(4)]


@pytest.mark.parametrize("gradient_return", ["staged", "tile"])
def test_separate_execution_weights_for_reverse_microbatch_backwards(owner, gradient_return):
    b, events, snapshots, _ = owner
    b.gradient_return = gradient_return
    graphs = []
    for value in (1, 2, 3):
        x, p, w1, w2 = inputs(b, value=value)
        b.topk_idx = (b.topk_idx + value - 1) % b.num_experts
        graphs.append((call(b, w1, w2), x, p, w1, w2))
    assert len(snapshots) == 3
    with_replicas = []
    for index in reversed(range(len(graphs))):
        y, x, p, w1, w2 = graphs[index]
        has_replicas = bool((snapshots[index][2][:, 2:] >= 0).any())
        if has_replicas:
            with_replicas.append(index)
        y.sum().backward()
        assert tuple(w1.grad.shape) == (2, 8, 8)
        assert torch.equal(w1.grad, torch.full_like(w1, 13 if has_replicas else 3))
        assert torch.equal(w2.grad, torch.full_like(w2, 24 if has_replicas else 4))
    assert [e[1] for e in events if isinstance(e, tuple) and e[0] == "backward"] == [2, 1, 0]
    if gradient_return == "tile":
        assert with_replicas
        assert [e[1] for e in events if isinstance(e, tuple) and e[0] == "tile"] == with_replicas
        assert not any(isinstance(e, tuple) and e[0] == "reduce" for e in events)


def test_gradient_accumulation_uses_original_parameters(owner):
    b, _, _, _ = owner
    x, p, w1, w2 = inputs(b)
    first, second = call(b, w1, w2), call(b, w1, w2)
    second.sum().backward()
    first.sum().backward()
    assert torch.equal(w1.grad, torch.full_like(w1, 26))
    assert torch.equal(w2.grad, torch.full_like(w2, 48))
    assert torch.equal(x.grad, torch.full_like(x, 2))


def test_parameter_update_is_rejected_before_backward_collective_kernel(owner):
    b, events, _, _ = owner
    _, _, w1, w2 = inputs(b)
    y = call(b, w1, w2)
    with torch.no_grad():
        w1.add_(1)
    with pytest.raises(ValueError, match="modified by an inplace operation"):
        y.sum().backward()
    assert not any(isinstance(e, tuple) and e[0] == "backward" for e in events)


def test_no_grad_keeps_training_semantics_without_graph(owner):
    b, events, _, _ = owner
    _, _, w1, w2 = inputs(b)
    with torch.no_grad():
        y = call(b, w1, w2)
    assert not y.requires_grad
    assert next(e for e in events if isinstance(e, tuple) and e[0] == "forward")[2] == "none"


@pytest.mark.parametrize("admitted", [True, False])
def test_planner_status_is_separate_from_shared_state(owner, monkeypatch, admitted):
    from contextlib import nullcontext

    b, events, _, _ = owner
    x, p, w1, w2 = inputs(b)
    sw1, sw2 = w1[:1], w2[:1]
    status = torch.tensor([1, 0], dtype=torch.int32)
    stream = object()
    b._planner_stream = stream
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(stream=lambda current: nullcontext() if current is stream else None),
        raising=False,
    )

    def check_status():
        events.append("read planner status")
        if not admitted:
            raise ValueError("planner rejected")

    def launch(*args, home_weights, planner_status):
        events.append("launch")
        assert planner_status is status and home_weights == [w1, w2]
        _, _, _, _, _, _, _, _, _, _, save_x, _, shared = args
        assert not save_x
        assert len(shared) == 4 and shared[0] is x and shared[1] is sw1 and shared[2] is sw2
        assert shared[3].shape == (2, x.shape[0], sw2.shape[2])
        return SimpleNamespace(counts=torch.zeros(3, dtype=torch.int32), saved_state=torch.empty(0))

    call = balance._BalancedCall(
        b.max_recv_tokens, 0, "bf16", True, (w1, w2, None, None),
        direct_home=True, online_plan=SimpleNamespace(_status_words=status, _check_status=check_status),
    )
    args = (b, SimpleNamespace(forward=launch), call, b.topk_idx, None, x, p,
            w1, w2, torch.empty_like(x), (sw1, sw2))
    previous = torch.tensor([3])
    b._last_counts = (previous, None)
    if admitted:
        autograd.forward_call(*args)
        assert b.last_counts.numel() == 3
    else:
        with pytest.raises(ValueError, match="planner rejected"):
            autograd.forward_call(*args)
        assert torch.equal(b.last_counts, previous)
    assert events == ["launch", "read planner status"]


def test_identity_skips_replica_publication_and_owner_reduction(owner):
    from deep_ep_experimental.megamoe import identity_plan

    b, events, _, _ = owner
    _, _, w1, w2 = inputs(b)
    plan = identity_plan([[3, 1, 1, 1]] * 2, home_experts=2, replica_slots=1, max_recv_tokens=16)
    y = call(b, w1, w2, plan=plan)
    y.sum().backward()
    assert "publish" not in events
    assert not any(isinstance(e, tuple) and e[0] == "reduce" for e in events)
    assert torch.equal(w1.grad, torch.full_like(w1, 3))
    assert torch.equal(w2.grad, torch.full_like(w2, 4))


@pytest.mark.parametrize("bad", ["duplicate", "range", "probability", "layout", "stale_plan"])
def test_bad_routes_and_parameters_fail_before_weight_publication(owner, bad):
    b, events, _, _ = owner
    _, _, w1, w2 = inputs(b)
    plan = None
    if bad == "duplicate":
        b.topk_idx[0, 1] = 0
    elif bad == "range":
        b.topk_idx[0, 1] = 4
    elif bad == "probability":
        b.topk_weights = torch.full_like(b.topk_weights, float("nan"))
    elif bad == "layout":
        w2 = w2.transpose(1, 2).contiguous()
    else:
        plan = b.make_plan()
        b.topk_idx[0, 0] = 2
    with pytest.raises(ValueError):
        call(b, w1, w2, plan=plan)
    assert "publish" not in events


def test_destroy_releases_native_borrow_after_runtime(owner):
    b, events, _, _ = owner
    inputs(b)
    b.destroy()
    assert events[-2:] == ["runtime close", "balance close"]
    assert b.x is b.topk_idx is b.topk_weights is None


def test_constructor_rejects_inference_semantics_before_native_allocation(monkeypatch):
    def check(group, stage, error, signature=None):
        if error:
            raise ValueError(error)

    monkeypatch.setattr(balance, "collective_check", check)
    group = StoreGroup(None, 0, 2, prefix="test")
    with pytest.raises(ValueError, match="requires need_grad=True"):
        balance.BalancedBF16Buffer(group, 4, 3, 2, 256, 256, replica_slots=1, max_recv_tokens=12, need_grad=False)

@pytest.mark.parametrize(
    ("options", "replica_slots", "reserve"),
    [({}, 1, False), ({"replica_weight_udma": True}, 1, True), ({"replica_weight_udma": True}, 0, False)],
    ids=["mte-by-default", "explicit-get", "no-replica-slots"],
)
def test_replica_weight_get_only_reserves_queues_when_requested(monkeypatch, options, replica_slots, reserve):
    class SymmBufferReached(Exception):
        pass

    def symm_buffer(*args, **kwargs):
        assert kwargs["udma_stages"] is None
        assert kwargs["_reserve_replica_weight_qps"] is reserve
        raise SymmBufferReached

    def check(group, stage, error, signature=None):
        assert error is None
        assert signature[-2:] == (None, options.get("replica_weight_udma", False))

    native = SimpleNamespace(balance_protocol=4, bf16_balance_buffer_size=lambda *args: 0)
    monkeypatch.setattr(balance, "collective_check", check)
    monkeypatch.setattr(api, "_extension", lambda: native)
    monkeypatch.setattr(api, "SymmBuffer", symm_buffer)
    group = StoreGroup(None, 0, 2, prefix="test")
    with pytest.raises(SymmBufferReached):
        balance.BalancedBF16Buffer(group, 4, 3, 2, 256, 256, replica_slots=replica_slots, max_recv_tokens=12, **options)


@pytest.mark.parametrize(("gradient_return", "restore"), [("staged", True), ("tile", False)])
def test_zero_copy_requires_tile_return_and_in_kernel_restore(monkeypatch, gradient_return, restore):
    def check(group, stage, error, signature=None):
        if error:
            raise ValueError(error)

    monkeypatch.setattr(balance, "collective_check", check)
    group = StoreGroup(None, 0, 8, prefix="test")
    with pytest.raises(ValueError, match="requires gradient_return='tile' and in_kernel_backward_restore=True"):
        balance.BalancedBF16Buffer(
            group, 64, 3, 2, 256, 256, replica_slots=8, max_recv_tokens=12,
            zero_copy_home_weights=True, external_vmm_buffers=(object(),),
            gradient_return=gradient_return, in_kernel_backward_restore=restore,
        )


@pytest.mark.parametrize("ep", [16, 32, 64])
def test_large_ep_requires_capable_wheel_and_checks_planner(monkeypatch, ep):
    def check(group, stage, error, signature=None):
        if error:
            raise ValueError(error)

    class NativeSizingReached(Exception):
        pass

    def size(world, hidden, intermediate, home, replicas):
        assert (world, hidden, intermediate, home, replicas) == (ep, 256, 256, 64 // ep, 64 // ep)
        raise NativeSizingReached

    native = SimpleNamespace(balance_protocol=4, bf16_balance_buffer_size=size)
    monkeypatch.setattr(balance, "collective_check", check)
    monkeypatch.setattr(api, "_extension", lambda: native)
    group = StoreGroup(None, 0, ep, prefix="test")
    kwargs = dict(replica_slots=64 // ep, max_recv_tokens=12)
    with pytest.raises(ValueError, match=f"EP{ep} needs the large-EP MegaMoE wheel"):
        balance.BalancedBF16Buffer(group, 64, 3, 2, 256, 256, **kwargs)
    native.max_balance_ep_ranks = 64
    with pytest.raises(NativeSizingReached):
        balance.BalancedBF16Buffer(group, 64, 3, 2, 256, 256, **kwargs)
    with pytest.raises(ValueError, match=r"MoonEP\+ requires EP8"):
        balance.BalancedBF16Buffer(group, 64, 3, 2, 256, 256, planner="moonep_rank", **kwargs)
    if ep == 16:
        with pytest.raises(ValueError, match="proportional planner requires"):
            balance.BalancedBF16Buffer(group, 64, 3, 2, 256, 256, planner="moonep_rank_proportional", **kwargs)
    else:
        with pytest.raises(ValueError, match="rebuild the wheel"):
            balance.BalancedBF16Buffer(group, 64, 3, 2, 256, 256, planner="moonep_rank_proportional", **kwargs)
        native.rank_window_size = lambda world, home: 0
        with pytest.raises(NativeSizingReached):
            balance.BalancedBF16Buffer(group, 64, 3, 2, 256, 256, planner="moonep_rank_proportional", **kwargs)


def test_rebuild_uses_microbatch_physical_ids(owner):
    b, _, _, _ = owner
    b._buffer.save_dispatched_x = False
    pending = []
    seen = []
    for i in range(2):
        x, _, w1, w2 = inputs(b, value=i + 1)
        if i:
            b.topk_idx = (b.topk_idx + 1) % b.num_experts
        def rebuild(ids, batch=i):
            seen.append((batch, ids.clone()))
            return torch.zeros(1, dtype=torch.uint8)
        b.dispatch_rebuilder = rebuild
        y = call(b, w1, w2)
        physical = balance.remap_routes_device(b.topk_idx, b.last_plan, b.rank)
        pending.append((y, physical))
    b.dispatch_rebuilder = None
    for y, _ in reversed(pending):
        y.backward(torch.ones_like(y))
    assert [batch for batch, _ in seen] == [1, 0]
    for i, ids in seen:
        assert torch.equal(ids, pending[i][1])


@pytest.mark.parametrize("online", [False, True], ids=["fixed", "online"])
@pytest.mark.parametrize("via_data", [False, True], ids=["inplace", "data"])
def test_plan_diagnostics_cannot_change_saved_backward(owner, monkeypatch, online, via_data):
    b, _, _, _ = owner
    b._buffer.save_dispatched_x = False
    seen, queued = [], []

    def native_plan_outputs(ids):
        mapping = torch.from_numpy(fixed.physical_to_logical.copy())
        status = (mapping[:, b.home_experts :] >= 0).any(dim=1).int()
        return balance.remap_routes_device(ids, fixed, b.rank), mapping, status

    if online:
        extension = api._extension()
        extension.bf16_forward_schedule = 0
        monkeypatch.setattr(api, "_extension", lambda: extension)
        b.planner = "moonep_rank"
        b._balance.rank_outputs = native_plan_outputs
        b._balance.rank_plan = lambda *args, **kwargs: None
        b._balance.rank_control = lambda *args: torch.zeros((), dtype=torch.int32)

    def overwrite(tensor):
        target = tensor.data if via_data else tensor
        target.fill_(-7)

    for batch in range(2):
        x, p, w1, w2 = inputs(b, value=batch + 1)
        b.topk_idx = (b.topk_idx + batch) % b.num_experts
        counts = torch.bincount(b.topk_idx.flatten(), minlength=b.num_experts)
        fixed = balance.plan_expert_balance(
            counts.repeat(b.world_size, 1).numpy(),
            home_experts=b.home_experts,
            replica_slots=b.replica_slots,
            max_recv_tokens=b.max_recv_tokens,
            tile_rows=b.tile_rows,
            min_transfer_rows=b.min_transfer_rows,
        )
        physical = balance.remap_routes_device(b.topk_idx, fixed, b.rank)

        def rebuild(ids, batch=batch):
            seen.append((batch, ids.clone()))
            return torch.zeros(1, dtype=torch.uint8)

        b.dispatch_rebuilder = rebuild
        y = call(b, w1, w2, plan=None if online else fixed)
        queued.append((y, x, p, w1, w2, physical))
        diagnostics = b.last_plan
        if online:
            values = (diagnostics.physical_ids, diagnostics.mapping, diagnostics.status_words, diagnostics._work)
            expected = [value.clone() for value in values]
            for value in values:
                overwrite(value)
            copies = (diagnostics.physical_ids, diagnostics.mapping, diagnostics.status_words, diagnostics._work)
            for value, original in zip(copies, expected, strict=True):
                assert torch.equal(value, original)
        else:
            assert diagnostics is fixed
            assert not diagnostics.physical_to_logical.flags.writeable
        counts = b.last_counts.clone()
        overwrite(b.last_counts)
        assert torch.equal(b.last_counts, counts)

    for y, x, p, w1, w2, _ in reversed(queued):
        y.sum().backward()
        assert all(tensor.grad is not None for tensor in (x, p, w1, w2))
    assert [batch for batch, _ in seen] == [1, 0]
    for batch, ids in seen:
        assert torch.equal(ids, queued[batch][-1])


def test_fused_replay_owns_shared_inputs_per_microbatch(owner):
    b, events, _, _ = owner
    b.fuse_shared_and_redispatch = True
    b._buffer.save_dispatched_x = False
    b.gradient_return = "tile"
    sw1 = torch.ones((1, 128, 8), dtype=torch.bfloat16, requires_grad=True)
    sw2 = torch.ones((1, 8, 64), dtype=torch.bfloat16, requires_grad=True)
    outputs = []
    for value in (1, 2, 3):
        _, _, w1, w2 = inputs(b, value=value)
        outputs.append(call(b, w1, w2, shared_l1_weights=sw1, shared_l2_weights=sw2))
    for y in reversed(outputs):
        y.backward(torch.ones_like(y))
    assert [entry[1] for entry in events if isinstance(entry, tuple) and entry[0] == "replay"] == [3, 2, 1]
    assert torch.equal(sw1.grad, torch.full_like(sw1, 93))
    assert torch.equal(sw2.grad, torch.full_like(sw2, 96))
