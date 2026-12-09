# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api
from api_test_support import Tensor, quantized_backend as quantized_backend, weights
from deep_ep_experimental.megamoe.validation import collective_check


@pytest.mark.parametrize("mma_type", ["bf16xbf16", "fp8xfp8"])
def test_inference_combine_transport(backend, mma_type):
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    backend.ext.training_udma_qps = Mock(return_value=32)
    kwargs = {"mma_type": mma_type, "need_grad": False}
    if mma_type == "bf16xbf16":
        kwargs["max_recv_tokens"] = 34
    args = (backend.buffer.group, 4, 17, 2, 1024, 256)
    for engine, mask in ((None, 0), ("mte", 0), ("udma", 2)):
        buf = api.SymmBuffer(*args, forward_combine=engine, **kwargs)
        try:
            assert buf._udma_stages == mask
            assert buf.ranks_per_node == 0
        finally:
            buf.destroy()
    with pytest.raises(ValueError, match="backward stages require training"):
        api.SymmBuffer(*args, backward_combine="udma", **kwargs)


@pytest.mark.parametrize(
    "world,ranks_per_node,expected",
    [(2, 0, 0), (2, 1, 1), (2, 2, 2), (8, None, 8), (32, None, 8), (64, None, 8), (128, None, 8),
     (32, 0, 0), (32, 4, 4)],
)
def test_w8a8_backward_plan_receives_buffer_topology(backend, monkeypatch, world, ranks_per_node, expected):
    def gather(output, value, **kwargs):
        output[:] = [value] * world

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    backend.dist.get_world_size = lambda _: world
    backend.dist.all_gather_object = gather
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.W8A8BackwardPlan = Mock()
    group = backend.buffer.group
    topology = {} if ranks_per_node is None else {"ranks_per_node": ranks_per_node}
    buffer = api.SymmBuffer(
        group, world * 2, 17, 2, 1024, 256, mma_type="fp8xfp8", need_grad=True, **topology
    )
    try:
        assert buffer.ranks_per_node == expected
        buffer._runtime.world_size = world
        buffer._prepare_w8a8_backward(buffer.x)
        assert backend.ext.W8A8BackwardPlan.call_args.args[-1] == expected
    finally:
        buffer.destroy()


@pytest.mark.parametrize(
    "world, udma, stage_override, expected_mask",
    [
        (32, True, None, 31),
        (64, True, None, 31),
        (64, False, None, 0),
        (64, True, "mte", 30),
    ],
)
def test_w8a8_training_transport_default(backend, world, udma, stage_override, expected_mask):
    def gather(output, value, **kwargs):
        output[:] = [value] * world

    backend.dist.get_world_size = lambda _: world
    backend.dist.all_gather_object = gather
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_default_udma_stages = 31
    if udma:
        backend.ext.training_udma_qps = Mock(return_value=32)

    buffer = api.SymmBuffer(
        backend.buffer.group, world * 8, 17, 8, 7168, 2560, mma_type="fp8xfp8", need_grad=True,
        forward_dispatch=stage_override, save_dispatched_x=False,
    )
    try:
        assert buffer._udma_stages == expected_mask
    finally:
        buffer.destroy()


@pytest.mark.parametrize("flexbal", [False, True])
@pytest.mark.parametrize("buffered", [False, True])
def test_w8a8_entry_selects_flexbal_only_when_enabled(backend, monkeypatch, flexbal, buffered):
    run_upstream, run_flexbal = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe._w8a8", SimpleNamespace(run=run_upstream))
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe._w8a8_flexbal", SimpleNamespace(run=run_flexbal))
    buffer = backend.buffer
    x = Tensor(np.zeros((2, buffer.hidden)), "bfloat16")
    y = Tensor(np.zeros_like(x.data), "bfloat16")
    ids = Tensor(np.zeros((2, buffer.num_topk)), "int32")
    probs = Tensor(np.ones_like(ids.data), "float32")
    with monkeypatch.context() as patch:
        patch.setattr(buffer, "_w8a8_training", True)
        patch.setattr(buffer, "flexbal", flexbal)
        if buffered:
            api.fp8_fp4_mega_moe(y, None, None, buffer, x=x)
        else:
            api.mega_moe(x, ids, probs, None, None, buffer, out=y)

    expected, other = (run_flexbal, run_upstream) if flexbal else (run_upstream, run_flexbal)
    expected.assert_called_once()
    assert expected.call_args.args[0] is y
    assert expected.call_args.args[1] is x
    other.assert_not_called()


@pytest.mark.parametrize(
    "world,ranks_per_node,expected",
    [(2, None, 2), (3, 1, 1), (4, None, 4), (8, 8, 8), (9, None, 0),
     (16, 8, 8), (32, 8, 8), (64, 8, 8), (128, 8, 8)],
)
@pytest.mark.parametrize("fused", [False, True])
def test_w8a8_flexbal_uses_the_group_world_size(backend, monkeypatch, world, ranks_per_node, expected, fused):
    import torch

    def gather(output, value, **kwargs):
        output[:] = [value] * world

    backend.dist.get_world_size = lambda _: world
    backend.dist.all_gather_object = gather
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_default_udma_stages = 31
    backend.ext.training_udma_qps = Mock(return_value=32)
    backend.ext.w8a8_balance_protocol = 4
    backend.ext.bf16_balance_buffer_size = Mock(return_value=2 << 20)
    backend.ext.rank_planner_window_size = Mock(return_value=8192)
    backend.ext.BalancePlan = Mock()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Stream=Mock()), raising=False)
    runtime = api._MegaRuntime

    class Runtime(runtime):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rank = world - 1

    monkeypatch.setattr(api, "_MegaRuntime", Runtime)
    buffer = api.SymmBuffer(
        backend.buffer.group, world * 3, 17, 2, 1024, 256, mma_type="fp8xfp8", need_grad=True,
        ranks_per_node=ranks_per_node, flexbal=True, flexbal_proportional=True, max_recv_tokens=64,
        num_shared_experts=int(fused), fuse_shared_and_redispatch=fused,
    )
    try:
        assert buffer.ranks_per_node == expected
        backend.ext.rank_planner_window_size.assert_called_once_with(world, 3)
        backend.ext.bf16_balance_buffer_size.assert_called_once_with(world, 1024, 256, 3, 3)
        backend.ext.w8a8_training_buffer_size.assert_called_once_with(world, 6, 17, 2, 1024, False)
        assert backend.ext.BalancePlan.call_args.args[3:5] == (world - 1, world)
        buffer._balance.enable_rank_planner.assert_called_once()
        assert buffer._udma_stages == 31 and buffer._w8a8_standalone
        assert buffer._udma_replica_pipeline is fused
    finally:
        buffer.destroy()


@pytest.fixture
def w8a8_ep64(backend):
    def gather(output, value, **kwargs):
        output[:] = [value] * 64

    backend.dist.get_world_size = lambda _: 64
    backend.dist.all_gather_object = Mock(side_effect=gather)
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_default_udma_stages = 31
    backend.ext.training_udma_qps = Mock(return_value=32)
    backend.ext.W8A8BackwardPlan = Mock()

    def buffer(**overrides):
        options = dict(mma_type="fp8xfp8", need_grad=True, ranks_per_node=8, save_dispatched_x=False)
        options.update(overrides)
        return api.SymmBuffer(backend.buffer.group, 64 * 4, 17, 8, 7168, 2560, **options)

    return buffer


def test_w8a8_backward_dispatch_qp_weights_are_rank_local(backend, w8a8_ep64):
    signatures = []
    for qp_weights in (None, (3, 1) * 16, (1, 3) * 16):
        backend.dist.all_gather_object.reset_mock()
        options = {} if qp_weights is None else {"backward_dispatch_qp_weights": qp_weights}
        buffer = w8a8_ep64(**options)
        try:
            configuration = backend.dist.all_gather_object.call_args_list[0].args[1]
            assert configuration[0] is None
            signatures.append(configuration[1])
            buffer._runtime.world_size = 64
            buffer._prepare_w8a8_backward(buffer.x)
            expected = {} if qp_weights is None else {"dispatch_qp_weights": qp_weights}
            assert backend.ext.W8A8BackwardPlan.call_args.kwargs == expected
        finally:
            buffer.destroy()
    assert signatures[0] == signatures[1] == signatures[2]


def _qp_route(peer, qp, plane, ports):
    return (
        f'UDMA route selected, myRank 0, targetRank {peer}, routeIdx {qp}, '
        f'netType 1, netLayer 1, netInstanceId "pod", planeId "{plane}", portCount {ports},\n'
    ).encode()


@pytest.mark.parametrize("capture, expected", [
    ("complete", (3, 1) * 16),
    ("uneven", (63,) * 8 + (11,) * 21 + (63,) * 3),
    ("conflict", ()),
    ("missing", ()),
    ("equal", ()),
    ("port-weighted", ()),
])
def test_auto_qp_weights_use_only_current_runtime_routes(backend, w8a8_ep64, monkeypatch, tmp_path, capture, expected):
    monkeypatch.setenv("SHMEM_LOG_PATH", str(tmp_path))
    monkeypatch.setenv("SHMEM_LOG_TO_STDOUT", "0")
    log = tmp_path / f"aclshmem_{os.getpid()}_20261206000000.log"
    log.write_bytes(_qp_route(8, 0, "old", 99))
    runtime = api._MegaRuntime

    class Runtime(runtime):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rank, self.world_size = 0, 64
            with log.open("ab") as output:
                for peer in range(8, 64):
                    for qp in range(32):
                        if capture == "missing" and (peer, qp) == (63, 31):
                            continue
                        if capture == "port-weighted":
                            narrow = qp % 4 == 3
                        else:
                            narrow = (8 <= qp < 29) if capture == "uneven" else qp % 2
                        ports = 2 if narrow or capture == "equal" else 6
                        output.write(_qp_route(peer, qp, int(narrow), ports))
                if capture == "conflict":
                    output.write(_qp_route(8, 0, "conflict", 1))

    monkeypatch.setattr(api, "_MegaRuntime", Runtime)
    buffer = w8a8_ep64(backward_dispatch_qp_weights="auto")
    try:
        buffer._prepare_w8a8_backward(buffer.x)
        assert backend.ext.W8A8BackwardPlan.call_args.kwargs == (
            {"dispatch_qp_weights": expected} if expected else {}
        )
    finally:
        buffer.destroy()


@pytest.mark.parametrize(
    "qp_weights, overrides, message",
    [
        ((3, 1), {}, "one weight per local QP"),
        ((3, 1) * 16, {"backward_dispatch": "mte"}, "UDMA dY Dispatch"),
        ((3, 1) * 16, {"ranks_per_node": 0}, "multi-node EP group"),
        ((0,) * 32, {}, "backward_dispatch_qp_weights entry"),
        ((256,) * 32, {}, "backward_dispatch_qp_weights entry"),
        ((True,) * 32, {}, "backward_dispatch_qp_weights entry"),
    ],
)
def test_w8a8_backward_dispatch_qp_weights_validation(backend, w8a8_ep64, qp_weights, overrides, message):
    with pytest.raises(ValueError, match=message):
        w8a8_ep64(backward_dispatch_qp_weights=qp_weights, **overrides)
    backend.ext.W8A8BackwardPlan.assert_not_called()
    backend.ext.w8a8_training_buffer_size.assert_not_called()


def test_output_and_stats_aliases_rejected_before_launch(backend):
    b = backend.buffer
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    with pytest.raises(ValueError, match="alias"):
        api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=b.topk_idx[0])
    with pytest.raises(ValueError, match="overlap"):
        api.fp8_fp4_mega_moe(y, *weights(), b, x=y)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


@pytest.mark.parametrize("bad", [-1, 4, 0])
def test_collective_routing_preflight_rejects_bad_ids(backend, bad):
    backend.buffer.topk_idx.data[0, 1] = bad
    with pytest.raises(ValueError, match="rank=0.*token=0"):
        backend.buffer.validate_inputs(17)


def test_collective_remote_error_and_bs_mismatch(backend):
    def mismatched(output, value, **kwargs):
        output[:] = [value, (None, 96)]

    backend.dist.all_gather_object = mismatched
    with pytest.raises(ValueError, match="ranks disagree.*rank=1: 96"):
        collective_check(backend.buffer.group, "prepare", None, 17)

    def failed(output, value, **kwargs):
        output[:] = [value, ("out of memory", 17)]

    backend.dist.all_gather_object = failed
    with pytest.raises(ValueError, match="rank=1: out of memory"):
        collective_check(backend.buffer.group, "prepare", None, 17)


def test_timer_disabled_and_destroyed_buffer_fail_explicitly(backend):
    backend.ext.timer_enabled = False
    with pytest.raises(RuntimeError, match="DEEPEP_MEGAMOE_TIMER"):
        backend.buffer.allocate_timer()
    backend.buffer.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), *weights(), backend.buffer)


def test_fp8_weights_remain_nd_without_fp4_format_cast(backend):
    pair = (Tensor(np.zeros((1, 128, 128)), "float8_e4m3fn"), Tensor(np.full((1, 128, 2, 2), 127), "float8_e8m0fnu"))
    for weight, scale in api.transform_weights_for_mega_moe(pair, pair):
        assert weight is pair[0]
        np.testing.assert_array_equal(scale.data, pair[1].data)
    assert not any(isinstance(event, tuple) and event[0] == "format_cast" for event in backend.events)


@pytest.mark.parametrize("legacy", [False, True])
def test_fp8_inference_passes_both_weight_layouts_without_a_copy(backend, legacy):
    def pair(n, k):
        shape = (2, k, n) if legacy else (2, n, k)
        return (
            Tensor(np.zeros(shape), "float8_e4m3fn"),
            Tensor(np.full((2, n, k // 64, 2), 127), "float8_e8m0fnu"),
        )

    w1, w2 = pair(512, 1024), pair(1024, 256)
    p1, p2 = api.transform_weights_for_mega_moe(w1, w2)
    group = backend.buffer.group
    buf = api.SymmBuffer(group, 4, 17, 2, 1024, 256, mma_type="fp8xfp8")
    try:
        y = Tensor(np.zeros((17, 1024)), "bfloat16")
        buf._plan = None
        buf.prepare(17)
        native_forward = Mock(return_value=(y, Tensor([2, 3], "int32")))
        buf._plan.forward = native_forward
        api.fp8_fp4_mega_moe(y, p1, p2, buf)
        passed = native_forward.call_args.args
        assert passed[4] is w1[0] and passed[5] is w2[0]
        assert passed[6] is p1[1] and passed[7] is p2[1]
        mixed = Tensor(w2[0].data.swapaxes(-1, -2).copy(), "float8_e4m3fn")
        with pytest.raises(ValueError, match="Routed weights must use"):
            api.fp8_fp4_mega_moe(y, p1, (mixed, w2[1]), buf)
    finally:
        buf.destroy()


def test_store_group_public_configuration_and_prepare_without_process_group(backend, monkeypatch):
    from deep_ep._store import StoreGroup

    stages = []
    group = StoreGroup(None, 0, 2, prefix="api-test")

    def gather(value, stage):
        stages.append(stage)
        return [value, value]

    group.all_gather = gather

    def forbidden(*args, **kwargs):
        pytest.fail("Store API accessed a ProcessGroup")

    monkeypatch.setattr(backend.dist, "get_world_size", forbidden)
    monkeypatch.setattr(backend.dist, "all_gather_object", forbidden)
    buffer = api.SymmBuffer(group, 4, 17, 2, 1024, 256)
    buffer.topk_idx.data[:] = [0, 1]
    buffer.topk_weights.data[:] = [0.4, 0.6]
    buffer.validate_inputs(17)
    buffer.prepare(17)
    buffer.destroy()
    assert stages == [
        "check:configuration",
        "check:input allocation",
        "check:input preflight",
        "check:prepare",
        "check:prepare BS=17",
    ]


def test_store_group_ep256_with_eight_bf16_experts_per_rank(backend, monkeypatch):
    group = api.StoreGroup(None, 255, 256, prefix="ep256", bf16=True)
    monkeypatch.setattr(group, "all_gather", lambda value, stage: [value] * group.size())
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    options = dict(mma_type="bf16xbf16", need_grad=True, max_recv_tokens=128)
    with pytest.raises(ValueError, match="num_experts"):
        api.SymmBuffer(group, 256 * 9, 17, 2, 1024, 256, **options)
    for mma_type in ("fp8xfp4", "fp8xfp8"):
        with pytest.raises(ValueError, match="world_size"):
            api.SymmBuffer(group, 256 * 8, 17, 2, 1024, 256, mma_type=mma_type)
    buf = api.SymmBuffer(group, 256 * 8, 17, 2, 1024, 256, **options)
    try:
        backend.ext.bf16_buffer_size.assert_called_once_with(17, 1024, 256, 2, 256, 8, 128, True)
    finally:
        buf.destroy()


def test_non_finite_route_weights_and_bad_capacity_fail_before_launch(backend):
    backend.buffer.topk_weights.data[2, 0] = np.nan
    with pytest.raises(ValueError, match="token=2.*finite"):
        backend.buffer.validate_inputs(17)
    with pytest.raises(ValueError, match="prepare.*BS"):
        backend.buffer.prepare(18)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


def test_plan_allocation_failure_is_collective_and_retryable(backend):
    plan_type = backend.ext.Plan

    def fail(*args):
        raise RuntimeError("workspace allocation failed")

    backend.ext.Plan = fail
    with pytest.raises(ValueError, match="rank=0: workspace allocation failed"):
        backend.buffer.prepare(17)
    assert backend.buffer._plan is None and backend.buffer._plan_bs is None
    backend.ext.Plan = plan_type
    backend.buffer.prepare(17)
    assert backend.buffer._plan_bs == 17


@pytest.mark.parametrize("need_grad,capacity", [(False, None), (False, 80), (True, 80), (True, None)])
def test_bf16_receive_capacity(backend, need_grad, capacity):
    args = (backend.buffer.group, 8, 17, 3, 1024, 256)
    backend.ext.bf16_enabled = True
    backend.ext._inference_max_recv_tokens = Mock(return_value=102)
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    options = {} if capacity is None else {"max_recv_tokens": capacity}
    if need_grad:
        options["ranks_per_node"] = 0
    if need_grad and capacity is None:
        with pytest.raises(ValueError, match="max_recv_tokens"):
            api.SymmBuffer(*args, mma_type="bf16xbf16", need_grad=True, **options)
        backend.ext._inference_max_recv_tokens.assert_not_called()
        backend.ext.bf16_buffer_size.assert_not_called()
        return

    buf = api.SymmBuffer(*args, mma_type="bf16xbf16", need_grad=need_grad, **options)
    try:
        if capacity is None:
            backend.ext._inference_max_recv_tokens.assert_called_once_with(17, 2, 3, 4)
            assert buf.max_recv_tokens == 102
        else:
            backend.ext._inference_max_recv_tokens.assert_not_called()
            assert buf.max_recv_tokens == capacity
        backend.ext.bf16_buffer_size.assert_called_once_with(17, 1024, 256, 3, 2, 4, buf.max_recv_tokens, need_grad)
    finally:
        buf.destroy()


@pytest.mark.parametrize("override,mask,topology", [(None, 31, 8), ("mte", 27, 0)])
def test_bf16_training_release_defaults(backend, monkeypatch, override, mask, topology):
    def gather(output, value, **kwargs):
        output[:] = [value] * 32

    backend.dist.get_world_size = lambda _: 32
    backend.dist.all_gather_object = gather
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    backend.ext.bf16_default_udma_stages = 31
    backend.ext.training_udma_qps = Mock(return_value=32)
    runtime = Mock(side_effect=api._MegaRuntime)
    monkeypatch.setattr(api, "_MegaRuntime", runtime)
    options = {} if override is None else {"backward_redispatch": override, "ranks_per_node": topology}
    buffer = api.SymmBuffer(
        backend.buffer.group, 64, 17, 2, 1024, 256, mma_type="bf16xbf16",
        need_grad=True, max_recv_tokens=80, **options,
    )
    try:
        assert buffer.ranks_per_node == topology
        assert buffer._udma_stages == mask
        assert runtime.call_args.kwargs["bf16_training"] is True
        assert runtime.call_args.kwargs["udma_qps"] == 32
    finally:
        buffer.destroy()
