# Copyright (c) 2026, Lu Lu

from collections import Counter, defaultdict
from itertools import product
from contextlib import contextmanager
from types import SimpleNamespace

import importlib
import sys
import threading
import pytest

torch = pytest.importorskip("torch")

reference = importlib.import_module("experiments.megamoe.tests.w8a8.training_reference")


def test_grouped_timings_pair_backward_scopes_with_their_forward_microbatch():
    from experiments.megamoe.tests.w8a8.flexbal_grouped_timing import record_group_samples

    samples = defaultdict(list)
    for base in (0, 100):
        forward = [base + t for t in (1, 2, 3)]
        backward = {
            "backward": [base + t for t in (30, 20, 10)],
            "native_backward": [base + t for t in (29, 18, 7)],
            "redispatch": [3, 2, 1],
        }
        record_group_samples(samples, forward, backward)
    assert samples["forward"] == [1, 2, 3, 101, 102, 103]
    assert samples["backward"] == [10, 20, 30, 110, 120, 130]
    assert samples["complete"] == [11, 22, 33, 211, 222, 233]
    assert samples["native_backward"] == [7, 18, 29, 107, 118, 129]
    assert samples["redispatch"] == [1, 2, 3, 1, 2, 3]


def test_flexbal_native_bytes_and_legacy_shared_projection(monkeypatch):
    from experiments.megamoe.tests.w8a8 import flexbal_reference

    monkeypatch.setattr(flexbal_reference, "_CHUNK_ELEMENTS", 2)
    check_outputs = flexbal_reference.check_outputs
    validation_passed = flexbal_reference.validation_passed
    expected = torch.tensor([[1., 2.], [3., 0.], [4., 5.]], dtype=torch.bfloat16).T
    actual = expected.contiguous()
    check = check_outputs({"dw1": actual}, {"dw1": expected})
    assert check["bitwise_equal"]["dw1"]
    assert check["output_layout"]["dw1"]["actual"] == {
        "shape": [2, 3], "dtype": "torch.bfloat16", "nbytes": 12,
    }
    assert not check_outputs({"dw1": actual.reshape(3, 2)}, {"dw1": expected})["bitwise_equal"]["dw1"]

    fp32 = actual.float()
    fp32[0, 0] = 1.003
    assert torch.equal(fp32.bfloat16(), expected)
    check = check_outputs({"dw1": fp32}, {"dw1": expected.float()})
    assert not check["bitwise_equal"]["dw1"]
    assert check["mismatch"]["dw1"]["elements"] == 1
    assert check["mismatch"]["dw1"]["first_flat_index"] == 0
    check = check_outputs({"dw1": fp32}, {"dw1": expected})
    assert not validation_passed(check)
    assert check["mismatch"]["dw1"]["max_abs"] == pytest.approx(0.003, abs=1e-7)
    check = check_outputs({"shared_dw1": fp32}, {"shared_dw1": expected}, legacy_shared_bf16=True)
    assert not check["bitwise_equal"]["shared_dw1"]
    assert check["legacy_shared_bf16_bitwise_equal"]["shared_dw1"]
    assert validation_passed(check)
    assert not validation_passed(check_outputs({"shared_dw1": fp32}, {"shared_dw1": expected}))

    actual[1, 1] = -0.
    check = check_outputs({"dw1": actual}, {"dw1": expected})
    mismatch = check["mismatch"]["dw1"]
    assert not validation_passed(check)
    assert mismatch["elements"] == 1
    assert mismatch["first_flat_index"] == 4
    assert mismatch["max_abs"] == 0
    singleton = torch.arange(8, dtype=torch.float32)[::2][-1:]
    assert singleton.is_contiguous() and singleton.stride() == (2,)
    check = check_outputs({"dw1": singleton}, {"dw1": torch.tensor([6.])})
    assert check["bitwise_equal"]["dw1"]


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
def test_flexbal_fixed_reference_is_native_and_reuses_fp32(grad_dtype):
    from experiments.megamoe.tests.w8a8.flexbal_reference import compare_home_gradients

    canonical = torch.ones(2, 3, 2)
    actual = {name: canonical.to(grad_dtype).transpose(-1, -2) for name in ("dw1", "dw2")}
    calls = []

    def fixed_reference(index, dtype):
        calls.append((index, dtype))
        value = (canonical[index:index + 1] * 1.003).to(dtype)
        return {"dw1": value, "dw2": value}

    same, fp32 = compare_home_gradients(actual, fixed_reference, 4, {5}, grad_dtype, transposed=True)
    dtypes = [torch.bfloat16, torch.float32] if grad_dtype == torch.bfloat16 else [torch.float32]
    assert calls == [(index, dtype) for index in range(2) for dtype in dtypes]
    assert [expert["split"] for expert in fp32["dw1"]] == [False, True]
    metrics = fp32["dw2"][1]
    assert metrics["expert"] == 5
    assert metrics["max_abs"] == pytest.approx(0.003, abs=1e-7)
    assert metrics["mean_abs"] == metrics["max_abs"]
    assert metrics["relative_l2"] == pytest.approx(0.003 / 1.003, abs=1e-7)
    assert metrics["cosine"] == pytest.approx(1)
    if grad_dtype == torch.bfloat16:
        assert same["dw1"][1]["max_abs"] == 0
    else:
        assert same is fp32


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
def test_flexbal_owner_gradients_add_replica_bytes_in_rank_order(monkeypatch, grad_dtype):
    import numpy as np
    from deep_ep_experimental.megamoe.balancing_plan import plan_from_quota
    from experiments.megamoe.tests.w8a8 import flexbal_reference

    quota = np.zeros((4, 8, 4), dtype=np.int32)
    quota[0, 0, [0, 1, 3]] = 1
    quota[0, 1, 0] = 1
    copies = np.array([[-1], [0], [-1], [0]], dtype=np.int32)
    plan = plan_from_quota(quota.sum(axis=2), copies, quota, home_experts=2, max_recv_tokens=4)
    got = []

    def receive(bytes_, src, group):
        got.append(src)
        values = {1: 0.125, 3: -32.0}
        bytes_.view(grad_dtype).fill_(values[src])

    monkeypatch.setattr(flexbal_reference.dist, "recv", receive)
    partial = {
        "dw1": torch.full((3, 3, 2), 32., dtype=grad_dtype),
        "dw2": torch.full((3, 2, 3), 32., dtype=grad_dtype),
    }
    flexbal_reference.owner_gradients(partial, plan, 0, None)
    assert got == [1, 3, 1, 3]
    assert partial["counts"].tolist() == [3, 1]
    for grad in (partial["dw1"], partial["dw2"]):
        assert grad.shape[0] == 2 and grad.dtype == grad_dtype
        assert (grad[0] == 0.125).all()
        assert (grad[1] == 32).all()


def make_inputs(p_dtype):
    g = torch.Generator().manual_seed(39)
    x = torch.randn(33, 256, generator=g).to(torch.bfloat16) / 16
    return dict(
        x=x,
        dy=torch.randn(x.shape, generator=g).to(torch.bfloat16) / 16,
        p=torch.rand(33, 2, generator=g).to(p_dtype),
        w1=torch.randn(3, 512, 256, generator=g).to(torch.bfloat16) / 16,
        w2=torch.randn(3, 256, 256, generator=g).to(torch.bfloat16) / 16,
        ids=torch.tensor([[0, 3]] * 32 + [[1, 0]], dtype=torch.int32),
    )


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
def test_flexbal_fixed_weight_grad_only_keeps_native_output(monkeypatch, grad_dtype):
    inputs = make_inputs(torch.float32)
    inputs["w1"], inputs["w2"] = inputs["w1"][:1], inputs["w2"][:1]

    def quant(value):
        return value, None

    def mm(left, right, *, output_dtype=torch.bfloat16):
        return (left[0].float() @ right[0].float().T).to(output_dtype)

    monkeypatch.setattr(reference, "feature_quant", quant)
    monkeypatch.setattr(reference, "mx_matmul", mm)
    kwargs = dict(weight_quant=quant, weight_grad_dtype=grad_dtype)
    full = reference.run_reference(inputs, "cpu", 0, **kwargs)
    fixed = reference.run_reference(inputs, "cpu", 0, weight_grads_only=True, **kwargs)
    assert not fixed["routes"]
    for name in ("dw1", "dw2"):
        assert fixed[name].dtype == grad_dtype
        assert torch.equal(fixed[name], full[name])


@pytest.mark.parametrize("save_mode", ["mxfp8", "none"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("weight_mode", ["1d", "2d"])
def test_reference_quantization_boundaries(monkeypatch, save_mode, dtype, weight_mode):
    calls = []
    block_calls = []
    inputs = make_inputs(getattr(torch, dtype))

    def quant(value):
        assert value.dtype == torch.bfloat16
        calls.append(value.detach().clone())
        return value, None

    def block_quant(value):
        block_calls.append(tuple(value.shape))
        return *quant(value), None

    def mm(left, right, *, output_dtype=torch.bfloat16):
        return (left[0].float() @ right[0].float().T).to(output_dtype)

    monkeypatch.setattr(reference, "feature_quant", quant)
    monkeypatch.setattr(reference, "block_quant", block_quant)
    monkeypatch.setattr(reference, "mx_matmul", mm)
    weight_quant = reference.weight_quantizer("1d") if weight_mode == "1d" else None
    result = reference.run_reference(
        inputs, "cpu", 0, save_mode=save_mode, swiglu_limit=0.015, weight_quant=weight_quant
    )
    assert result["dw1"].dtype == result["dw2"].dtype == torch.float32
    assert len(block_calls) == (8 if weight_mode == "2d" else 0)
    assert result["counts"].tolist() == [33, 1, 0]
    assert torch.count_nonzero(result["dw1"][2]) == torch.count_nonzero(result["dw2"][2]) == 0
    assert result["routes"][0]["slots"].tolist() == [0] * 32 + [1]
    assert result["routes"][1]["slots"].tolist() == [0]
    for route in result["routes"]:
        assert route["dp"].dtype == inputs["p"].dtype
        raw_do = inputs["dy"][route["rows"]]
        assert any(torch.equal(value, raw_do) for value in calls)
        shape = (256, (len(raw_do) + 63) // 64 * 64)
        assert any(
            value.shape == shape
            and torch.equal(value[:, : len(raw_do)], raw_do.T)
            and not torch.count_nonzero(value[:, len(raw_do) :])
            for value in calls
        )

    # Every nonempty expert uses K-feature groups for feature GEMMs and
    # independently padded K-token groups for the weight gradient GEMMs.
    shapes = Counter(tuple(t.shape) for t in calls)
    assert shapes[(512, 64)] == 2  # dZ.T in dW1, one per expert.
    assert (256, 512) in shapes  # W1.T for dX.


@pytest.mark.parametrize("limit", [0.0, 10.0])
def test_routed_forward_swiglu_bf16_rounding(limit):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    # The split FP32 division hits the BF16 midpoint (2.6328125) after route weighting.
    gate_up = torch.tensor([[3.0625, 2.375], [3.0625, -2.375]], dtype=torch.bfloat16, device="npu")
    hp = (reference._forward_swiglu(gate_up, limit) * 0.37890625).bfloat16().cpu()
    assert torch.equal(hp, torch.tensor([[2.640625], [-2.640625]], dtype=torch.bfloat16))


@pytest.mark.parametrize("save_mode", ["mxfp8", "none"])
@pytest.mark.parametrize("weight_mode", ["1d", "2d"])
def test_npu_training_reference(save_mode, weight_mode):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    result = reference.run_reference(
        make_inputs(torch.float32), "npu", 0, save_mode, 0.015,
        weight_quant=reference.weight_quantizer(weight_mode),
    )
    assert result["dw1"].dtype == result["dw2"].dtype == torch.float32
    assert result["counts"].tolist() == [33, 1, 0]
    for value in (result["dw1"], result["dw2"], *(r[k] for r in result["routes"] for k in ("y", "dx", "dp"))):
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value)


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
def test_shared_reference_wgrad_output_dtype(monkeypatch, grad_dtype):
    def quant(value):
        return value, None

    def mm(left, right, *, output_dtype=torch.bfloat16):
        return (left[0].float() @ right[0].float().T).to(output_dtype)

    monkeypatch.setattr(reference, "feature_quant", quant)
    monkeypatch.setattr(reference, "mx_matmul", mm)
    rng = torch.Generator().manual_seed(77)
    x, w1, w2, dy = (
        (torch.randn(shape, generator=rng) / 16).bfloat16()
        for shape in ((13, 64), (1, 128, 64), (1, 64, 64), (13, 64))
    )
    y, dx, dw1, dw2 = reference.run_shared_mx_reference(
        x, w1, w2, dy, 0.0, weight_quant=quant, weight_grad_dtype=grad_dtype
    )
    assert y.shape == dx.shape == x.shape
    assert y.dtype == dx.dtype == torch.bfloat16
    assert dw1.shape == w1.shape and dw2.shape == w2.shape
    assert dw1.dtype == dw2.dtype == grad_dtype
    if grad_dtype == torch.float32:
        assert torch.any(dw1 != dw1.bfloat16().float())
        assert torch.any(dw2 != dw2.bfloat16().float())


def test_shared_reference_uses_fused_activation_for_down_and_dw2(monkeypatch):
    def quant(value):
        return value, None

    def mm(left, right, *, output_dtype=torch.bfloat16):
        return (left[0].float() @ right[0].float().T).to(output_dtype)

    def activation(gate_up, limit):
        assert gate_up.tolist() == [[6.0, 10.0]] and limit == 10.0
        return torch.full((1, 1), 1.5)

    monkeypatch.setattr(reference, "feature_quant", quant)
    monkeypatch.setattr(reference, "mx_matmul", mm)
    monkeypatch.setattr(reference, "_forward_swiglu", activation)
    x, w1, w2, dy = (torch.tensor(value, dtype=torch.bfloat16)
                     for value in ([[2.0]], [[[3.0], [5.0]]], [[[2.0]]], [[4.0]]))

    y, _, _, dw2 = reference.run_shared_mx_reference(x, w1, w2, dy, 10.0, weight_quant=quant)
    assert y.item() == 3.0 and dw2.item() == 6.0

    y, _, _, dw2 = reference.run_shared_mx_reference(
        x, w1, w2, dy, 10.0, weight_quant=quant, forward_activation=lambda gate, up: torch.full_like(gate, 5.0)
    )
    assert y.item() == 10.0 and dw2.item() == 6.0

    y, _, _, dw2 = reference.run_shared_mx_reference(x, w1, w2, dy, 0.0, weight_quant=quant)
    assert y.item() == 119.5 and dw2.item() == 239.0


@pytest.mark.parametrize("legacy_binding", [False, True])
def test_shared_clipped_grad_standalone_cann_operands(monkeypatch, legacy_binding):
    gate_up = torch.tensor([[6.0, 10.0]], dtype=torch.bfloat16)
    dh = torch.tensor([[8.0]])
    seen = []

    def grad(actual_dh, actual_gate_up, **options):
        assert actual_dh is dh
        assert torch.equal(actual_gate_up, gate_up.float()) and actual_gate_up.dtype == torch.float32
        assert options == dict(group_index=None, dim=-1, alpha=1.0, limit=10.0, bias=0.0,
                               interleaved=False, clamp_mode=0)
        seen.append(True)
        return torch.tensor([[1.5, 2.5]])

    def broken_wrapper(*args, **kwargs):
        raise TypeError("_clipped_swiglu_grad() takes 2 positional arguments but 9 were given")

    monkeypatch.setitem(sys.modules, "cann_ops_nn", SimpleNamespace(clipped_swiglu_grad=broken_wrapper if legacy_binding else grad))
    monkeypatch.setitem(sys.modules, "cann_ops_nn.ops.activation.clipped_swiglu_grad.clipped_swiglu_grad",
                        SimpleNamespace(_clipped_swiglu_grad=grad))
    assert reference._clipped_shared_grad(gate_up, dh, 10.0).tolist() == [[1.5, 2.5]]
    assert seen == [True]


def test_shared_reference_uses_rounded_activation_grad_in_dx_and_dw1(monkeypatch):
    def quant(value):
        return value, None

    def mm(left, right, *, output_dtype=torch.bfloat16):
        return (left[0].float() @ right[0].float().T).to(output_dtype)

    grad = reference._shared_activation_grad
    modes = []

    def observe(gate_up, dh, limit, *, fused):
        assert gate_up.tolist() == [[6.0, 10.0]] and dh.tolist() == [[8.0]]
        modes.append((limit, fused))
        if limit > 0 and fused:
            device_tensor = SimpleNamespace(device=SimpleNamespace(type="npu"))
            return grad(device_tensor, dh, limit, fused=fused)
        return grad(gate_up, dh, limit, fused=fused)

    monkeypatch.setattr(reference, "feature_quant", quant)
    monkeypatch.setattr(reference, "mx_matmul", mm)
    monkeypatch.setattr(reference, "_shared_activation_grad", observe)
    monkeypatch.setattr(reference, "_clipped_shared_grad", lambda *_: torch.tensor([[1.503, 2.504]]))
    x, w1, w2, dy = (torch.tensor(value, dtype=torch.bfloat16)
                     for value in ([[2.0]], [[[3.0], [5.0]]], [[[2.0]]], [[4.0]]))
    _, dx, dw1, _ = reference.run_shared_mx_reference(x, w1, w2, dy, 10.0, weight_quant=quant)
    assert dx.item() == 17.0 and dw1.flatten().tolist() == [3.0, 5.0]
    reference.run_shared_mx_reference(x, w1, w2, dy, 10.0, weight_quant=quant, forward_activation=lambda gate, _: gate)
    reference.run_shared_mx_reference(x, w1, w2, dy, 0.0, weight_quant=quant)
    assert modes == [(10.0, True), (10.0, False), (0.0, True)]


@pytest.mark.parametrize("save_gate_up", [False, True])
def test_shared_mx_adjoint_from_original_operands(monkeypatch, save_gate_up):
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")

    # Feature- and token-axis quantizers deliberately differ for these 37 rows.
    def quant(value):
        padded = torch.nn.functional.pad(value.float(), (0, -value.shape[-1] % 32))
        blocks = padded.reshape(padded.shape[0], -1, 32)
        scale = blocks.abs().amax(-1, keepdim=True).clamp_min(0.01) / 7
        return ((blocks / scale).round() * scale).reshape_as(padded)[:, : value.shape[-1]]

    def quant_weight(weight):
        rows, width = weight.shape
        blocks = weight.float().reshape(rows // 32, 32, width // 32, 32)
        scale = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(0.01) / 7
        return ((blocks / scale).round() * scale).reshape_as(weight)

    def block_quant(weight):
        scale = torch.zeros(weight.shape[0], weight.shape[1] // 64, 2, dtype=torch.uint8)
        return quant_weight(weight), scale, None

    def mm(a, b):
        if isinstance(b, tuple):
            b = b[0]
        return (a @ b.T).bfloat16()

    monkeypatch.setattr(op, "_block_quant", block_quant)
    monkeypatch.setattr(reference, "feature_quant", quant)
    monkeypatch.setattr(reference, "mx_matmul", mm)
    monkeypatch.setattr(op, "_shared_operand", quant)
    monkeypatch.setattr(op, "_token_operand", lambda a: quant(torch.nn.functional.pad(a.T, (0, -a.shape[0] % 64))))
    monkeypatch.setattr(op, "_shared_matmul", mm)
    gen = torch.Generator().manual_seed(51)
    x, w1, w2, dy = (
        torch.randn(shape, generator=gen).bfloat16() for shape in ((37, 64), (1, 128, 64), (1, 64, 64), (37, 64))
    )
    for v in (x, w1, w2):
        v.requires_grad_()
    gate, up = (reference.SharedMXLinear.apply(x, w, quant_weight) for w in w1[0].chunk(2))

    def activate(g, u):
        return torch.nn.functional.silu(g.clamp(max=2.0)) * u.clamp(-2.0, 2.0)

    y = reference.SharedMXLinear.apply(activate(gate.float(), up.float()).bfloat16(), w2[0], quant_weight)
    expected = torch.autograd.grad(y, (x, w1, w2), dy)
    with torch.no_grad():
        actual = op.shared_expert_backward(x, w1, w2, torch.stack((gate, up)) if save_gate_up else None, dy, activate)
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize(
    "route_mode,save_shared,framework_backward,use_prepared,legacy,physical,prepare_shared",
    [(*case, False) for case in product(("mxfp8", "none"), *([(False, True)] * 5))]
    + [
        ("mxfp8", True, False, True, False, True, True),
        ("none", False, False, True, False, True, True),
    ],
)
def test_flexbal_autograd_shared_save_and_native_replay(
    monkeypatch, route_mode, save_shared, framework_backward, use_prepared, legacy, physical, prepare_shared
):
    """The backward plan receives source X, forward routes and the matching shared state."""
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8_flexbal")
    m = 3
    h = f = 64
    x = torch.ones(m, h, dtype=torch.bfloat16, requires_grad=True)
    p = torch.tensor([[0.25], [0.5], [0.75]], dtype=torch.bfloat16, requires_grad=True)
    ids = torch.zeros(m, 1, dtype=torch.int32)
    route_order = torch.tensor([2, 0, 1])
    w1, w2, sw1, sw2 = (
        torch.ones(shape, dtype=x.dtype, requires_grad=True)
        for shape in ((1, 2 * f, h), (1, h, f), (1, 2 * f, h), (1, h, f))
    )
    canonical = (w1, w2)
    if legacy:
        w1, w2 = (w.detach().transpose(-1, -2).contiguous().requires_grad_() for w in canonical)
    allocations = SimpleNamespace(remember=lambda tensors: None)
    mapping = torch.zeros((8, 2), dtype=torch.int32)
    from deep_ep_experimental.megamoe._rank_plan import Invocation
    placement = Invocation(SimpleNamespace(mapping=mapping)) if physical else None
    replica = torch.zeros(1, dtype=torch.int64)
    fast_path = physical and use_prepared and not legacy and save_shared and not framework_backward and route_mode == "mxfp8"
    ready = torch.empty_like(replica)
    events = []
    shared_planes = tuple(torch.empty(1) for _ in range(4))
    prepared_shared = None
    monkeypatch.setattr(op, "_execution_weights",
                        lambda owner, q1, q2, placement, allocations, **kwargs:
                        (q1, q2, (replica, ready)))

    def launch(owner, source, ids, prob, w1, w2, out, limit, save_z, save_dispatch, capture, shared, plan, prepared):
        assert plan is placement
        assert save_z == (route_mode == "mxfp8") and not save_dispatch
        if prepare_shared:
            assert [t.data_ptr() for t in shared[4:]] == [t.data_ptr() for t in prepared_shared.forward]
        routes = torch.zeros(m, 8, dtype=torch.int32)
        routes[:, 1] = route_order
        routes[:, 3] = prob.detach().flatten()[route_order].float().view(torch.int32)
        shared[3].fill_(42)
        out.copy_(source)
        state = SimpleNamespace(
            counts=torch.tensor([m], dtype=torch.int32),
            offsets=torch.tensor([0, m], dtype=torch.int32),
            routes=routes,
            gate_up=torch.zeros(m, 2 * f + 2 * (f // 32), dtype=torch.uint8),
        )
        return state, (prepared[0].forward_pair if use_prepared else (w1, w1)), allocations

    def backward(
        dy,
        packed_p,
        source,
        scale,
        maps,
        offsets,
        z,
        weights,
        limit,
        timer,
        inputs,
        shared,
        recompute,
        source_replay,
        token_pair,
        dispatch_bf16,
        udma_stages,
        *,
        transpose_weight_grad,
        fp32_weight_grad,
        weight_grad_out,
        **balance_args,
    ):
        assert transpose_weight_grad == (legacy and not physical)
        if physical:
            assert balance_args["balance_map"] is mapping and balance_args["replica"] is replica
            assert balance_args["balance_offset"] == 128 and balance_args["balance_epoch"] == 1
            assert [w.data_ptr() for w in balance_args["home_weights"]] == [w.data_ptr() for w in weights[:4]]
        else:
            assert not balance_args
        assert fp32_weight_grad == (dw_dtype == torch.float32)
        native_destinations = () if physical and legacy else destinations[:2]
        assert tuple(w.data_ptr() for w in weight_grad_out) == tuple(w.data_ptr() for w in native_destinations)
        assert not dispatch_bf16
        assert source_replay and not token_pair
        assert scale is None and source.data_ptr() == x.data_ptr()
        assert torch.equal(maps[:, 1], route_order.int()) and offsets.tolist() == [0, m]
        assert "admission" not in balance_args
        assert not any(event == "counts" for event in events)
        if fast_path:
            assert packed_p.numel() == 0 and balance_args["route_weights_from_maps"]
            assert balance_args["flexbal_fast_path"]
            assert [plane.data_ptr() for plane in shared[8:12]] == [plane.data_ptr() for plane in shared_planes]
        else:
            assert not balance_args.get("flexbal_fast_path", False)
            assert torch.equal(packed_p, p.detach().flatten()[route_order])
        if prepare_shared and not save_shared:
            assert [t.data_ptr() for t in shared[8:10]] == [t.data_ptr() for t in prepared_shared.forward[:2]]
            assert [t.data_ptr() for t in shared[12:16]] == [t.data_ptr() for t in prepared_shared.dgrad]
        assert len(weights) == (6 if route_mode == "none" else 4)
        if use_prepared:
            expected = (*prepared[0].dgrad_pair, *prepared[1].dgrad_pair)
            if route_mode == "none":
                expected += prepared[0].forward_pair
            assert [w.data_ptr() for w in weights] == [w.data_ptr() for w in expected]
        else:
            assert [tuple(w.shape) for w in weights[:4]] == [(1, h, 2 * f)] * 2 + [(1, f, h)] * 2
        assert bool(z) == (route_mode == "mxfp8")
        if framework_backward:
            assert not shared
        else:
            assert recompute == (not save_shared) and shared[0].data_ptr() == x.data_ptr()
            assert tuple(shared[3].shape) == (2, m, f)
            if save_shared:
                assert (shared[3] == 42).all()
            assert shared[4].dtype == shared[5].dtype == dw_dtype
            if destinations:
                assert shared[4].data_ptr() == destinations[2].data_ptr()
                assert shared[5].data_ptr() == destinations[3].data_ptr()
            shared[4].fill_(4)
            shared[5].fill_(5)
        grad_weights = canonical if physical else (w1, w2)
        routed = weight_grad_out or tuple(torch.empty_like(w, dtype=dw_dtype) for w in grad_weights)
        for grad in routed:
            grad.fill_(1.003)
        return dy, torch.ones_like(p), *routed, None

    monkeypatch.setattr(op, "_launch_forward", launch)
    monkeypatch.setattr(op, "_block_quant", lambda w: (w, w, w))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    stream = SimpleNamespace(name="caller", record_event=lambda: SimpleNamespace(synchronize=lambda: events.append("counts")),
                             wait_stream=lambda producer: events.append(("caller", producer.name)))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device=None: stream), raising=False)

    def start_external(source, w1, w2, z, dy, limit):
        assert source.data_ptr() == x.data_ptr()
        assert (z is not None) == save_shared
        if save_shared:
            assert (z == 42).all()
        return lambda: (torch.ones_like(source), torch.full_like(w1, 4), torch.full_like(w2, 5))

    dw_dtype = torch.float32 if save_shared else torch.bfloat16
    destinations = tuple(torch.empty_like(w, dtype=dw_dtype) for w in (w1, w2, sw1, sw2)) if (
        route_mode == "none" and not framework_backward
    ) else ()
    owner = SimpleNamespace(
        _lock=threading.Lock(),
        _runtime=SimpleNamespace(ensure_alive=lambda: None, use_caller_stream=lambda: stream),
        _prepare_w8a8_backward=lambda dy: SimpleNamespace(backward=backward),
        save_dispatched_x=False,
        dispatch_bf16=False,
        _udma_stages=0,
        _gradient_epoch=0,
        _balance_offset=128,
        dispatch_rebuilder=None,
        save_shared_gate_up=save_shared,
        shared_precision="bf16",
        shared_backward=start_external if framework_backward else None,
        gmm1_save_type=route_mode,
        intermediate_hidden=f,
        max_recv_tokens=m,
    )
    if fast_path:
        owner._w8a8_standalone = owner.fuse_shared_and_redispatch = owner.flexbal = True
        owner.shared_precision = "mxfp8"
        monkeypatch.setattr(op, "_shared_weight_planes", lambda *args, **kwargs: shared_planes)
        monkeypatch.setattr(op, "_shared_operand", lambda value: (value, value))
        monkeypatch.setattr(op, "_token_operand", lambda value: (value, value))
    if prepare_shared:
        from deep_ep_experimental.megamoe._w8a8 import PreparedSharedW8A8Weights

        owner.shared_precision = "mxfp8"
        owner.fuse_shared_and_redispatch = fast_path
        shared_ready = object()
        stream.wait_event = lambda event: events.append(event)
        prepared_shared = PreparedSharedW8A8Weights(
            tuple(torch.empty(1) for _ in range(4)), shared_planes, object(), shared_ready,
        )
        monkeypatch.setattr(op, "_shared_weight_planes", lambda *args, **kwargs: pytest.fail("requantized"))
        monkeypatch.setattr(op, "_shared_operand", lambda value: (value, value))
        monkeypatch.setattr(op, "_token_operand", lambda value: (value, value))
    prepared = None
    if use_prepared:
        w1, w2 = (w.detach().float().requires_grad_() for w in (w1, w2))

        def snapshot(w):
            forward = w.detach().bfloat16()
            dgrad = forward.transpose(-1, -2).contiguous()
            return op.PreparedW8A8Weight((forward, forward), (dgrad, dgrad), stream, None)

        prepared = tuple(snapshot(w) for w in canonical)
        monkeypatch.setattr(op, "_block_quant", lambda _: pytest.fail("prepared routed weights were requantized"))
    y, _ = op.W8A8Function.apply(
        owner, 0.0, x, ids, p, w1, w2, torch.empty_like(x), sw1, sw2, placement, 0, prepared, dw_dtype, destinations,
        prepared_shared,
    )
    if prepare_shared:
        assert shared_ready in events
    if use_prepared:
        assert not any(t is w1 or t is w2 for t in y.grad_fn.saved_tensors)
        with torch.no_grad():
            w1.zero_()
            w2.zero_()
    owner.shared_backward = None
    grads = torch.autograd.grad(y, (x, p, w1, w2, sw1, sw2), torch.ones_like(y), allow_unused=True)
    assert (grads[0] == (2 if framework_backward else 1)).all()
    assert (grads[1] == 1).all()
    if destinations:
        assert grads[2:] == (None, None, None, None)
        dw1, dw2, dsw1, dsw2 = destinations
        assert all(grad.dtype == dw_dtype for grad in destinations)
    else:
        dw1, dw2, dsw1, dsw2 = grads[2:]
        assert dw1.stride() == w1.stride() and dw2.stride() == w2.stride()
    for grad, expected in zip((dw1, dw2, dsw1, dsw2), (1.003, 1.003, 4, 5), strict=True):
        stored = torch.tensor(expected, dtype=dw_dtype).to(grad.dtype)
        assert (grad == stored).all()


@pytest.mark.parametrize("route_mode", ["mxfp8", "none"])
@pytest.mark.parametrize("save_shared", [True, False])
@pytest.mark.parametrize("shared_mode", ["callback", "bf16", "mxfp8", "prepared"])
@pytest.mark.parametrize("use_prepared", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_autograd_shared_save_and_native_replay(
    monkeypatch, route_mode, save_shared, shared_mode, use_prepared, legacy
):
    """The backward plan receives source X, forward routes and the matching shared state."""
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    framework_backward = shared_mode == "callback"
    prepared_shared = None
    shared_block_inputs = []
    m = 3
    h = f = 64
    x = torch.ones(m, h, dtype=torch.bfloat16, requires_grad=True)
    p = torch.tensor([[0.25], [0.5], [0.75]], dtype=torch.bfloat16, requires_grad=True)
    ids = torch.zeros(m, 1, dtype=torch.int32)
    route_order = torch.tensor([2, 0, 1])
    w1, w2, sw1, sw2 = (
        torch.ones(shape, dtype=x.dtype, requires_grad=True)
        for shape in ((1, 2 * f, h), (1, h, f), (1, 2 * f, h), (1, h, f))
    )
    canonical = (w1, w2)
    if legacy:
        w1, w2 = (w.detach().transpose(-1, -2).contiguous().requires_grad_() for w in canonical)
    allocations = SimpleNamespace(remember=lambda tensors: None)

    def launch(owner, source, ids, prob, w1, w2, out, limit, save_z, save_dispatch, capture, shared, prepared):
        assert save_z == (route_mode == "mxfp8") and not save_dispatch
        routes = torch.zeros(m, 8, dtype=torch.int32)
        routes[:, 1] = route_order
        routes[:, 3] = prob.detach().flatten()[route_order].float().view(torch.int32)
        shared[3].fill_(42)
        if prepared_shared is not None:
            assert [t.data_ptr() for t in shared[4:]] == [t.data_ptr() for t in prepared_shared.forward]
        out.copy_(source)
        state = SimpleNamespace(
            counts=torch.tensor([m], dtype=torch.int32),
            routes=routes,
            gate_up=torch.zeros(m, 2 * f + 2 * (f // 32), dtype=torch.uint8),
        )
        return state, (prepared[0].forward_pair if use_prepared else (w1, w1)), allocations

    def backward(
        dy,
        packed_p,
        source,
        scale,
        maps,
        offsets,
        z,
        weights,
        limit,
        timer,
        inputs,
        shared,
        recompute,
        source_replay,
        token_pair,
        dispatch_bf16,
        udma_stages,
        transpose_weight_grad,
        *,
        fp32_weight_grad,
        weight_grad_out,
    ):
        assert fp32_weight_grad == (dw_dtype == torch.float32)
        assert tuple(w.data_ptr() for w in weight_grad_out) == tuple(w.data_ptr() for w in destinations[:2])
        assert transpose_weight_grad == legacy
        assert not dispatch_bf16
        assert source_replay and not token_pair
        assert scale is None and source.data_ptr() == x.data_ptr()
        assert torch.equal(maps[:, 1], route_order.int()) and offsets.tolist() == [0, m]
        assert torch.equal(packed_p, p.detach().flatten()[route_order])
        assert len(weights) == (6 if route_mode == "none" else 4)
        if use_prepared:
            expected = (*prepared[0].dgrad_pair, *prepared[1].dgrad_pair)
            if route_mode == "none":
                expected += prepared[0].forward_pair
            assert [w.data_ptr() for w in weights] == [w.data_ptr() for w in expected]
        else:
            assert [tuple(w.shape) for w in weights[:4]] == [(1, h, 2 * f)] * 2 + [(1, f, h)] * 2
        assert bool(z) == (route_mode == "mxfp8")
        if framework_backward:
            assert not shared
        else:
            assert recompute == (not save_shared) and shared[0].data_ptr() == x.data_ptr()
            assert tuple(shared[3].shape) == (2, m, f)
            if save_shared:
                assert (shared[3] == 42).all()
            if prepared_shared is not None:
                dgrad_start = 8 if save_shared else 12
                if not save_shared:
                    assert [t.data_ptr() for t in shared[8:10]] == [
                        t.data_ptr() for t in prepared_shared.forward[:2]
                    ]
                assert [t.data_ptr() for t in shared[dgrad_start:dgrad_start + 4]] == [
                    t.data_ptr() for t in prepared_shared.dgrad
                ]
            assert shared[4].dtype == shared[5].dtype == dw_dtype
            if destinations:
                assert shared[4].data_ptr() == destinations[2].data_ptr()
                assert shared[5].data_ptr() == destinations[3].data_ptr()
            shared[4].fill_(4)
            shared[5].fill_(5)
        routed = weight_grad_out or tuple(torch.empty_like(w, dtype=dw_dtype) for w in (w1, w2))
        for grad in routed:
            grad.fill_(1.003)
        return dy, torch.ones_like(p), *routed, None

    monkeypatch.setattr(op, "_launch_forward", launch)
    monkeypatch.setattr(op, "_block_quant", lambda w: (w, w, w))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    stream = SimpleNamespace(record_event=lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device=None: stream), raising=False)
    if shared_mode == "mxfp8":
        def block_quant(weight):
            if weight.ndim == 3:
                assert not use_prepared
                return weight, weight, weight
            rows, width = weight.shape
            shared_block_inputs.append((rows, width))
            scale = torch.full((rows, width // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            return weight.to(torch.float8_e4m3fn), scale, None

        monkeypatch.setattr(op, "_block_quant", block_quant)
    if shared_mode in ("mxfp8", "prepared"):
        def shared_activation(value):
            assert value is not sw1 and value is not sw2
            return value, value

        monkeypatch.setattr(op, "_shared_operand", shared_activation)
    if shared_mode == "prepared":
        from deep_ep_experimental.megamoe import prepare_shared_w8a8_weights

        def pair(rows, width):
            values = torch.arange(rows * width).to(torch.uint8).view(1, rows, width)
            scale_shape = (1, rows, width // 64, 2)
            scales = torch.arange(rows * width // 32).to(torch.uint8).view(scale_shape)
            return values.view(torch.float8_e4m3fn), scales.view(torch.float8_e8m0fnu)

        w1_dgrad = pair(h, 2 * f)
        prepared_shared = prepare_shared_w8a8_weights(
            op.PreparedW8A8Weight(pair(2 * f, h), w1_dgrad, stream, None),
            op.PreparedW8A8Weight(pair(h, f), pair(f, h), stream, None),
        )
        values, scales = prepared_shared.dgrad[:2]
        source_values = w1_dgrad[0][0].view(torch.uint8)
        source_scales = w1_dgrad[1][0].view(torch.uint8).flatten(1)
        assert torch.equal(values[:h].view(torch.uint8), source_values[:, :f])
        assert torch.equal(values[h:].view(torch.uint8), source_values[:, f:])
        assert torch.equal(scales[:h], source_scales[:, :f // 32])
        assert torch.equal(scales[h:], source_scales[:, f // 32:])

        sw1, sw2 = (
            torch.empty((), dtype=torch.float32).expand(w.shape).requires_grad_() for w in (sw1, sw2)
        )

        def unexpected_weight_quant(_):
            pytest.fail("prepared shared weights were requantized")

        monkeypatch.setattr(op, "_shared_weight_operand", unexpected_weight_quant)

    def start_external(source, w1, w2, z, dy, limit):
        assert source.data_ptr() == x.data_ptr()
        assert (z is not None) == save_shared
        if save_shared:
            assert (z == 42).all()
        return lambda: (torch.ones_like(source), torch.full_like(w1, 4), torch.full_like(w2, 5))

    dw_dtype = torch.float32 if save_shared else torch.bfloat16
    destinations = tuple(torch.empty_like(w, dtype=dw_dtype) for w in (w1, w2, sw1, sw2)) if (
        route_mode == "none" and not framework_backward
    ) else ()
    owner = SimpleNamespace(
        _lock=threading.Lock(),
        _runtime=SimpleNamespace(ensure_alive=lambda: None, use_caller_stream=lambda: None),
        _prepare_w8a8_backward=lambda dy: SimpleNamespace(backward=backward),
        save_dispatched_x=False,
        dispatch_bf16=False,
        _udma_stages=0,
        dispatch_rebuilder=None,
        save_shared_gate_up=save_shared,
        shared_precision="mxfp8" if shared_mode in ("mxfp8", "prepared") else "bf16",
        shared_backward=start_external if framework_backward else None,
        gmm1_save_type=route_mode,
        intermediate_hidden=f,
    )
    prepared = None
    if use_prepared:
        w1, w2 = (w.detach().float().requires_grad_() for w in (w1, w2))

        def snapshot(w):
            forward = w.detach().bfloat16()
            dgrad = forward.transpose(-1, -2).contiguous()
            return op.PreparedW8A8Weight((forward, forward), (dgrad, dgrad), stream, None)

        prepared = tuple(snapshot(w) for w in canonical)
        if shared_mode != "mxfp8":
            monkeypatch.setattr(op, "_block_quant", lambda _: pytest.fail("prepared routed weights were requantized"))
    if prepared_shared is not None:
        owner.hidden, owner.num_experts, owner.num_shared_experts, owner.num_topk = h, 1, 1, 1
        owner.num_max_tokens_per_rank, owner._device = m, x.device
        owner._runtime.world_size = 1
        owner._prepare = lambda _: None
        owner.shared_forward = None
        y, _ = op.run(
            torch.empty_like(x), x, ids, p, w1, w2, owner, None, None, sw1, sw2, prepared,
            weight_grad_dtype=dw_dtype, weight_grad_out=destinations or None, prepared_shared=prepared_shared,
        )
    else:
        y, _ = op.W8A8Function.apply(
            owner, 0.0, x, ids, p, w1, w2, torch.empty_like(x), sw1, sw2, prepared, dw_dtype, destinations, None,
        )
    if use_prepared:
        assert not any(t is w1 or t is w2 for t in y.grad_fn.saved_tensors)
        with torch.no_grad():
            w1.zero_()
            w2.zero_()
    owner.shared_backward = None
    grads = torch.autograd.grad(y, (x, p, w1, w2, sw1, sw2), torch.ones_like(y), allow_unused=True)
    if shared_mode == "mxfp8":
        recompute_shapes = [] if save_shared else [(2 * f, h)]
        assert shared_block_inputs == [(2 * f, h), (h, f), *recompute_shapes, (2 * h, f), (f, h)]
    assert (grads[0] == (2 if framework_backward else 1)).all()
    assert (grads[1] == 1).all()
    if destinations:
        assert grads[2:] == (None, None, None, None)
        dw1, dw2, dsw1, dsw2 = destinations
        assert all(grad.dtype == dw_dtype for grad in destinations)
    else:
        dw1, dw2, dsw1, dsw2 = grads[2:]
        assert dw1.stride() == w1.stride() and dw2.stride() == w2.stride()
    for grad, expected in zip((dw1, dw2, dsw1, dsw2), (1.003, 1.003, 4, 5), strict=True):
        stored = torch.tensor(expected, dtype=dw_dtype).to(grad.dtype)
        assert (grad == stored).all()


@pytest.mark.parametrize(("requested_dtype", "destination_dtype", "expected_dtype"), [
    (None, None, torch.float32),
    (torch.bfloat16, None, torch.bfloat16),
    (torch.float32, None, torch.float32),
    (None, torch.bfloat16, torch.bfloat16),
    (None, torch.float32, torch.float32),
    (torch.float32, torch.bfloat16, None),
])
def test_training_selects_native_weight_grad_dtype(monkeypatch, requested_dtype, destination_dtype, expected_dtype):
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    x = torch.ones(2, 64, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.zeros(2, 1, dtype=torch.int32)
    p = torch.ones(2, 1, dtype=x.dtype)
    weights = (
        torch.ones(1, 128, 64, dtype=x.dtype, requires_grad=True),
        torch.ones(1, 64, 64, dtype=x.dtype, requires_grad=True),
    )
    destinations = None if destination_dtype is None else tuple(
        torch.empty_like(weight, dtype=destination_dtype) for weight in weights
    )
    observed = []

    def backward(dy, _packed_p, *args, fp32_weight_grad, weight_grad_out):
        assert not args[-1]
        observed.append(fp32_weight_grad)
        native_dtype = torch.float32 if fp32_weight_grad else torch.bfloat16
        assert all(actual is expected for actual, expected in zip(weight_grad_out, destinations or (), strict=True))
        routed = weight_grad_out or tuple(torch.empty_like(weight, dtype=native_dtype) for weight in weights)
        for grad in routed:
            grad.fill_(1.003)
        return dy, torch.ones_like(p), *routed, None

    buffer = SimpleNamespace(
        hidden=64,
        intermediate_hidden=64,
        num_experts=1,
        num_shared_experts=0,
        num_topk=1,
        num_max_tokens_per_rank=2,
        _device=x.device,
        _lock=threading.Lock(),
        _sequence=0,
        _prepare=lambda _, **kwargs: None,
        _runtime=SimpleNamespace(world_size=1, ensure_alive=lambda: None, use_caller_stream=lambda: None),
        _prepare_w8a8_backward=lambda _: SimpleNamespace(backward=backward),
        flexbal=False,
        fuse_shared_and_redispatch=False,
        save_dispatched_x=False,
        dispatch_rebuilder=None,
        dispatch_bf16=False,
        gmm1_save_type="none",
        _udma_stages=0,
    )

    def launch(owner, source, ids, prob, w1, w2, out, *args):
        routes = torch.zeros(2, 8, dtype=torch.int32)
        routes[:, 3] = prob.flatten().float().view(torch.int32)
        out.copy_(source)
        state = SimpleNamespace(counts=torch.tensor([2], dtype=torch.int32), routes=routes,
                                offsets=torch.tensor([0, 2], dtype=torch.int32))
        return state, (w1, w1), SimpleNamespace(remember=lambda _: None)

    monkeypatch.setattr(op, "_launch_forward", launch)
    monkeypatch.setattr(op, "_block_quant", lambda w: (w, w, w))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    stream = SimpleNamespace(record_event=lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False)
    args = (torch.empty_like(x), x, ids, p, *weights, buffer, None, None)
    options = dict(weight_grad_dtype=requested_dtype, weight_grad_out=destinations)
    if expected_dtype is None:
        with pytest.raises(ValueError, match="requested dW dtype"):
            op.run(*args, **options)
        return
    y, _ = op.run(*args, **options)
    grads = torch.autograd.grad(y, weights, torch.ones_like(y), allow_unused=True)
    assert observed == [expected_dtype == torch.float32]
    if destinations is None:
        assert all(grad.dtype == torch.bfloat16 for grad in grads)
    else:
        assert grads == (None, None)
        assert all(grad.dtype == expected_dtype and (grad == 1.003).all() for grad in destinations)


@pytest.mark.parametrize(("world", "home"), [(2, 1), (3, 3), (8, 8), (64, 8), (128, 4)])
def test_rank_plan_reads_world_sized_status_and_aligned_histograms(world, home):
    from deep_ep_experimental.megamoe._rank_plan import DeviceRankPlan, PlanSpec, STABLE_ORDINAL

    experts = world * home
    stride = (experts + 7) // 8 * 8
    transfers = ((world + 1) * stride + world + 7) // 8 * 8
    alloc = (transfers + world * world + 7) // 8 * 8
    work = torch.zeros(alloc + 3 * world * stride + 56 * (stride + 8) + world, dtype=torch.int32)
    mapping = torch.full((world, 2 * home), -1, dtype=torch.int32)
    mapping[:, :home] = torch.arange(experts, dtype=torch.int32).reshape(world, home)
    lanes = torch.arange(world)
    sources = work[:world * stride].reshape(world, stride)
    sources[lanes, lanes * home] = 2
    sources[:, experts:] = -1
    work[alloc:alloc + world * stride].copy_(sources.flatten())
    plan = DeviceRankPlan(mapping[0, :1], mapping, work, home, capacity=2, proportional=True)

    spec = PlanSpec(tuple(range(world)), 0, home, home, 1, 1, 2, STABLE_ORDINAL)
    body = plan.body(spec)
    assert body.is_identity
    assert body.status.shape == (world,)
    assert torch.equal(body.logical_counts, sources[:, :experts])
    assert (body.snapshot.source_counts == sources[:, :experts].numpy()).all()
    plan.planner_status[-1] = -2
    invalid = DeviceRankPlan(mapping[0, :1], mapping, work, home, capacity=2, proportional=True)
    with pytest.raises(ValueError, match="exceeds max_recv_tokens"):
        _ = invalid.snapshot


def test_weight_grad_out_allows_disjoint_views():
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    slab = torch.empty(16, dtype=torch.float32)
    first, second = slab.split(8)
    weights = tuple(torch.empty(8, dtype=torch.bfloat16) for _ in range(2))
    assert op._validate_weight_grad_out((first, second), slab.dtype, weights, weights, False) == (first, second)
    with pytest.raises(ValueError, match="overlap"):
        op._validate_weight_grad_out((first, slab[4:12]), slab.dtype, weights, weights, False)
    with pytest.raises(ValueError, match="requested dW dtype"):
        op._validate_weight_grad_out((first, second), torch.bfloat16, weights, weights, False)


@pytest.mark.parametrize("standalone", [False, True])
def test_owner_publication_epoch_tracks_weight_identity_and_version(standalone):
    implementation = importlib.import_module("deep_ep_experimental.megamoe._w8a8_flexbal")
    epochs = []
    def publish(*args):
        epochs.append(args[-1])

    owner = SimpleNamespace(_balance=SimpleNamespace(publish_mx=publish),
                            _mx_publication=(0, (), ()), _w8a8_standalone=standalone)
    mapping = torch.zeros(1, dtype=torch.int32)
    q1 = (torch.zeros(1), torch.zeros(1))
    q2 = (torch.zeros(1), torch.zeros(1))

    implementation._publish_mx(owner, q1, q2, mapping, cacheable=True)
    implementation._publish_mx(owner, q1, q2, mapping, cacheable=True)
    q1[0].add_(1)
    implementation._publish_mx(owner, q1, q2, mapping, cacheable=True)
    implementation._publish_mx(owner, q2, q1, mapping, cacheable=True)
    implementation._publish_mx(owner, q2, q1, mapping)
    implementation._publish_mx(owner, q1, q2, mapping, cacheable=True)
    implementation._publish_mx(owner, q2, q1, mapping, cacheable=True)
    q2[0].data = q2[0].clone()
    implementation._publish_mx(owner, q2, q1, mapping, cacheable=True)
    implementation._publish_mx(owner, (q1[0].clone(), q1[1]), q2, mapping, cacheable=True)

    assert epochs == ([0] * 9 if standalone else [1, 1, 2, 3, 0, 4, 5, 6, 7])


def test_shared_weight_plane_cache_tracks_storage_version_and_layout(monkeypatch):
    implementation = importlib.import_module("deep_ep_experimental.megamoe._w8a8_flexbal")
    owner = SimpleNamespace(_mx_shared_weight_planes={})
    waits, recorded = [], []

    class Stream:
        def record_event(self):
            return object()

        def wait_event(self, event):
            waits.append(event)

    producer, consumer = Stream(), Stream()
    current = producer
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: current), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: recorded.append((tensor, stream)))
    monkeypatch.setattr(implementation, "_shared_operand", lambda weight: (weight.clone(), torch.empty(1)))
    w1, w2 = torch.zeros((1, 4, 2)), torch.zeros((1, 2, 2))

    pack = implementation._shared_weight_planes
    forward = pack(owner, w1, w2, cacheable=True)
    backward = pack(owner, w1, w2, cacheable=True, backward=True)
    assert backward is not forward
    ready = owner._mx_shared_weight_planes[False][-1]
    current = consumer
    assert pack(owner, w1, w2, cacheable=True) is forward
    assert waits == [ready]
    assert [id(tensor) for tensor, _ in recorded] == list(map(id, forward))
    assert all(stream is consumer for _, stream in recorded)

    w1.add_(1)
    updated = pack(owner, w1, w2, cacheable=True)
    assert torch.equal(updated[0], torch.ones_like(w1))
    assert pack(owner, w1, w2, cacheable=True, backward=True) is not backward
    w2.data = torch.ones_like(w2)
    assert torch.equal(pack(owner, w1, w2, cacheable=True)[2], torch.ones_like(w2))
    assert pack(owner, w1.clone(), w2, cacheable=True)[0] is not updated[0]

    with torch.inference_mode():
        untracked = torch.zeros_like(w1)
        assert pack(owner, untracked, w2, cacheable=True) is not pack(owner, untracked, w2, cacheable=True)

    owner._w8a8_standalone = True
    owner._mx_shared_weight_planes.clear()
    for backward in (False, True):
        assert pack(owner, w1, w2, cacheable=True, backward=backward) is not pack(
            owner, w1, w2, cacheable=True, backward=backward
        )
    assert not owner._mx_shared_weight_planes


def test_standalone_block_quantizes_shared_weights_in_both_directions(monkeypatch):
    implementation = importlib.import_module("deep_ep_experimental.megamoe._w8a8_flexbal")
    source = []

    def quant(weight):
        source.append(weight.clone())
        return weight, torch.empty((len(weight), 1), dtype=torch.uint8), None

    monkeypatch.setattr(implementation, "_block_quant", quant)
    owner = SimpleNamespace(_w8a8_standalone=True, _shared_weight_quant="2d", _mx_shared_weight_planes={})
    w1 = torch.arange(24).view(1, 4, 6)
    w2 = torch.arange(12).view(1, 6, 2)
    forward = implementation._shared_weight_planes(owner, w1, w2, cacheable=True)
    backward = implementation._shared_weight_planes(owner, w1, w2, cacheable=True, backward=True)
    assert len(source) == 4 and not owner._mx_shared_weight_planes
    gate, up = w1[0].chunk(2)
    for actual, expected in zip((forward[0], forward[2], backward[0], backward[2]),
                                (w1[0], w2[0], torch.cat((gate.T, up.T)), w2[0].T), strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("mask", "standalone", "resident"),
    [(0, False, True), (0, True, False), (31, True, False), (15, False, False)],
)
def test_replica_buffers_keep_private_launch_flags(mask, standalone, resident):
    implementation = importlib.import_module("deep_ep_experimental.megamoe._w8a8_flexbal")
    def make_descriptor(mapping, ready, push, tags, staged_udma_pull, symmetric_weights):
        assert (tags is not None) == resident
        assert staged_udma_pull == (standalone and mask == 31)
        return mapping

    balance = SimpleNamespace(aic_workers=2, make_forward_descriptor=make_descriptor)
    owner = SimpleNamespace(
        _balance=balance, _mx_replica_scratch=None,
        fuse_shared_and_redispatch=True, gmm1_save_type="mxfp8", _udma_stages=mask,
        _w8a8_standalone=standalone, _p1_udma_replica_pipeline=standalone and mask == 31,
    )
    mapping = torch.empty((8, 16), dtype=torch.int32)

    def planes(widths):
        return tuple((torch.empty((8, rows, cols)), torch.empty((8, rows, cols // 32))) for rows, cols in widths)

    def execution(backward):
        widths = ((768, 512), (256, 768)) if backward else ((512, 768), (768, 256))
        return implementation._physical_weight_planes(owner, mapping, *planes(widths), direct_home=True,
                                                      cacheable=True, backward=backward)

    first, second = execution(False), execution(True)
    for forward, backward in zip((*first[0], *first[1]), (*second[0], *second[1]), strict=True):
        assert (forward.untyped_storage().data_ptr() == backward.untyped_storage().data_ptr()) == (
            resident or mask == 31
        )
        assert forward.shape[0] == (16 if resident else 8)
        assert backward.shape[0] == (8 if mask == 31 else 16)
    assert first[2][1] is second[2][1]
    assert len(first[2]) == len(second[2]) == (3 if resident else 2)
    if resident:
        assert first[2][2] is execution(False)[2][2]
        assert second[2][2] is execution(True)[2][2]
        assert first[2][2] is second[2][2]
        assert first[2][2].shape == (2, 8, 2, 8)
    else:
        assert owner._mx_replica_scratch is None
        again = execution(True)
        assert all(one is two for one, two in zip((*second[0], *second[1]), (*again[0], *again[1])))


def test_replica_recompute_forward_preserves_a_private_weight_snapshot():
    from deep_ep_experimental.megamoe import _w8a8_flexbal as op

    mapping = torch.zeros(2, 2, dtype=torch.int32)
    owner = SimpleNamespace(
        _balance=SimpleNamespace(aic_workers=2, make_forward_descriptor=lambda *_: None),
        gmm1_save_type="none",
    )
    w1, s1, w2, s2 = (torch.ones(1, 64) for _ in range(4))
    first, _, _ = op._physical_weight_planes(owner, mapping, (w1, s1), (w2, s2))
    w1.mul_(2)
    second, _, _ = op._physical_weight_planes(owner, mapping, (w1, s1), (w2, s2))
    assert first[0].data_ptr() != second[0].data_ptr()
    assert torch.equal(first[0][:1], torch.ones_like(w1))
    assert torch.equal(second[0][:1], w1)


def test_shared_block_dgrad_reuses_gate_and_up_scales_in_transposed_order():
    from deep_ep_experimental.megamoe._w8a8_flexbal import _shared_dgrad_from_blocks

    # Stand in for the SDK's existing _block_quant contract. Each 32x32
    # block has one exponent and the output scales use source-major ordering.
    def quantize(value):
        rows, cols = value.shape
        blocks = value.reshape(rows // 32, 32, cols // 32, 32)
        exp = blocks.abs().amax((1, 3)).log2().floor()
        fp8 = (blocks * torch.exp2(-exp[:, None, :, None])).reshape_as(value).to(torch.float8_e4m3fn)
        scale = (exp + 127).byte()
        return (fp8,
                scale.repeat_interleave(32, dim=0).reshape(rows, cols // 64, 2),
                scale.repeat_interleave(32, dim=1).reshape(rows // 64, 2, cols).transpose(1, 2).contiguous())

    w1 = torch.arange(1, 256 * 192 + 1, dtype=torch.float32).reshape(256, 192)
    w2 = torch.arange(1, 192 * 128 + 1, dtype=torch.float32).reshape(192, 128)
    gate, up = w1.chunk(2)
    expected = tuple(t for weight in (torch.cat((gate.T, up.T)), w2.T)
                     for t in (quantize(weight)[0].view(torch.uint8), quantize(weight)[1].flatten(1)))
    rebuilt = _shared_dgrad_from_blocks(quantize(w1), quantize(w2))
    for actual, want in zip(rebuilt, expected, strict=True):
        assert torch.equal(actual.view(torch.uint8), want)


@pytest.mark.parametrize("return_counts,with_stats", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("mode", ["online", "shadow", "replay", "independent"])
def test_flexbal_uses_selected_plan_and_preserves_rendezvous(monkeypatch, return_counts, with_stats, mode, registered):
    from deep_ep_experimental.megamoe import _rank_plan, _w8a8_flexbal as op

    x = torch.ones(2, 64, dtype=torch.bfloat16)
    ids = torch.zeros(2, 1, dtype=torch.int32)
    p = torch.ones(2, 1, dtype=x.dtype)
    w1 = torch.ones(1, 128, 64, dtype=x.dtype)
    w2 = torch.ones(1, 64, 64, dtype=x.dtype)
    stats = torch.zeros(1, dtype=torch.int32) if with_stats else None
    launches = []
    caller = SimpleNamespace(record_event=object, wait_event=launches.append)
    stream = SimpleNamespace(wait_event=lambda _: launches.append("weight-wait"), record_event=object)
    prepared = tuple(op.PreparedW8A8Weight((w, w), (w, w), stream, f"registered-{i}")
                     for i, w in enumerate((w1, w2))) if registered else None

    spec = _rank_plan.PlanSpec((0, 1), 2, 1, 1, 1, 2, 2, _rank_plan.STABLE_ORDINAL)
    logical_counts = torch.tensor([[2, 0], [1, 1]], dtype=torch.int32)
    body = _rank_plan.PlanBody(spec, ids.clone(), ids.clone(), ids.clone(), logical_counts, lambda: None)
    replay_body = _rank_plan.PlanBody(spec, ids.clone(), ids.clone(), ids.clone(), 2 * logical_counts, lambda: None)
    binding = None if mode == "online" else SimpleNamespace(
        mode="replay" if mode == "independent" else mode,
        control="independent" if mode == "independent" else "online", _execution_body=replay_body,
        _logical_ids=ids.clone(), _ready="replay-ready",
        check=lambda *args: launches.append("plan-check"),
    )
    effective = replay_body if mode in ("replay", "independent") else body
    if binding is not None:
        ids.data.fill_(-1)
    cloned = []
    clone = torch.Tensor.clone

    def record_clone(tensor, *args, **kwargs):
        cloned.append(tensor.data_ptr())
        return clone(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", record_clone)
    monkeypatch.setattr(_rank_plan, "DeviceRankPlan", lambda *args: SimpleNamespace(body=lambda _: body))
    monkeypatch.setattr(op, "_block_quant", lambda w: (w, w, w))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    from contextlib import nullcontext
    monkeypatch.setattr(torch, "npu", SimpleNamespace(stream=lambda _: nullcontext()), raising=False)
    def launch(owner, x, physical, *args):
        assert physical is effective.physical_ids
        launches.append("forward")
        return (SimpleNamespace(counts=torch.empty(2, dtype=torch.int32)),)
    monkeypatch.setattr(op, "_launch_forward", launch)
    def rank_plan(logical, *args, **kwargs):
        assert logical is (ids if binding is None else binding._logical_ids)
        assert torch.count_nonzero(logical) == 0
        launches.append("plan")

    buffer = SimpleNamespace(
        hidden=64, intermediate_hidden=64, num_experts=2, num_shared_experts=0,
        num_topk=1, num_max_tokens_per_rank=2, _device=x.device, _lock=threading.Lock(),
        _sequence=0, _prepare=lambda *args, **kwargs: None, _plan_spec=lambda _: spec, max_recv_tokens=2,
        _runtime=SimpleNamespace(rank=0, world_size=2, ensure_alive=lambda: None, use_caller_stream=lambda: caller),
        _balance=SimpleNamespace(rank_outputs=lambda *args: (launches.append("allocate-plan") or ids, ids, ids),
                                 rank_plan=rank_plan,
                                 publish_and_acquire_weights=lambda: launches.append("rendezvous")),
        _symmetric_weight_range=object(), _symmetric_weight_addresses=lambda _: (1, 2, 3, 4),
        _weight_stream=stream, flexbal=True, fuse_shared_and_redispatch=False,
        flexbal_proportional=False, flexbal_fixed_owner=False, dispatch_rebuilder=None,
    )
    _, count = op.run(torch.empty_like(x), x, ids, p, w1, w2, buffer, stats, 0,
                      return_counts=return_counts, execution_plan=binding, prepared=prepared)
    checked = ["plan-check"] if binding is not None else []
    producer_ready = ["registered-0", "registered-1"] if registered else []
    control = ["rendezvous"] if mode == "independent" else ["allocate-plan", "plan"]
    quantization = [] if registered else ["weight-wait"]
    ready = ["replay-ready"] if binding is not None else []
    assert launches == [*checked, *producer_ready, *ready, *control, *quantization, "forward"]
    assert not cloned
    diagnostic_counts = buffer.last_plan.body.logical_counts
    assert torch.equal(diagnostic_counts, effective.logical_counts)
    assert diagnostic_counts.data_ptr() != effective.logical_counts.data_ptr()
    assert cloned == [effective.logical_counts.data_ptr()]
    expected = [6] if effective is replay_body else [3]
    assert (count.tolist() if return_counts else count) == (expected if return_counts else None)
    if with_stats:
        assert stats.tolist() == expected


@pytest.mark.parametrize("mode", ["online", "shadow", "replay", "independent"])
def test_registered_flexbal_native_planner_does_not_write_the_archive(monkeypatch, mode):
    from deep_ep_experimental.megamoe import _rank_plan, _w8a8_flexbal as op

    x = torch.ones(2, 64, dtype=torch.bfloat16)
    ids = torch.zeros(2, 1, dtype=torch.int32)
    p = torch.ones(2, 1, dtype=x.dtype)
    w1 = torch.ones(1, 128, 64, dtype=x.dtype)
    w2 = torch.ones(1, 64, 64, dtype=x.dtype)
    calls = []
    caller = SimpleNamespace(wait_event=calls.append)
    stream = object()
    prepared = tuple(op.PreparedW8A8Weight((w, w), (w, w), stream, f"registered-{i}")
                     for i, w in enumerate((w1, w2)))
    spec = _rank_plan.PlanSpec((0, 1), 2, 1, 1, 1, 2, 2, _rank_plan.EXPLICIT_IDS)
    physical, mapping, work = torch.full_like(ids, -1), torch.empty(2, 2, dtype=torch.int32), torch.empty(8)
    counts = torch.ones(2, 2, dtype=torch.int32)
    online = _rank_plan.PlanBody(spec, physical, mapping, torch.zeros(2), counts, lambda: None)
    archive = _rank_plan.PlanBody(spec, torch.full_like(ids, 3), mapping.clone(), torch.zeros(2), counts, lambda: None)
    binding = None if mode == "online" else SimpleNamespace(
        mode="shadow" if mode == "shadow" else "replay",
        control="independent" if mode == "independent" else "online",
        _logical_ids=ids.clone(), _ready="archive-ready", _execution_body=archive,
        check=lambda *_: calls.append("preflight"),
    )

    def rank_outputs(*_):
        calls.append("allocate")
        return physical, mapping, work

    def rank_plan(logical, output, planned_map, workspace, cap, proportional, fixed_owner):
        assert logical is (ids if binding is None else binding._logical_ids)
        assert output is physical and planned_map is mapping and workspace is work
        assert (cap, proportional, fixed_owner) == (2, False, False)
        calls.append("rank-plan")
        output.fill_(2)

    balance = SimpleNamespace(rank_outputs=rank_outputs, rank_plan=rank_plan,
                              publish_and_acquire_weights=lambda: calls.append("rendezvous"))

    def training_forward(x, output, p, w1, w2, s1, s2, y, limit, save_gate_up, save_dispatched_x,
                         capture, fp32_topk, allocations, shared, dispatch_bf16, udma, replica, home, *native):
        if mode == "online":
            assert native[0] is balance and native[2:] == (False, False)
            logical, planned_map, workspace = native[1]
            assert torch.all(output == -1)
            balance.rank_plan(logical, output, planned_map, workspace, 2, *native[2:])
        else:
            assert not native
        if mode in ("replay", "independent"):
            assert output is archive.physical_ids and torch.all(output == 3)
        else:
            assert output is physical and torch.all(output == 2)
        calls.append("forward")
        return SimpleNamespace(counts=counts)

    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda *_: caller), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    monkeypatch.setattr(op, "_extension", lambda: SimpleNamespace(_StreamAllocations=object))
    monkeypatch.setattr(op, "_execution_weights", lambda owner, q1, q2, *_, **kw: (q1, q2, ("replica",)))
    monkeypatch.setattr(_rank_plan, "DeviceRankPlan", lambda *args: SimpleNamespace(body=lambda _: online))
    buffer = SimpleNamespace(
        hidden=64, intermediate_hidden=64, num_experts=2, num_shared_experts=0,
        num_topk=1, num_max_tokens_per_rank=2, _device=x.device, _lock=threading.Lock(),
        _sequence=0, _prepare=lambda *args, **kwargs: None, _plan_spec=lambda _: spec, max_recv_tokens=2,
        _runtime=SimpleNamespace(rank=0, world_size=2, ensure_alive=lambda: None, use_caller_stream=lambda: caller),
        _balance=balance, _plan=SimpleNamespace(training_forward=training_forward),
        _symmetric_weight_range=object(), _symmetric_weight_addresses=lambda _: (1, 2, 3, 4),
        flexbal=True, fuse_shared_and_redispatch=True, gmm1_save_type="mxfp8",
        flexbal_owner_push=False, flexbal_proportional=False, flexbal_fixed_owner=False,
        dispatch_bf16=False, _udma_stages=0, shared_forward=None, shared_backward=None,
        dispatch_rebuilder=None, dispatch_rebuilder_factory=None, save_dispatched_x=False,
    )
    op.run(torch.empty_like(x), x, ids, p, w1, w2, buffer, None, 0,
           execution_plan=binding, prepared=prepared)
    assert calls.index("registered-1") < calls.index("rendezvous" if mode == "independent" else "rank-plan")
    assert calls.count("rank-plan") == (mode != "independent")
    assert calls.count("allocate") == (mode != "independent")
    assert calls.count("rendezvous") == (mode == "independent")
    assert calls[-1] == "forward"
    assert torch.all(archive.physical_ids == 3)


def test_prepared_routed_tuple_retains_shared_snapshot_version(monkeypatch):
    from deep_ep_experimental.megamoe import _w8a8, _w8a8_flexbal as op
    from deep_ep_experimental.megamoe.api import prepare_w8a8_weights

    w1 = torch.zeros(1, 128, 64, dtype=torch.bfloat16)
    w2 = torch.zeros(1, 64, 64, dtype=torch.bfloat16)
    stream = SimpleNamespace(record_event=object)
    routed = (object(), object())
    forward, dgrad = (object(),) * 4, (object(),) * 4
    monkeypatch.setattr(_w8a8, "prepare_weights", lambda *_: routed)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda *_: stream), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    monkeypatch.setattr(op, "_prepare_shared_planes", lambda *_: (forward, (None, None)))
    monkeypatch.setattr(op, "_shared_dgrad_from_blocks", lambda *_: dgrad)
    prepared = prepare_w8a8_weights(w1, w2, shared_weights=(w1, w2))
    assert tuple(prepared) == routed
    assert prepared.shared.validate(w1, w2) == op.PreparedSharedW8A8Weights(
        forward, dgrad, stream, prepared.shared.operands.ready,
    )
    w2.add_(1)
    with pytest.raises(ValueError, match="Shared weights changed"):
        prepared.shared.validate(w1, w2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prepare_1d_weights_preserves_both_quantization_axes(monkeypatch, dtype):
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)

    def cpu_quant(value):
        blocks = value.float().reshape(*value.shape[:-1], -1, 32)
        exp = blocks.abs().amax(dim=-1).clamp_min(1e-20).log2().floor()
        data = (blocks * torch.exp2(-exp[..., None])).reshape_as(value).to(torch.float8_e4m3fn)
        scale = (exp + 127).byte().reshape(*value.shape[:-1], -1, 2).view(torch.float8_e8m0fnu)
        return data, scale

    monkeypatch.setattr(op, "_quantize", cpu_quant)
    weights = [torch.randn(shape).to(dtype).requires_grad_() for shape in ((3, 256, 64), (3, 64, 128))]
    for master, packed in zip(weights, op.prepare_weights(*weights, "1d")):
        for source, pair in ((master, packed.forward_pair), (master.transpose(-1, -2), packed.dgrad_pair)):
            for tensor, expected in zip(pair, cpu_quant(source.bfloat16())):
                assert torch.equal(tensor.view(torch.uint8), expected.view(torch.uint8))
                assert isinstance(tensor, torch.nn.Parameter)
                assert not tensor.requires_grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["2d", "1d"])
@pytest.mark.parametrize("legacy", [False, True])
def test_prepared_weights_match_independent_transpose(dtype, mode, legacy):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    from deep_ep_experimental.megamoe import prepare_w8a8_weights
    from experiments.megamoe.tests.w8a8.block_weights import block_quant

    weights = [torch.randn(shape).to(dtype).npu().transpose(-1, -2) for shape in ((3, 64, 256), (3, 128, 64))]
    inputs = [w.transpose(-1, -2).contiguous() for w in weights] if legacy else weights
    options = {} if mode == "2d" else {"weight_quant": "1d"}
    for weight, packed in zip(weights, prepare_w8a8_weights(*inputs, **options)):
        for matrix, pair in ((weight, packed.forward_pair), (weight.transpose(-1, -2), packed.dgrad_pair)):
            matrix = matrix.bfloat16().contiguous()
            if mode == "2d":
                q, scale, _ = block_quant(matrix)
            else:
                q, scale = torch_npu.npu_dynamic_mx_quant(
                    matrix, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn
                )
            for actual, expected in zip(pair, (q, scale)):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_registered_weight_planes_bypass_publication_and_reuse_temporary_storage(monkeypatch):
    from deep_ep_experimental.megamoe import api
    from deep_ep_experimental.megamoe import _w8a8_flexbal as implementation

    slab = torch.empty(8 * 32, dtype=torch.uint8)
    planes = tuple(slab[index:index + 32].view(1, 32) for index in range(0, 128, 32))
    registered = tuple(0x400000 + index for index in range(0, 128, 32))
    mapping = torch.tensor([[0, -1], [1, 0]], dtype=torch.int32)
    published = []
    descriptors = []
    def descriptor(mapping, ready, push, tags, staged, sources):
        assert not push and tags is None and staged
        descriptors.append(sources)
        return object()

    owner = api.SymmBuffer.__new__(api.SymmBuffer)
    owner._symmetric_weight_range = slab.data_ptr(), 0x400000, slab.nbytes
    owner._balance = SimpleNamespace(aic_workers=2, make_forward_descriptor=descriptor,
                                     publish_mx=lambda *args: published.append(args))
    owner._p1_udma_replica_pipeline = owner._w8a8_standalone = True
    owner._mx_replica_scratch = None
    owner._udma_stages = 31
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: None), raising=False)
    allocations = SimpleNamespace(remember=lambda tensors: None)
    first = implementation._execution_weights(owner, planes[:2], planes[2:], mapping, allocations, direct_home=True)
    ordinary = tuple(plane.clone() for plane in planes)
    second = implementation._execution_weights(owner, ordinary[:2], ordinary[2:], mapping, allocations, direct_home=True)
    assert descriptors == [registered, ()]
    assert len(published) == 1 and published[0][-1] == 0
    assert first[2][1] is second[2][1]
    assert first[0][0] is second[0][0]
    assert owner._mx_replica_scratch is None
    with pytest.raises(ValueError, match="All four"):
        owner._symmetric_weight_addresses((*planes[:3], ordinary[3]))
