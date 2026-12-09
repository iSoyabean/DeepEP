# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE bootstrap checks with mocked native and collective backends."""

from types import SimpleNamespace

import pytest

from deep_ep import _runtime
from deep_ep._store import StoreGroup
from deep_ep_experimental.megamoe.api import _MegaRuntime


@pytest.mark.parametrize("backend", ["store", "gloo"])
@pytest.mark.parametrize(
    "case",
    [
        "same-host",
        "different-host",
        "missing-host",
        "mapping",
        "invalid-mapping",
        "device",
        "engine",
        "bf16",
        "bf16-debug-mismatch",
        "w8a8-training",
        "w8a8-urma",
        "bf16-urma",
        "bf16-urma-28",
        "w8a8-urma-36",
        "urma-mismatch",
        "w8a8-dual-qp-mismatch",
    ],
)
def test_megamoe_bootstrap(monkeypatch, backend, case):
    monkeypatch.setattr(_runtime, "endpoint", lambda: "tcp://127.0.0.1:19091")
    monkeypatch.setattr(_runtime, "_OWNERS", set())
    monkeypatch.setattr(_runtime, "_host_boot_id", lambda: "test-host")
    visible_devices = {"mapping": "7", "invalid-mapping": "4,4"}.get(case, "0,1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible_devices)
    created = []

    def create(*args, bf16=False, udma_qps=0, udma_port_weighted_qps=False):
        created.append((*args, bf16, udma_qps, udma_port_weighted_qps))
        return SimpleNamespace(close=lambda: None)

    def core_runtime(*args):
        pytest.fail("MegaMoE must use its own native runtime factory")

    native = SimpleNamespace(
        runtime_busy=lambda: False, next_instance_id=lambda: 0, Runtime=core_runtime, create_megamoe_runtime=create
    )
    monkeypatch.setattr(_runtime, "require_native", lambda operation: native)
    caller = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(
        _runtime,
        "npu_api",
        lambda: SimpleNamespace(
            current_device=lambda: 0,
            current_stream=lambda device: caller,
            Stream=lambda **kwargs: SimpleNamespace(synchronize=lambda: None),
        ),
    )

    def exchange(local):
        peer = list(local)
        peer[6] = 1
        if case == "different-host":
            peer[4] += 1
            peer[6] = 0
        elif case == "missing-host":
            peer[4] = 0
        elif case == "mapping":
            assert local[6] == 7
            peer[5] += 1
        elif case == "device":
            peer[6] = 0
        elif case == "bf16-debug-mismatch":
            peer[-1] ^= 16  # Peer enabled debug_collectives.
        elif case == "urma-mismatch":
            peer[-1] ^= 64
        elif case == "w8a8-dual-qp-mismatch":
            peer[-1] ^= 1 << 15
        elif case == "engine":
            peer[-1] = 1
        return [local, peer]

    if backend == "store":
        group = StoreGroup(None, 0, 2, prefix="test")
        monkeypatch.setattr(group, "all_gather", lambda local, stage: exchange(local))
    else:
        torch = pytest.importorskip("torch")
        import torch.distributed as dist

        group = object()
        monkeypatch.setattr(_runtime, "rank_and_world", lambda *args: (0, 2))
        monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")

        def gather(peers, local, group):
            for peer, values in zip(peers, exchange(local.tolist())):
                peer.copy_(torch.tensor(values, dtype=local.dtype))

        monkeypatch.setattr(dist, "all_gather", gather)

    errors = {
        "missing-host": "host identity is required",
        "invalid-mapping": "Invalid visible-device mapping",
        "device": "distinct local NPU",
        "engine": "runtime engines",
        "bf16-debug-mismatch": "debug_collectives",
        "urma-mismatch": "runtime engines",
        "w8a8-dual-qp-mismatch": "runtime engines",
    }
    bf16 = case.startswith("bf16")
    w8a8 = case.startswith("w8a8")
    qps = {
        "bf16-urma-28": 28, "bf16-urma": 32, "w8a8-urma": 32, "w8a8-urma-36": 36, "w8a8-dual-qp-mismatch": 32,
    }.get(case, 0)
    if case in errors:
        with pytest.raises((ValueError, RuntimeError), match=errors[case]):
            _MegaRuntime(group, 2 << 20, bf16=bf16, w8a8_training=w8a8, udma_qps=qps)
        assert not created
    else:
        capacity = (1 << 30) + (2 << 20) if w8a8 else 2 << 20
        runtime = _MegaRuntime(group, capacity, bf16=bf16, w8a8_training=w8a8, udma_qps=qps)
        try:
            assert len(created) == 1
            assert created[0][:3] == (0, 2, capacity)
            assert created[0][-3:] == (bf16 or w8a8, qps, w8a8 and bool(qps))
            assert (runtime.stream is caller) == (bf16 or w8a8)
            if bf16:
                with pytest.raises(RuntimeError, match="already owns"):
                    _MegaRuntime(group, 2 << 20, bf16=True)
                assert len(created) == 1
        finally:
            runtime.close()


@pytest.mark.parametrize(
    ("logical_device", "visible_devices", "expected"),
    [(0, "", 0), (0, "7", 7), (1, "4, 2", 2), (0, "0,0", -1), (2, "4,2", -1), (0, "x", -1), (0, "-1", -1)],
)
def test_physical_device_id(logical_device, visible_devices, expected):
    assert _runtime._physical_device_id(logical_device, visible_devices) == expected
