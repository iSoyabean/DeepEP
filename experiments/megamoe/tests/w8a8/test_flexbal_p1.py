# Copyright (c) 2026, FlexBal contributors

import sys

import numpy as np
import pytest

from experiments.megamoe.tests.w8a8.prepare_flexbal_p1 import make_routes, route_hash
from experiments.megamoe.tests.w8a8.run_flexbal_training import arguments


@pytest.mark.parametrize(("case", "capacity", "fingerprint"), [
    ("equal", 32768, "e4a50cac24ba3e6603d5ccac4deb3d18934daaaaa095ef023bd1841792d8500b"),
    ("dual", 51200, "977db22cf0ff6ceeaae34b70b22fed0818c96201c217d44e999f42c68f63485f"),
    ("skew", 71168, None),
])
def test_p1_fixture_respects_route_and_capacity_contract(case, capacity, fingerprint):
    routes = make_routes(case)
    assert routes.shape == (1, 8, 4096, 8) and routes.dtype == np.int32
    assert np.all(np.diff(np.sort(routes, axis=-1), axis=-1) > 0)
    counts = np.bincount(routes.ravel(), minlength=64).reshape(8, 8).sum(axis=1)
    assert counts.max() <= capacity
    if fingerprint:
        assert route_hash(routes) == fingerprint
    else:
        assert counts[0] == 71104 and np.all(counts[1:] < 32768)


def test_public_2d_vmm_requires_fused_receiver_pull(monkeypatch):
    flags = ["runner", "--output", "reports", "--public-2d-vmm", "--flexbal", "--fuse-shared-and-redispatch"]
    monkeypatch.setattr(sys, "argv", flags)
    args = arguments()
    assert args.public_2d_vmm and args.shared_expert == args.shared_backward == "fused"
    for option in (["--flexbal-owner-push"], ["--weight-quant", "1d"], ["--shared-precision", "bf16"]):
        monkeypatch.setattr(sys, "argv", flags + option)
        with pytest.raises(SystemExit) as rejected:
            arguments()
        assert rejected.value.code == 2
