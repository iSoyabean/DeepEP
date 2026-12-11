# Copyright (c) 2026, FlexBal contributors

"""Generate portable EP8 P1 route fixtures for the FlexBal W8A8 runner."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np


EP, TOKENS, HOME = 8, 4096, 8


def route_hash(routes):
    return sha256(np.ascontiguousarray(routes, dtype="<i4").tobytes()).hexdigest()


def make_routes(case):
    if case == "skew":
        # Frozen synthetic input from the EP8 native dW validation.
        rng = np.random.default_rng(20260825)
        indices = np.arange(EP * TOKENS, dtype=np.int32) % HOME
        rows = np.column_stack([owner * HOME + rng.permutation(indices) for owner in range(EP)])
        for peer in range(1, EP):
            expert = peer - 1
            eligible = np.flatnonzero(rows[:, 0] != expert)
            rows[rng.choice(eligible, size=5477, replace=False), peer] = expert
        return rows.reshape(1, EP, TOKENS, HOME)

    totals = np.full((EP, HOME), TOKENS, dtype=np.int32)
    if case == "dual":
        totals[:4] = np.array([4352, 6400, 3584, 2048])[:, None]
    counts = totals.ravel() // EP
    rows = np.repeat(np.arange(EP * HOME, dtype=np.int32), counts).reshape(HOME, TOKENS).T
    seed = {"equal": 640000, "dual": 628000}[case] + EP
    rng = np.random.default_rng(seed)
    return np.stack([rng.permuted(rows[rng.permutation(TOKENS)], axis=1) for _ in range(EP)])[None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for case, capacity in (("skew", 71168), ("equal", 32768), ("dual", 51200)):
        routes = make_routes(case)
        path = args.output / f"{case}.npz"
        np.savez_compressed(path, skew=routes)
        counts = np.bincount(routes.ravel(), minlength=EP * HOME).reshape(EP, HOME).sum(axis=1)
        print(f"{path} cap={capacity} owner_rows={counts.tolist()} logical_sha256={route_hash(routes)}")


if __name__ == "__main__":
    main()
