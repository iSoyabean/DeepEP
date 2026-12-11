# Copyright (c) 2026, FlexBal contributors

"""Generate portable EP8 P1 route fixtures for the FlexBal W8A8 runner."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np


EP, TOKENS, HOME = 8, 4096, 8
HISTORICAL_SKEW = "babd5cdff88a321b56e2b14f3a071a3e8fad5d7c0f4aedb3573862ce178025d9"


def route_hash(routes):
    return sha256(np.ascontiguousarray(routes, dtype="<i4").tobytes()).hexdigest()


def make_routes(case):
    totals = np.full((EP, HOME), TOKENS, dtype=np.int32)
    if case == "dual":
        totals[:4] = np.array([4352, 6400, 3584, 2048])[:, None]
    counts = totals.ravel() // EP
    rows = np.repeat(np.arange(EP * HOME, dtype=np.int32), counts).reshape(HOME, TOKENS).T
    seed = {"equal": 640000, "dual": 628000, "skew": 20260825}[case] + EP
    rng = np.random.default_rng(seed)
    if case == "skew":
        # Portable hot-owner fixture. Shape and skew are comparable to the historical P1 case.
        positions = np.arange((TOKENS - 1111) * HOME).reshape(-1, HOME)
        rows = np.vstack((np.tile(np.arange(HOME, dtype=np.int32), (1111, 1)),
                          (HOME + positions % ((EP - 1) * HOME)).astype(np.int32)))
    return np.stack([rng.permuted(rows[rng.permutation(TOKENS)], axis=1) for _ in range(EP)])[None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--historical-skew", type=Path, help="Use the frozen skew route archive if available")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for case, capacity in (("skew", 71168), ("equal", 32768), ("dual", 51200)):
        if case == "skew" and args.historical_skew:
            with np.load(args.historical_skew, allow_pickle=False) as archive:
                routes = archive["skew"]
            if route_hash(routes) != HISTORICAL_SKEW:
                parser.error("The historical skew archive does not match the measured logical route hash")
        else:
            routes = make_routes(case)
        path = args.output / f"{case}.npz"
        np.savez_compressed(path, skew=routes)
        counts = np.bincount(routes.ravel(), minlength=EP * HOME).reshape(EP, HOME).sum(axis=1)
        print(f"{path} cap={capacity} owner_rows={counts.tolist()} logical_sha256={route_hash(routes)}")


if __name__ == "__main__":
    main()
