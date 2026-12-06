"""Infer initial dY QP weights from the pinned SHMEM host route log."""

from collections import Counter
import logging
from math import gcd, lcm
import os
from pathlib import Path
import re


_ROUTE = re.compile(
    rb'UDMA route selected, myRank (\d+), targetRank (\d+), routeIdx (\d+), '
    rb'netType (\d+), netLayer (\d+), netInstanceId "([^"]*)", '
    rb'planeId "([^"]*)", portCount (\d+),'
)


def _weights(lines, rank, world, ranks_per_node, qps):
    peers = {peer: {} for peer in range(world) if peer // ranks_per_node != rank // ranks_per_node}
    for line in lines:
        if b"UDMA route selected" not in line:
            continue
        route = _ROUTE.search(line)
        if route is None:
            return ()
        source, peer, qp = map(int, route.groups()[:3])
        if source != rank or peer not in peers:
            continue
        # Each selected plane has one underlying capacity, regardless of how many QPs use it.
        location = route.groups()[3:7]
        ports = int(route[8])
        if not 0 <= qp < qps or not location[-1] or ports < 1:
            return ()
        if peers[peer].setdefault(qp, (location, ports)) != (location, ports):
            return ()

    signature = None
    for routes in peers.values():
        if len(routes) != qps:
            return ()
        ordered = [routes[qp] for qp in range(qps)]
        locations, ports = zip(*ordered)
        qp_counts = Counter(locations)
        if len({location[:3] for location in locations}) != 1 or len(set(ordered)) != len(qp_counts):
            return ()
        units = lcm(*qp_counts.values())
        capacity = tuple(count * (units // qp_counts[location]) for location, count in ordered)
        divisor = gcd(*capacity)
        current = tuple((location[0], location[1], location[-1], weight // divisor)
                        for location, weight in zip(locations, capacity))
        if signature is not None and current != signature:
            return ()
        signature = current
    if signature is None:
        return ()
    weights = tuple(route[-1] for route in signature)
    return weights if min(weights) < max(weights) <= 255 else ()


class DispatchQpRouteLog:
    """Read just the records appended by this process during SHMEM initialization."""

    def __init__(self):
        path = os.environ.get("SHMEM_LOG_PATH")
        self.path = Path(path) if path and os.environ.get("SHMEM_LOG_TO_STDOUT") == "0" else None
        try:
            self.positions = {(stat.st_dev, stat.st_ino): stat.st_size for _, stat in self._files()}
        except OSError:
            self.path = None

    def _files(self):
        if self.path is not None:
            for path in self.path.glob(f"aclshmem_{os.getpid()}_*.log"):
                yield path, path.stat()

    def weights(self, rank, world, ranks_per_node, qps):
        def new_lines():
            for path, stat in self._files():
                offset = self.positions.get((stat.st_dev, stat.st_ino), 0)
                if stat.st_size < offset:
                    raise OSError("SHMEM route log was truncated")
                with path.open("rb") as log:
                    log.seek(offset)
                    yield from log

        try:
            weights = _weights(new_lines(), rank, world, ranks_per_node, qps)
        except OSError:
            weights = ()
        logging.getLogger(__name__).info("EP rank %d dY QP weights: %s", rank, weights or "unweighted")
        return weights
