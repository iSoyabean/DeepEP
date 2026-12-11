"""Ascend/MoonEP rank planner adapter. Diagnostic materialization is explicit."""
from dataclasses import dataclass
from functools import cached_property
from typing import Callable

from torch import Tensor

from .balancing_plan import _proportional_source_quota, _source_quota, plan_from_quota


STABLE_ORDINAL = "stable_ordinal_v1"
EXPLICIT_IDS = "explicit_ids_v1"


@dataclass(frozen=True)
class PlanSpec:
    group_ranks: tuple[int, ...]
    ranks_per_node: int
    home: int
    replica_slots: int
    topk: int
    source_tokens: int
    max_recv_tokens: int
    row_order_version: str
    abi: int = 1

    @property
    def world(self):
        return len(self.group_ranks)


def group_ranks(group):
    import torch.distributed as dist
    from deep_ep._store import StoreGroup

    return tuple(range(group.size())) if isinstance(group, StoreGroup) else tuple(dist.get_process_group_ranks(group))


@dataclass(frozen=True, eq=False)
class PlanBody:
    spec: PlanSpec
    physical_ids: Tensor
    mapping: Tensor
    status: Tensor
    logical_counts: Tensor
    snapshot_provider: Callable
    fixed_owner: bool = False

    @cached_property
    def snapshot(self):
        return self.snapshot_provider()

    @cached_property
    def is_identity(self):
        status = self.status.tolist()
        _check_status(status)
        return not self.fixed_owner and not any(status)


@dataclass(eq=False)
class Invocation:
    body: PlanBody
    forward_weights: tuple | None = None
    shared_weight_planes: tuple | None = None
    shared_blocks: tuple | None = None
    physical_counts: Tensor | None = None
    rank_launch: tuple = ()


@dataclass(frozen=True, eq=False)
class _PlanDiagnosticView:
    _body: PlanBody
    _producer: object | None = None
    _ready: object | None = None

    def _acquire(self, value):
        if value.device.type == "cpu" or (self._producer is None and self._ready is None):
            return
        import torch

        reader = torch.npu.current_stream(value.device)
        if reader != self._producer:
            if self._ready is not None:
                reader.wait_event(self._ready)
            else:
                reader.wait_stream(self._producer)
            value.record_stream(reader)

    def _copy(self, value):
        self._acquire(value)
        return value.detach().clone()

    @property
    def spec(self):
        return self._body.spec

    @property
    def fixed_owner(self):
        return self._body.fixed_owner

    @property
    def mapping(self):
        return self._copy(self._body.mapping)

    @property
    def status(self):
        return self._copy(self._body.status)

    @property
    def logical_counts(self):
        return self._copy(self._body.logical_counts)

    @property
    def snapshot(self):
        self._acquire(self._body.status)
        return self._body.snapshot

    @property
    def physical_ids(self):
        return self._copy(self._body.physical_ids)

    @property
    def is_identity(self):
        self._acquire(self._body.status)
        return self._body.is_identity


@dataclass(frozen=True, eq=False)
class PlanDiagnostics:
    _body: PlanBody
    _physical_counts: Tensor
    _producer: object | None = None

    @property
    def body(self):
        return _PlanDiagnosticView(self._body, self._producer)

    @property
    def physical_counts(self):
        return self.body._copy(self._physical_counts)

    @property
    def snapshot(self):
        return self.body.snapshot

    @property
    def physical_ids(self):
        return self.body.physical_ids

    @property
    def is_identity(self):
        return self.body.is_identity


def _check_status(status):
    if -2 in status:
        raise ValueError("FlexBal placement exceeds max_recv_tokens")
    if min(status) < 0:
        raise ValueError("FlexBal placement requires more replica slots than available")


class DeviceRankPlan:
    def __init__(self, physical_ids, mapping, work, home, capacity, proportional=False, fixed_owner=False):
        self.physical_ids = physical_ids
        self.mapping = mapping
        self._work = work
        self._world = mapping.shape[0]
        self._stride = (self._world * home + 7) // 8 * 8
        self._quota_fn = _proportional_source_quota if proportional else _source_quota
        self._home = home
        self._capacity = capacity
        self._fixed_owner = fixed_owner

    def body(self, spec):
        return PlanBody(spec, self.physical_ids, self.mapping, self.planner_status,
                        self.source_counts(), lambda: self.snapshot, fixed_owner=self._fixed_owner)

    @property
    def planner_status(self):
        return self._work[-self._world:]

    def source_counts(self):
        return self._work[:self._world * self._stride].reshape(self._world, self._stride)[:, :self._world * self._home]

    @cached_property
    def _status(self):
        status = self.planner_status.tolist()
        _check_status(status)
        return status

    @cached_property
    def is_identity(self):
        return not self._fixed_owner and not any(self._status)

    @cached_property
    def snapshot(self):
        """Materialize host diagnostics only for an explicit reader."""
        self._status
        world, stride = self._world, self._stride
        # RankWorkspace aligns transfers and allocation to a 32-byte DMA block.
        transfers = ((world + 1) * stride + world + 7) // 8 * 8
        begin = (transfers + world * world + 7) // 8 * 8
        sources = self.source_counts().cpu().numpy()
        alloc = self._work[begin:begin + world * stride].reshape(world, stride)[:, :world * self._home].cpu().numpy()
        copies = self.mapping[:, self._home:].contiguous().cpu().numpy()
        return plan_from_quota(sources, copies, self._quota_fn(sources, alloc.T),
                               home_experts=self._home, max_recv_tokens=self._capacity)
