"""Ascend/MoonEP rank planner adapter. Diagnostic materialization is explicit."""
from functools import cached_property
from .balancing_plan import _proportional_source_quota, _source_quota, plan_from_quota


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
        self.uses_physical = True

    @property
    def planner_status(self):
        return self._work[-self._world:]

    def source_counts(self):
        return self._work[:self._world * self._stride].reshape(self._world, self._stride)[:, :self._world * self._home]

    @cached_property
    def _status(self):
        status = self.planner_status.tolist()
        if -2 in status:
            raise ValueError("FlexBal placement exceeds max_recv_tokens")
        if min(status) < 0:
            raise ValueError("FlexBal placement requires more replica slots than available")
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
