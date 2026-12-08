"""Ascend/MoonEP rank planner adapter. Diagnostic materialization is explicit."""
from functools import cached_property
import hashlib
import pickle

from .balancing_plan import _proportional_source_quota, _source_quota, plan_from_quota


def call_signature(stage, signature):
    digest = hashlib.sha256(pickle.dumps((stage, signature), protocol=4)).digest()
    return int.from_bytes(digest[:8], "little")


def check_admission(status, error=None):
    if status > -16:
        return
    peer, reason = divmod(-status - 16, 16)
    if reason == 9:
        message = "ranks disagree on call signature or microbatch order"
    elif reason == 8:
        message = error or "argument validation or resource preparation failed"
    else:
        message = ", ".join(name for bit, name in ((1, "logical expert ID out of range"),
            (2, "duplicate experts within TopK"), (4, "non-finite route weights")) if reason & bit)
    raise ValueError(f"rank={peer}: {message}")


def rank_control(owner, stage, error, signature):
    result = owner._balance.rank_control(call_signature(stage, signature), error is not None)
    check_admission(int(result.item()), error)


class DeviceRankPlan:
    def __init__(self, physical_ids, mapping, work, home, capacity, proportional=False, fixed_owner=False, defer_status=False):
        self.physical_ids = physical_ids
        self.mapping = mapping
        self._work = work
        self._world = mapping.shape[0]
        self._stride = (self._world * home + 7) // 8 * 8
        self._quota_fn = _proportional_source_quota if proportional else _source_quota
        self._home = home
        self._capacity = capacity
        self._fixed_owner = fixed_owner
        self.uses_physical = defer_status
        if not defer_status:
            self.check_status()

    def check_status(self):
        status = self.admission.cpu().tolist()
        check_admission(min(status))
        if -2 in status:
            raise ValueError(
                "Fixed owner execution exceeds max_recv_tokens" if self._fixed_owner
                else "FlexBal placement exceeds max_recv_tokens"
            )
        if min(status) < 0:
            raise ValueError("MoonEP allocation requires more replica slots than available")
        # Fixed-owner ablations exercise the same physical-slot executor as online placement.
        self.is_identity = not any(status) and not self._fixed_owner
        self.uses_physical |= not self.is_identity

    @property
    def admission(self):
        return self._work[-self._world:]

    def source_counts(self):
        return self._work[:self._world * self._stride].reshape(self._world, self._stride)[:, :self._world * self._home]

    @cached_property
    def snapshot(self):
        """Materialize host diagnostics only for an explicit reader."""
        world, stride = self._world, self._stride
        # RankWorkspace aligns transfers and allocation to a 32-byte DMA block.
        transfers = ((world + 1) * stride + world + 7) // 8 * 8
        begin = (transfers + world * world + 7) // 8 * 8
        sources = self.source_counts().cpu().numpy()
        alloc = self._work[begin:begin + world * stride].reshape(world, stride)[:, :world * self._home].cpu().numpy()
        copies = self.mapping[:, self._home:].contiguous().cpu().numpy()
        return plan_from_quota(sources, copies, self._quota_fn(sources, alloc.T),
                               home_experts=self._home, max_recv_tokens=self._capacity)
