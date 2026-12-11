"""Ascend/MoonEP rank planner adapter. Diagnostic materialization is explicit."""
from functools import cached_property
import hashlib
import pickle

from .balancing_plan import _proportional_source_quota, _source_quota, plan_from_quota


RANK_PLANNERS = ("moonep_rank", "moonep_rank_proportional", "moonep_rank_prefix_proportional")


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


def _acquire_diagnostic_tensor(value, producer):
    if producer is None or value.device.type == "cpu":
        return
    import torch

    reader = torch.npu.current_stream(value.device)
    if reader != producer:
        reader.wait_stream(producer)
        value.record_stream(reader)


def copy_diagnostic_tensor(value, producer):
    _acquire_diagnostic_tensor(value, producer)
    return value.detach().clone()


class DeviceRankPlan:
    def __init__(
        self, physical_ids, mapping, work, home, capacity, proportional=False, defer_status=False, *, producer=None
    ):
        self._physical_ids = physical_ids
        self._mapping = mapping
        self._workspace = work
        self._producer = producer
        self._quota_fn = _proportional_source_quota if proportional else _source_quota
        self._home = home
        self._capacity = capacity
        if not defer_status:
            self._check_status()

    @property
    def physical_ids(self):
        return copy_diagnostic_tensor(self._physical_ids, self._producer)

    @property
    def mapping(self):
        return copy_diagnostic_tensor(self._mapping, self._producer)

    @property
    def _work(self):
        # BF16 trace readers also need the workspace tail with planner marks.
        return copy_diagnostic_tensor(self._workspace, self._producer)

    @property
    def _status_words(self):
        return self._workspace[-self._mapping.shape[0] :]

    @property
    def status_words(self):
        return copy_diagnostic_tensor(self._status_words, self._producer)

    @property
    def is_identity(self):
        return self._is_identity

    def check_status(self):
        _acquire_diagnostic_tensor(self._workspace, self._producer)
        self._check_status()

    def _check_status(self):
        status = self._status_words.cpu().tolist()
        check_admission(min(status))
        if min(status) < 0:
            raise ValueError("MoonEP allocation requires more replica slots than available")
        self._is_identity = not any(status)

    @cached_property
    def snapshot(self):
        """Materialize host diagnostics only for an explicit reader."""
        _acquire_diagnostic_tensor(self._workspace, self._producer)
        _acquire_diagnostic_tensor(self._mapping, self._producer)
        world = self._mapping.shape[0]
        e = world * self._home
        # RankWorkspace contains sources[W,E], prefix[E], balance[W], transfers[W,W], alloc[W,E].
        sources = self._workspace[: world * e].reshape(world, e).cpu().numpy()
        begin = (world + 1) * e + world + world * world
        alloc = self._workspace[begin : begin + world * e].reshape(world, e).cpu().numpy()
        copies = self._mapping[:, self._home :].contiguous().cpu().numpy()
        return plan_from_quota(
            sources, copies, self._quota_fn(sources, alloc.T), home_experts=self._home, max_recv_tokens=self._capacity
        )
