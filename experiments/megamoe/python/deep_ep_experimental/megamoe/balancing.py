# Copyright (c) 2026, Wanhao Zhang

"""Fixed-owner BF16 load balancing on the native MegaMoE execution path.

The first implementation plans on the host from small per-source count tables.
Route rewriting stays on the device. Replica weights are pulled by the forward
AIV1 loop; the native backward can publish and sum replica gradient tiles in place.
No framework parameters, optimizer state, or FSDP hooks are replaced.
"""

from __future__ import annotations

from ctypes import c_float
from dataclasses import dataclass
import math

from deep_ep._native import require_native
from deep_ep._runtime import integer
from deep_ep._store import StoreGroup
from . import api
from ._rank_plan import RANK_PLANNERS, copy_diagnostic_tensor
from .balancing_plan import FixedOwnerPlan, proportional_rank_plan, plan_expert_balance, plan_from_quota, _source_quota, _proportional_source_quota
from .validation import collective_check


_SUPPORTED_EP_SIZES = (2, 4, 8, 16, 32, 64)


@dataclass(frozen=True)
class _BalancedCall:
    max_recv: int
    limit: float
    save_type: str
    has_replicas: bool
    execution: tuple | None = None
    gradient_return: str = "tile"
    direct_home: bool = False
    online_plan: object = None
    peer_home_weights: object = None


def vmm_granularity() -> int:
    """Return CANN VMM minimum allocation granularity in bytes."""
    return int(require_native("VMM zero-copy weights").vmm_granularity())


def allocate_vmm_weight(shape, device):
    """Allocate a CANN VMM physical block and wrap it as a zero-copy BF16 NPU tensor.

    Returns ``(vmm_buffer, tensor)``. Callers must keep ``vmm_buffer`` alive
    until AFTER ``BalancedBF16Buffer.destroy()`` (SHMEM finalize) and then call
    ``vmm_buffer.close()``.
    """
    import torch

    native = require_native("VMM zero-copy weights")
    ext = api._extension()
    numel = 1
    for dim in shape:
        numel *= int(dim)
    nbytes = numel * 2  # BF16
    gran = int(native.vmm_granularity())
    if nbytes == 0 or nbytes % gran != 0:
        raise ValueError(
            f"VMM zero-copy BF16 weight shape {tuple(shape)} ({nbytes} bytes) must be a multiple of "
            f"CANN VMM granularity ({gran} bytes)"
        )
    vmm_buf = native.VmmBuffer(nbytes)
    like = torch.empty((0,), dtype=torch.bfloat16, device=device)
    tensor = ext.vmm_bf16_tensor(vmm_buf.address, [int(d) for d in shape], like)
    return vmm_buf, tensor


def _gather(group, value, stage):
    if isinstance(group, StoreGroup):
        return group.all_gather(value, stage)
    import torch.distributed as dist

    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def remap_routes_device(logical_ids, plan: FixedOwnerPlan, source_rank: int):
    """Stable source-local assignment ordinal; callers validate actual counts.

    Each original token/TopK slot keeps its position and probability. Only its
    destination ID changes. This function has no D2H copy or scalar .item().
    """
    import numpy as np
    import torch

    integer("source_rank", source_rank, 0, plan.world_size - 1)
    if logical_ids.ndim != 2 or logical_ids.dtype != torch.int32 or not logical_ids.is_contiguous():
        raise ValueError("logical_ids must be contiguous int32 [B,K]")
    flat = logical_ids.reshape(-1).to(torch.int64)
    order = torch.argsort(flat, stable=True)
    sorted_ids = flat[order]
    counts = torch.as_tensor(plan.source_counts[source_rank].copy(), device=flat.device, dtype=torch.int64)
    starts = counts.cumsum(0) - counts
    ordinal = torch.arange(flat.numel(), device=flat.device, dtype=torch.int64) - starts[sorted_ids]
    ends = torch.as_tensor(
        plan.source_quota[source_rank].astype(np.int64).cumsum(axis=1), device=flat.device, dtype=torch.int64
    )
    # Comparison avoids a backend-specific batched searchsorted requirement
    # while preserving exact quota boundaries.
    destination = (ordinal[:, None] >= ends[sorted_ids]).sum(dim=1)
    slots = np.full((plan.num_experts, plan.world_size), -1, dtype=np.int64)
    for rank in range(plan.world_size):
        for slot, expert in enumerate(plan.physical_to_logical[rank]):
            if expert >= 0:
                slots[int(expert), rank] = slot
    table = torch.as_tensor(slots, device=flat.device, dtype=torch.int64)
    mapped = destination * plan.physical_slots + table[sorted_ids, destination]
    physical = torch.empty_like(flat)
    physical.scatter_(0, order, mapped)
    return physical.reshape(logical_ids.shape).to(torch.int32)


class BalancedBF16Buffer:
    """Collective operator state for EP2/4/8/16/32/64 with at most 32 home + 32 replicas.

    ``num_experts`` is logical. ``x``, ``topk_idx``, and ``topk_weights`` retain
    the ordinary BF16 API meanings; users never provide physical parameters.
    Only canonical contiguous BF16 [L,2F,H]/[L,H,F] weights are accepted.
    All forwards/backwards/destruction must occur in the same order on all ranks.
    Forward replica weights use MTE by default. Set ``replica_weight_udma=True``
    to request asynchronous UDMA GET when ForwardDispatch UDMA and spare QPs are available.
    """

    def __init__(
        self,
        group,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        *,
        replica_slots: int,
        max_recv_tokens: int,
        need_grad: bool = True,
        gmm1_save_type: str = "bf16",
        ranks_per_node: int = 0,
        timeout: int = 120,
        planner: str = "tile",
        save_dispatched_x: bool = True,
        fuse_shared_and_redispatch: bool = False,
        redispatch_x: bool = True,
        gradient_return: str = "tile",
        in_kernel_backward_restore: bool = True,
        zero_copy_home_weights: bool = False,
        external_vmm_buffers=(),
        udma_stages: int | None = None,
        replica_weight_udma: bool = False,
        tile_rows: int = 256,
        min_transfer_rows: int = 256,
        min_gain_rows: int = 0,
    ):
        import torch.distributed as dist

        if not isinstance(group, (StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or initialized ProcessGroup")
        world = group.size() if isinstance(group, StoreGroup) else dist.get_world_size(group)
        rank = group.rank() if isinstance(group, StoreGroup) else dist.get_rank(group)
        error = None
        try:
            if world not in _SUPPORTED_EP_SIZES:
                raise ValueError("Balanced BF16 currently supports EP2/4/8/16/32/64")
            integer("num_experts", num_experts, world, 32 * world)
            if num_experts % world:
                raise ValueError("logical experts must divide EP")
            integer("replica_slots", replica_slots, 0, 32)
            integer("num_topk", num_topk, 1, min(32, num_experts))
            if planner not in ("tile", "moonep_plus", *RANK_PLANNERS):
                raise ValueError(f"unknown planner {planner!r}; supported: tile, moonep_plus, {', '.join(RANK_PLANNERS)}")
            if num_experts + world * replica_slots > 2048:
                raise ValueError("at most 2048 global physical expert slots")
            if planner == "moonep_rank_proportional" and (world not in (8, 32, 64) or replica_slots != num_experts // world):
                raise ValueError("proportional planner requires EP8/32/64 and one replica slot per home slot")
            if planner in ("moonep_plus", "moonep_rank", "moonep_rank_prefix_proportional") and (world != 8 or replica_slots != num_experts // world):
                raise ValueError("MoonEP+ requires EP8 and one replica slot per home slot")
            if gradient_return not in ("tile", "staged"):
                raise ValueError("gradient_return must be tile or staged")
            if type(save_dispatched_x) is not bool:
                raise TypeError("save_dispatched_x must be bool")
            if type(fuse_shared_and_redispatch) is not bool:
                raise TypeError("fuse_shared_and_redispatch must be bool")
            if type(redispatch_x) is not bool:
                raise TypeError("redispatch_x must be bool")
            if type(in_kernel_backward_restore) is not bool:
                raise TypeError("in_kernel_backward_restore must be bool")
            if type(replica_weight_udma) is not bool:
                raise TypeError("replica_weight_udma must be bool")
            if type(zero_copy_home_weights) is not bool:
                raise TypeError("zero_copy_home_weights must be bool")
            if zero_copy_home_weights and (gradient_return != "tile" or not in_kernel_backward_restore):
                raise ValueError(
                    "zero_copy_home_weights=True requires gradient_return='tile' and in_kernel_backward_restore=True"
                )
            if zero_copy_home_weights and not external_vmm_buffers:
                raise ValueError("zero_copy_home_weights=True requires non-empty external_vmm_buffers")
            if external_vmm_buffers and not zero_copy_home_weights:
                raise ValueError("external_vmm_buffers requires zero_copy_home_weights=True")
            integer("tile_rows", tile_rows, 1, (1 << 20))
            integer("min_transfer_rows", min_transfer_rows, 1, (1 << 31) - 1)
            integer("min_gain_rows", min_gain_rows, 0, (1 << 31) - 1)
            integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            if type(need_grad) is not bool:
                raise TypeError("need_grad must be bool")
            if not need_grad:
                raise ValueError(
                    "Balanced BF16 currently requires need_grad=True; "
                    "torch.no_grad() supports forward-only execution with training semantics"
                )
            if gmm1_save_type not in ("bf16", "mxfp8", "none"):
                raise ValueError("gmm1_save_type must be bf16, mxfp8, or none")
        except (TypeError, ValueError) as failure:
            error = str(failure)
        signature = (
            num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
            replica_slots, max_recv_tokens, need_grad, gmm1_save_type, ranks_per_node,
            tile_rows, min_transfer_rows, min_gain_rows, planner, save_dispatched_x, gradient_return,
            fuse_shared_and_redispatch, redispatch_x, in_kernel_backward_restore, zero_copy_home_weights, len(external_vmm_buffers),
            udma_stages, replica_weight_udma,
        )
        collective_check(group, "balanced configuration", error, signature)
        ext = api._extension()
        if getattr(ext, "balance_protocol", None) != 4:
            raise RuntimeError("Rebuild the complete wheel from feature/megamoe-flexbal (balance protocol 4)")
        if world > 8:
            error = None
            if world > getattr(ext, "max_balance_ep_ranks", 8):
                error = f"EP{world} needs the large-EP MegaMoE wheel on every rank"
            if planner == "moonep_rank_proportional" and not hasattr(ext, "rank_window_size"):
                error = "rebuild the wheel for large-EP rank planning"
            collective_check(group, "large-EP balance capability", error)
        home = num_experts // world
        physical = home + replica_slots
        extra = (
            ext.bf16_balance_buffer_size(world, hidden, intermediate_hidden, home, replica_slots, True)
            if zero_copy_home_weights
            else ext.bf16_balance_buffer_size(world, hidden, intermediate_hidden, home, replica_slots)
        )
        if planner in RANK_PLANNERS:
            extra += ext.rank_planner_window_bytes if world == 8 else ext.rank_window_size(world, home)
        ext_descs = tuple((buf.address, buf.size, buf.handle) for buf in external_vmm_buffers)
        self._buffer = api.SymmBuffer(
            group, world * physical, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
            mma_type="bf16xbf16", need_grad=need_grad, gmm1_save_type=gmm1_save_type,
            max_recv_tokens=max_recv_tokens, ranks_per_node=ranks_per_node, timeout=timeout,
            save_dispatched_x=save_dispatched_x and not (fuse_shared_and_redispatch and redispatch_x),
            _extra_symmetric_bytes=int(extra),
            _external_buffers=ext_descs,
            udma_stages=udma_stages,
            _reserve_replica_weight_qps=replica_weight_udma and replica_slots > 0,
        )
        b = self._buffer
        self.group, self.rank, self.world_size = group, rank, world
        self.num_experts, self.home_experts, self.replica_slots = num_experts, home, replica_slots
        self.physical_slots = physical
        self.num_max_tokens_per_rank, self.num_topk = num_max_tokens_per_rank, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.max_recv_tokens, self.need_grad, self.gmm1_save_type = max_recv_tokens, need_grad, gmm1_save_type
        self.tile_rows, self.min_transfer_rows, self.min_gain_rows = tile_rows, min_transfer_rows, min_gain_rows
        self.x, self.topk_idx, self.topk_weights = b.x, b.topk_idx, b.topk_weights
        self.planner = planner
        self.gradient_return = gradient_return
        self.in_kernel_backward_restore = in_kernel_backward_restore
        self.zero_copy_home_weights = zero_copy_home_weights
        self.fuse_shared_and_redispatch = fuse_shared_and_redispatch
        self.redispatch_x = redispatch_x
        self.dispatch_rebuilder = None
        self._last_counts = None
        self.last_plan = None
        self._sequence = 0
        self._planner_stream = None
        self._shared_exec_weights = None
        address = require_native("balanced BF16").megamoe_workspace_address(b._runtime.native)
        error = None
        try:
            plan_args = (
                address, b._runtime.native.capacity, b._base_symmetric_bytes, rank, world, self.x,
                hidden, intermediate_hidden, home, replica_slots,
            )
            self._balance = ext.BalancePlan(*plan_args, True) if zero_copy_home_weights else ext.BalancePlan(*plan_args)
            if planner in RANK_PLANNERS:
                self._balance.enable_rank_planner()
                if fuse_shared_and_redispatch and self.forward_schedule == 1:
                    import torch
                    self._planner_stream = torch.npu.Stream(device=b._device)
        except Exception as failure:
            error = str(failure)
        try:
            collective_check(group, "balanced allocation", error)
        except Exception:
            b.destroy()
            raise
        # BalancePlan initializes its own suffix control; no rank may enter
        # publish while a peer can still be clearing that control region.
        b._runtime.barrier()

    @property
    def symmetric_buffer_bytes(self):
        return self._buffer.symmetric_buffer_bytes

    @property
    def forward_schedule(self):
        return int(api._extension().bf16_forward_schedule)

    @property
    def last_counts(self):
        """Return a diagnostic copy of the last call's per-slot receive counts."""
        last = self._last_counts
        return None if last is None else copy_diagnostic_tensor(*last)

    def _validate_inputs(self, bs, *, device_validation=False):
        import torch
        from ._bf16 import validate_buffer_inputs

        b = self._buffer
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        b._runtime.ensure_alive()
        b.x, b.topk_idx, b.topk_weights = self.x, self.topk_idx, self.topk_weights
        validate_buffer_inputs(b, bs)
        ids = self.topk_idx[:bs]
        if device_validation:
            return  # The planner checks all route values before histogram indexing.
        if bool(((ids < 0) | (ids >= self.num_experts)).any().item()):
            raise ValueError("logical expert IDs are out of range")
        sorted_ids = ids.sort(dim=1).values
        if self.num_topk > 1 and bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any().item()):
            raise ValueError("duplicate experts within one TopK are unsupported")
        if not bool(torch.isfinite(self.topk_weights[:bs]).all().item()):
            raise ValueError("route weights must be finite")

    def _plan(self, bs, supplied=None):
        import numpy as np
        import torch

        prefix_snapshot = supplied is None and self.planner == "moonep_rank_prefix_proportional"
        error, counts = None, None
        try:
            self._validate_inputs(bs)
            if prefix_snapshot:
                ids = self.topk_idx[:bs]
                if ids.numel() > self.max_recv_tokens:
                    raise ValueError("average execution count exceeds the receive capacity")
                outputs = self._balance.rank_outputs(ids)
            else:
                counts = torch.bincount(self.topk_idx[:bs].reshape(-1).to(torch.int64), minlength=self.num_experts)
                counts = counts.cpu().tolist()
            if supplied is not None and not isinstance(supplied, FixedOwnerPlan):
                raise TypeError("plan must be a FixedOwnerPlan")
        except Exception as failure:
            error = str(failure)
        collective_check(self.group, "balanced routes", error, bs)
        if prefix_snapshot:
            return self._rank_plan(bs, outputs).snapshot
        sources = np.asarray(_gather(self.group, counts, "balanced source counts"), dtype=np.int64)
        error, result = None, supplied
        try:
            if result is None and self.planner == "moonep_rank_proportional" and self.world_size > 8:
                result = proportional_rank_plan(sources, home_experts=self.home_experts, max_recv_tokens=self.max_recv_tokens)
            if result is None and self.planner in ("moonep_plus", "moonep_rank", "moonep_rank_proportional"):
                global_counts = sources.sum(axis=0)
                if global_counts.sum() > np.iinfo(np.int32).max:
                    raise ValueError("MoonEP+ route count exceeds int32")
                counts_device = torch.as_tensor(global_counts, dtype=torch.int32, device=self.x.device)
                # The device policy owns threshold, destination quotas and replica slot order.
                destination, copies = self._balance.moonep_plus(counts_device, self.max_recv_tokens)
                quota_fn = _proportional_source_quota if self.planner == "moonep_rank_proportional" else _source_quota
                result = plan_from_quota(
                    sources, copies.cpu().numpy(), quota_fn(sources, destination.cpu().numpy()),
                    home_experts=self.home_experts, max_recv_tokens=self.max_recv_tokens,
                )
            if result is None:
                result = plan_expert_balance(
                    sources, home_experts=self.home_experts, replica_slots=self.replica_slots,
                    max_recv_tokens=self.max_recv_tokens, tile_rows=self.tile_rows,
                    min_transfer_rows=self.min_transfer_rows, min_gain_rows=self.min_gain_rows,
                )
            result.validate()
            if (
                result.world_size != self.world_size or result.home_experts != self.home_experts
                or result.replica_slots != self.replica_slots
                or result.max_recv_tokens > self.max_recv_tokens
                or not np.array_equal(result.source_counts, sources)
            ):
                raise ValueError("plan resources/counts do not match this invocation")
        except Exception as failure:
            error = str(failure)
        collective_check(self.group, "balanced plan", error, None if result is None else result.digest)
        return result

    def _rank_plan(self, bs, outputs, signature=None, probabilities=None, *, defer_status=False, producer=None):
        from ._rank_plan import DeviceRankPlan

        physical, mapping, work = outputs
        prefix = self.planner == "moonep_rank_prefix_proportional"
        proportional = prefix or self.planner == "moonep_rank_proportional"
        self._balance.rank_plan(
            self.topk_idx[:bs],
            physical,
            mapping,
            work,
            self.max_recv_tokens,
            proportional,
            signature,
            probabilities,
            rank_prefix=prefix,
        )
        return DeviceRankPlan(
            physical,
            mapping,
            work,
            self.home_experts,
            self.max_recv_tokens,
            proportional,
            defer_status,
            producer=producer,
        )

    def make_plan(self, bs=None):
        """Collect current route counts and build a frozen, deterministic plan.

        This explicitly synchronizes count data to the host. Passing the result
        to a forward freezes the placement; that call still validates its counts.
        """
        with self._buffer._lock:
            self._buffer._runtime.ensure_alive()
            bs = self.x.shape[0] if bs is None else bs
            return self._plan(bs)

    def prepare(self, bs):
        """Prepare native per-shape scratch outside a timed invocation."""
        b = self._buffer
        b.x, b.topk_idx, b.topk_weights = self.x, self.topk_idx, self.topk_weights
        b.prepare(bs)
        return self

    def build_peer_home_weights(self, w1_index: int, w2_index: int):
        """Build a read-only [2, kMaxWorld] int64 device table of peer SHMEM addresses for one layer."""
        import torch

        if not self.zero_copy_home_weights:
            raise RuntimeError("build_peer_home_weights requires zero_copy_home_weights=True")
        native = require_native("VMM zero-copy weights")
        max_world = int(getattr(api._extension(), "max_balance_ep_ranks", 8))
        table = torch.zeros((2, max_world), dtype=torch.int64)
        for row, index in ((0, w1_index), (1, w2_index)):
            peers = native.megamoe_external_peer_addresses(self._buffer._runtime.native, int(index))
            for peer, addr in enumerate(peers):
                table[row, peer] = int(addr)
        return table.to(device=self._buffer._device)

    def _get_shared_execution_weights(self, w1, w2, *, compact: bool = False):
        """Return the single reusable replica/execution weight buffer shared across layers."""
        import torch

        if self.physical_slots == self.home_experts:
            return w1, w2
        rows = self.replica_slots if compact else self.physical_slots
        shape1 = (rows, *w1.shape[1:])
        shape2 = (rows, *w2.shape[1:])
        cached = getattr(self, "_shared_exec_weights", None)
        if (
            cached is None
            or tuple(cached[0].shape) != shape1
            or tuple(cached[1].shape) != shape2
            or cached[0].dtype != w1.dtype
            or cached[0].device != w1.device
        ):
            cached = (
                torch.empty(shape1, dtype=w1.dtype, device=w1.device),
                torch.empty(shape2, dtype=w2.dtype, device=w2.device),
            )
            self._shared_exec_weights = cached
        return cached

    def destroy(self):
        """Collective; call after all saved forward contexts have completed."""
        self._buffer.destroy()
        self._balance.close()
        self.x = self.topk_idx = self.topk_weights = None
        self.last_plan = self._last_counts = self.dispatch_rebuilder = None
        self._shared_exec_weights = None


def balanced_bf16_mega_moe(
    y, l1_weights, l2_weights, sym_buffer, *, plan=None, activation_clamp=None,
    shared_l1_weights=None, shared_l2_weights=None, peer_home_weights=None,
):
    """Write BF16 Y; autograd returns dX/dP and only logical-owner dW.

    Planning changes physical destinations without changing logical routing.
    A fused call accepts local BF16 shared W1 [1,2F_shared,H] and W2 [1,H,F_shared].
    Every rank must participate, including empty owners and ranks without copies.
    Host planning/validation and native publication/reduction are part of this
    operator's public-call cost; no performance claim excludes them implicitly.
    """
    import torch
    from ._bf16 import prepare_plan
    from ._balanced_autograd import BalancedBF16Function, forward_call, prepare_execution
    from ._rank_plan import call_signature, rank_control

    if not isinstance(sym_buffer, BalancedBF16Buffer):
        raise TypeError("balanced_bf16_mega_moe requires a BalancedBF16Buffer")
    owner, b = sym_buffer, sym_buffer._buffer
    with b._lock:
        error, bs, gradients, limit = None, None, False, 0.0
        shared_weights, shared_width = (), 0
        fused = owner.fuse_shared_and_redispatch
        try:
            b._runtime.ensure_alive()
            if not isinstance(y, torch.Tensor) or y.ndim != 2 or y.dtype != torch.bfloat16:
                raise ValueError("y must be BF16 [B,H]")
            bs = y.shape[0]
            if y.device != b._device or not y.is_contiguous() or y.shape[1] != owner.hidden or y.requires_grad:
                raise ValueError("y must be contiguous BF16 [B,H] on the buffer device, requires_grad=False")
            h, f, home = owner.hidden, owner.intermediate_hidden, owner.home_experts
            for name, weight, shape in (
                ("W1", l1_weights, (home, 2 * f, h)), ("W2", l2_weights, (home, h, f))
            ):
                if (
                    not isinstance(weight, torch.Tensor) or tuple(weight.shape) != shape
                    or weight.dtype != torch.bfloat16 or weight.device != b._device or not weight.is_contiguous()
                ):
                    raise ValueError(f"{name} must be contiguous canonical BF16 {shape} on the buffer device")
            if fused:
                sw1, sw2 = shared_l1_weights, shared_l2_weights
                if not all(isinstance(t, torch.Tensor) and t.ndim == 3 for t in (sw1, sw2)):
                    raise ValueError("Supply both BF16 shared weights")
                shared_width = sw2.shape[2]
                if (
                    shared_width == 0 or shared_width % 64
                    or sw1.shape != (1, 2 * shared_width, h) or sw2.shape != (1, h, shared_width)
                    or any(t.dtype != torch.bfloat16 or t.device != b._device or not t.is_contiguous()
                           for t in (sw1, sw2))
                ):
                    raise ValueError("Shared weights must be contiguous BF16 on the buffer device, with F_shared aligned to 64")
                if owner.dispatch_rebuilder is not None:
                    raise ValueError("Clear dispatch_rebuilder when using fused shared expert and redispatch")
                shared_weights = (sw1, sw2)
            elif shared_l1_weights is not None or shared_l2_weights is not None:
                raise ValueError("Set fuse_shared_and_redispatch=True to use shared weights")
            if any(
                y.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                for t in (owner.x, owner.topk_idx, owner.topk_weights, l1_weights, l2_weights, *shared_weights)
            ):
                raise ValueError("y must not alias an input")
            limit = 0.0 if activation_clamp is None else float(activation_clamp)
            if limit < 0 or not math.isfinite(limit) or not math.isfinite(c_float(limit).value):
                raise ValueError("activation_clamp must be a finite nonnegative float")
            gradients = torch.is_grad_enabled() and any(
                t.requires_grad for t in (owner.x, owner.topk_weights, l1_weights, l2_weights, *shared_weights)
            )
            if gradients and not fused and not b.save_dispatched_x and not callable(owner.dispatch_rebuilder):
                raise ValueError("set dispatch_rebuilder(physical_ids) before this forward")
            if gradients and not owner.need_grad:
                raise ValueError("Use need_grad=True for differentiable balanced BF16")
        except Exception as failure:
            error = str(failure)
        signature = None if error else (
            bs, gradients, limit, str(getattr(owner.topk_weights, "dtype", None)),
            owner._sequence, owner.gradient_return, fused, shared_width,
        )
        rank_mode = owner.planner in RANK_PLANNERS
        online_rank = rank_mode and plan is None
        caller = b._runtime.use_bf16_caller_stream()
        save_type = owner.gmm1_save_type if gradients else "none"
        call_key = (signature, online_rank, owner.planner)
        direct_home = online_rank and owner.forward_schedule == 1
        defer_status = direct_home and fused
        if online_rank and error is None:
            try:
                owner._validate_inputs(bs, device_validation=True)
                ids = owner.topk_idx[:bs]
                if ids.numel() > owner.max_recv_tokens:
                    raise ValueError("average execution count exceeds the receive capacity")
                outputs = owner._balance.rank_outputs(ids)
                physical_ids, physical_map, _ = outputs
                b.x, b.topk_idx, b.topk_weights = owner.x, physical_ids, owner.topk_weights
                native = prepare_plan(b, bs, limit, save_type)
                execution = prepare_execution(
                    owner, True, physical_map, l1_weights, l2_weights,
                    direct_home=direct_home, peer_home_weights=peer_home_weights,
                )
            except Exception as failure:
                error = str(failure)
        if online_rank and error is None:
            signature_id = call_signature("rank call", call_key)
            if defer_status:
                owner._planner_stream.wait_stream(caller)
                with torch.npu.stream(owner._planner_stream):
                    placement = owner._rank_plan(
                        bs, outputs, signature_id, owner.topk_weights[:bs], defer_status=True,
                        producer=owner._planner_stream,
                    )
                caller.wait_stream(owner._planner_stream)
                # The main kernel checks admission and selects the replica descriptor on device.
                has_replicas = True
            else:
                placement = owner._rank_plan(bs, outputs, signature_id, owner.topk_weights[:bs], producer=caller)
                has_replicas = not placement.is_identity
            if not has_replicas:
                execution = (*execution[:2], None, None)
            call = _BalancedCall(owner.max_recv_tokens, limit, save_type, has_replicas, execution,
                                 owner.gradient_return, direct_home, placement if defer_status else None,
                                 peer_home_weights)
        else:
            if rank_mode:
                rank_control(owner, "rank call", error, call_key)
            else:
                collective_check(owner.group, "balanced call", error, signature)
            placement = owner._plan(bs, plan)
            try:
                physical_ids = remap_routes_device(owner.topk_idx[:bs], placement, owner.rank)
                physical_map = torch.as_tensor(placement.physical_to_logical.copy(), dtype=torch.int32, device=b._device)
                b.x, b.topk_idx, b.topk_weights = owner.x, physical_ids, owner.topk_weights
                native = prepare_plan(b, bs, limit, save_type)
                call = _BalancedCall(owner.max_recv_tokens, limit, save_type, not placement.is_identity,
                                     gradient_return=owner.gradient_return, peer_home_weights=peer_home_weights)
            except Exception as failure:
                error = str(failure)
            collective_check(owner.group, "balanced preparation", error)
        x, p = owner.x[:bs], owner.topk_weights[:bs]
        if gradients:
            BalancedBF16Function.apply(
                owner, native, call, physical_ids, physical_map, x, p, l1_weights, l2_weights, y, *shared_weights
            )
        else:
            forward_call(owner, native, call, physical_ids, physical_map, x, p, l1_weights, l2_weights, y, shared_weights)
        for tensor in (physical_ids, physical_map):
            tensor.record_stream(caller)
        owner.last_plan = placement
        owner._sequence += 1
