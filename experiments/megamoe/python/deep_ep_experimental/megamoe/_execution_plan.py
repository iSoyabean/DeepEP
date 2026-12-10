"""Host validation and device binding for test-only explicit FlexBal plans."""

import hashlib
from contextlib import nullcontext
from dataclasses import astuple, dataclass
from weakref import WeakValueDictionary

import numpy as np
import torch

from ._rank_plan import EXPLICIT_IDS, PlanBody, PlanSpec, _PlanDiagnosticView, group_ranks
from .balancing_plan import _readonly
from .validation import collective_check


def ordered_i32_digest(*arrays):
    # The Appendix A archives use C-order, little-endian int32.
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array, dtype="<i4")
        digest.update(str(value.shape).encode())
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class ExplicitSnapshot:
    spec: PlanSpec
    physical_ids: np.ndarray
    physical_to_logical: np.ndarray
    source_counts: np.ndarray
    execution_counts: np.ndarray
    contributors: tuple
    logical_digest: str
    logical_shard_digests: tuple[str, ...]
    digest: str
    archive_digest: str | None = None

    @property
    def world_size(self):
        return self.spec.world

    @property
    def home_experts(self):
        return self.spec.home

    @property
    def physical_slots(self):
        return self.spec.home + self.spec.replica_slots

    @property
    def copies(self):
        return self.physical_to_logical[:, self.home_experts:]

    @property
    def receive_counts(self):
        return self.execution_counts.sum(axis=1, dtype=np.int64)


def _routes(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind != "i" or array.dtype.itemsize != 4:
        raise ValueError(f"{name} must be int32 with shape {shape}")
    return array


def _equal_metadata(archive, key, expected):
    if key in archive and (archive[key].dtype.kind not in "iu" or not np.array_equal(archive[key], expected)):
        raise ValueError(f"{key} does not match the ordered physical assignments")


def explicit_snapshot(spec, logical, physical, mapping, *, metadata=None):
    """Independently verify actual assignments and derive launch metadata."""
    world, home = spec.world, spec.home
    slots, experts = home + spec.replica_slots, world * home
    i32_max = np.iinfo(np.int32).max
    if (spec.abi != 1 or spec.row_order_version != EXPLICIT_IDS or not 0 < home <= 32
            or spec.replica_slots != home or not 0 < world <= 128 or len(set(spec.group_ranks)) != world
            or spec.ranks_per_node < 0 or (spec.ranks_per_node and world % spec.ranks_per_node)
            or not 0 < spec.topk <= min(32, experts) or spec.source_tokens <= 0
            or not 0 < spec.max_recv_tokens <= i32_max
            or spec.source_tokens * world * spec.topk > i32_max):
        raise ValueError("Unsupported FlexBal execution plan spec")
    shape = (world, spec.source_tokens, spec.topk)
    logical = _routes(logical, shape, "logical IDs")
    physical = _routes(physical, shape, "physical IDs")
    mapping = _routes(mapping, (world, slots), "mapping")
    if np.any(logical < 0) or np.any(logical >= experts) or np.any(np.diff(np.sort(logical, axis=-1), axis=-1) == 0):
        raise ValueError("Logical TopK IDs must be valid and unique within each token")
    if np.any(physical < 0) or np.any(physical >= world * slots):
        raise ValueError("Physical IDs are out of range")
    if not np.array_equal(mapping[:, :home], np.arange(experts).reshape(world, home)):
        raise ValueError("Home mapping must be fixed")
    source_counts = np.stack([np.bincount(ids.ravel(), minlength=experts) for ids in logical])
    execution_counts = np.bincount(physical.ravel(), minlength=world * slots).reshape(world, slots)
    if np.any(execution_counts.sum(axis=1) > spec.max_recv_tokens):
        raise ValueError("Receive capacity exceeded")
    copies = mapping[:, home:]
    if np.any(copies < -1) or np.any(copies >= experts):
        raise ValueError("Guest mapping is out of range")
    if np.any((copies >= 0) != (execution_counts[:, home:] > 0)):
        raise ValueError("Guest slots must be -1 exactly when unused")
    if not np.array_equal(mapping.ravel()[physical], logical):
        raise ValueError("Physical IDs do not map back to the logical token order")
    for rank, row in enumerate(copies):
        guests = row[row >= 0]
        if len(np.unique(guests)) != len(guests) or np.any(guests // home == rank):
            raise ValueError("A guest must be unique on the destination and owned by another rank")
    contributors = [[] for _ in range(experts)]
    for rank, slot in zip(*np.nonzero(execution_counts)):
        contributors[mapping[rank, slot]].append((int(rank), int(slot)))
    logical_digest = ordered_i32_digest(logical)
    digest = ordered_i32_digest(logical, physical, mapping, execution_counts)
    archive_digest = None
    if metadata is not None:
        for key, expected in (("copies", copies), ("source_counts", source_counts),
                              ("execution_counts", execution_counts), ("max_recv_tokens", spec.max_recv_tokens),
                              ("abi", spec.abi), ("group_ranks", spec.group_ranks),
                              ("ranks_per_node", spec.ranks_per_node)):
            _equal_metadata(metadata, key, expected)
        if "row_order_version" in metadata and metadata["row_order_version"].item() != EXPLICIT_IDS:
            raise ValueError("Unsupported archive row_order_version")
        if "logical_hash" in metadata and metadata["logical_hash"].item() != logical_digest:
            raise ValueError("Archive logical_hash does not match the supplied logical IDs")
        quota = metadata["source_quota"] if "source_quota" in metadata else None
        if quota is not None and (quota.shape != (world, experts, world) or quota.dtype.kind not in "iu"):
            raise ValueError("source_quota must contain integers with shape [source, expert, executor]")
        if quota is not None or "source_to_executor" in metadata:
            peers = []
            for source in range(world):
                executors = physical[source].ravel() // slots
                peers.append(np.bincount(executors, minlength=world))
                if quota is not None:
                    actual = np.bincount(logical[source].ravel() * world + executors,
                                         minlength=experts * world).reshape(experts, world)
                    if not np.array_equal(quota[source], actual):
                        raise ValueError("source_quota does not match the ordered physical assignments")
            _equal_metadata(metadata, "source_to_executor", peers)
        if "plan_hash" in metadata:
            if quota is None:
                raise ValueError("Appendix A plan_hash requires source_quota")
            archive_digest = ordered_i32_digest(logical, physical, mapping, quota, execution_counts)
            if metadata["plan_hash"].item() != archive_digest:
                raise ValueError("Archive plan_hash does not match the supplied execution plan")
    return ExplicitSnapshot(spec, *map(_readonly, (physical, mapping, source_counts, execution_counts)),
                            tuple(map(tuple, contributors)), logical_digest,
                            tuple(ordered_i32_digest(shard) for shard in logical), digest, archive_digest)


def load_execution_plan(path, spec, logical):
    with np.load(path, allow_pickle=False) as archive:
        return explicit_snapshot(spec, logical, archive["physical_ids"], archive["mapping"], metadata=archive)


@dataclass(frozen=True, eq=False)
class ReplayBinding:
    mode: str
    control: str
    group: object
    rank: int
    _logical_ids: torch.Tensor
    _execution_body: PlanBody
    _versions: tuple[int, ...]
    _logical_inputs: WeakValueDictionary
    _producer: object
    _ready: object

    @property
    def body(self):
        return _PlanDiagnosticView(self._execution_body, self._producer, self._ready)

    @property
    def logical_ids(self):
        """Return a fresh launch input when the original logical tensor is no longer needed."""
        with torch.inference_mode(False):
            ids = self.body._copy(self._logical_ids)
        self._logical_inputs[id(ids), ids._version] = ids
        return ids

    @classmethod
    def prepare(cls, mode, group, snapshot, logical_ids, rank, stream, *, control="online"):
        if mode not in ("shadow", "replay"):
            raise ValueError("Explicit plans require shadow or replay mode")
        if control != "online" and (control != "independent" or mode != "replay"):
            raise ValueError("Independent weight control requires replay mode")
        if group is not None and (group_ranks(group) != snapshot.spec.group_ranks or group.rank() != rank):
            raise ValueError("Execution plan binding requires the ordered group and its local rank")
        source_version = logical_ids._version
        local = _routes(logical_ids.detach().cpu().numpy(),
                        (snapshot.spec.source_tokens, snapshot.spec.topk), "local logical IDs").copy()
        if ordered_i32_digest(local) != snapshot.logical_shard_digests[rank]:
            raise ValueError("Local logical IDs do not match this rank's archive shard")
        status = np.any(snapshot.copies >= 0, axis=1).astype(np.int32)
        values = snapshot.physical_ids[rank], snapshot.physical_to_logical, status, snapshot.source_counts
        # Both the executor's logical inputs and physical metadata own their storage.
        # Record readiness on the stream used for the actual copies.
        on_producer = nullcontext() if logical_ids.device.type == "cpu" else torch.npu.stream(stream)
        with torch.inference_mode(False), on_producer:
            logical = torch.from_numpy(local).to(logical_ids.device)
            tensors = tuple(torch.from_numpy(array.copy()).to(logical_ids.device) for array in values)
            ready = stream.record_event()
        body = PlanBody(snapshot.spec, *tensors, lambda: snapshot)
        logical_inputs = WeakValueDictionary({(id(logical_ids), source_version): logical_ids})
        return cls(mode, control, group, rank, logical, body, tuple(t._version for t in tensors),
                   logical_inputs, stream, ready)

    def check(self, buffer, ids, local_error=None):
        if local_error is not None:
            collective_check(self.group, "FlexBal execution plan", local_error)
            return
        body = self._execution_body
        spec = body.spec
        error, signature = None, None
        try:
            if spec != buffer._plan_spec(ids.shape[0], EXPLICIT_IDS):
                raise ValueError("Execution plan and buffer spec differ")
            if self.rank != buffer._runtime.rank:
                raise ValueError("Execution plan is bound to a different source rank")
            if self._logical_inputs.get((id(ids), ids._version)) is not ids:
                if any(value is ids for value in self._logical_inputs.values()):
                    raise ValueError("Execution plan tensors were changed after validation")
                raise ValueError("Execution plan is bound to a different logical tensor")
            values = (body.physical_ids, body.mapping, body.status, body.logical_counts)
            if tuple(value._version for value in values) != self._versions:
                raise ValueError("Execution plan tensors were changed after validation")
            if self.mode == "replay" and buffer.flexbal_fixed_owner and np.any(body.snapshot.copies >= 0):
                raise ValueError("A fixed-owner buffer cannot replay guest assignments")
            if self.control == "independent" and not hasattr(buffer._balance, "publish_and_acquire_weights"):
                raise ValueError("Independent replay requires a wheel with the weight rendezvous kernel")
            signature = (self.mode, self.control, astuple(spec), body.snapshot.digest, buffer.dispatch_bf16, buffer._udma_stages,
                         buffer.flexbal_proportional, buffer.flexbal_fixed_owner, buffer.flexbal_owner_push,
                         buffer.fuse_shared_and_redispatch)
        except (AttributeError, RuntimeError, ValueError) as exc:
            error = str(exc)
        collective_check(self.group, "FlexBal execution plan", error, signature)
