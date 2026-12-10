"""Independent CPU placement and owner delivery around the per-expert W8A8 oracle."""
import hashlib
import math

import numpy as np
import torch
import torch.distributed as dist

from deep_ep_experimental.megamoe.balancing_plan import remap_physical_ids
from deep_ep_experimental.megamoe._execution_plan import ExplicitSnapshot, ordered_i32_digest


_CHUNK_ELEMENTS = 1 << 20


def ordered_physical_ids(logical_ids, plan):
    logical = logical_ids.reshape(plan.world_size, -1, logical_ids.shape[-1]).numpy()
    if isinstance(plan, ExplicitSnapshot):
        mapped = plan.physical_ids
        if (ordered_i32_digest(logical) != plan.logical_digest
                or not np.array_equal(plan.physical_to_logical.ravel()[mapped], logical)):
            raise ValueError("Explicit plan is incompatible with the reference's logical inputs")
        observed = np.bincount(mapped.ravel(), minlength=plan.world_size * plan.physical_slots)
        np.testing.assert_array_equal(observed.reshape(plan.world_size, plan.physical_slots), plan.execution_counts)
        return mapped
    return np.stack([remap_physical_ids(plan, rank, ids) for rank, ids in enumerate(logical)])


def _global_rank(group, rank):
    return rank if group is None else dist.get_global_rank(group, rank)


def physical_inputs(inputs, plan, rank, group, *, ordered_ids=None):
    home, slots = plan.home_experts, plan.physical_slots
    if ordered_ids is None:
        ordered_ids = ordered_physical_ids(inputs["ids"], plan)
    ids = np.array(ordered_ids.reshape(-1, ordered_ids.shape[-1]), copy=True)
    physical = dict(inputs, ids=torch.from_numpy(ids))
    for key in ("w1", "w2"):
        source = inputs[key]
        result = source.new_zeros((slots, *source.shape[1:]))
        result[:home].copy_(source)
        for logical_id in np.unique(plan.copies[plan.copies >= 0]):
            owner, index = divmod(int(logical_id), home)
            value = source[index] if rank == owner else torch.empty_like(source[0])
            dist.broadcast(value.view(torch.uint8), src=_global_rank(group, owner), group=group)
            for slot in np.flatnonzero(plan.copies[rank] == logical_id):
                result[home + slot].copy_(value)
        physical[key] = result
    return physical


def owner_gradients(partial, plan, rank, group):
    home = plan.home_experts
    for key in ("dw1", "dw2"):
        physical = partial[key]
        result = physical[:home].clone()
        for logical_id, contributors in enumerate(plan.contributors):
            replicas = [(peer, slot) for peer, slot in contributors if slot >= home]
            if not replicas:
                continue
            owner, index = divmod(logical_id, home)
            if rank == owner:
                total = result[index].float()
                received = torch.empty_like(result[index])
            for peer, slot in replicas:
                if rank == peer:
                    dist.send(physical[slot].view(torch.uint8), dst=_global_rank(group, owner), group=group)
                if rank == owner:
                    dist.recv(received.view(torch.uint8), src=_global_rank(group, peer), group=group)
                    total.add_(received)
            if rank == owner:
                if result.dtype != torch.float32:
                    result[index].copy_(total)
                del total, received
        partial[key] = result
        del physical
    begin = rank * home
    partial["counts"] = torch.from_numpy(plan.source_counts[:, begin:begin + home].sum(0))


def _flat_chunks(*tensors):
    tensors = tuple(t.detach() for t in tensors)
    if all(t.is_contiguous() for t in tensors):
        blocks = (tensors,)
    else:
        # A transposed routed reference needs at most one expert's layout conversion.
        blocks = zip(*(t.unbind() for t in tensors), strict=True)
    for block in blocks:
        flats = (t.reshape(-1).split(_CHUNK_ELEMENTS) for t in block)
        for chunks in zip(*flats, strict=True):
            if chunks[0].numel():
                # A singleton can report contiguous even when its stride is not 1.
                yield tuple(t.to("cpu", copy=t.stride(0) != 1, memory_format=torch.contiguous_format)
                            for t in chunks)


def _digest(tensor, *, dtype=None):
    digest = hashlib.sha256()
    for (chunk,) in _flat_chunks(tensor):
        if dtype is not None:
            chunk = chunk.to(dtype)
        digest.update(chunk.view(torch.uint8).numpy())
    return digest.hexdigest()


def difference_metrics(actual, expected, *, compare_bytes=False):
    """Return errors on finite pairs and, optionally, mismatches in the original bytes."""
    max_abs = abs_sum = error_sq = target_sq = actual_sq = dot = 0.0
    nonfinite = different = offset = 0
    first = None
    for observed, target in _flat_chunks(actual, expected):
        if compare_bytes:
            mismatch = (observed.view(torch.uint8) != target.view(torch.uint8))
            mismatch = mismatch.view(-1, observed.element_size()).any(dim=1)
            count = int(mismatch.sum())
            if count and first is None:
                index = int(mismatch.nonzero()[0, 0])
                first = dict(first_flat_index=offset + index, actual=observed[index].item(),
                             expected=target[index].item())
            different += count
        offset += target.numel()
        a, b = observed.double(), target.double()
        valid = torch.isfinite(a) & torch.isfinite(b)
        nonfinite += int((~valid).sum())
        a, b = a.masked_fill(~valid, 0), b.masked_fill(~valid, 0)
        error = a - b
        absolute = error.abs()
        max_abs = max(max_abs, absolute.max().item())
        abs_sum += absolute.sum().item()
        error_sq += error.square().sum().item()
        target_sq += b.square().sum().item()
        actual_sq += a.square().sum().item()
        dot += (a * b).sum().item()
    cosine = (dot / math.sqrt(actual_sq * target_sq) if actual_sq and target_sq
              else float(actual_sq == target_sq))
    metrics = dict(max_abs=max_abs, mean_abs=abs_sum / max(offset - nonfinite, 1),
                   relative_l2=math.sqrt(error_sq / max(target_sq, 1e-30)),
                   cosine=min(1.0, max(-1.0, cosine)), nonfinite=nonfinite)
    if compare_bytes:
        metrics.update(elements=different, **(first or {}))
    return metrics


def check_outputs(values, reference, *, legacy_shared_bf16=False):
    """Check shapes, dtypes and bytes while transferring a bounded number of elements."""
    check = {"output_sha256": {}, "reference_sha256": {}, "bitwise_equal": {},
             "weight_grad_dtypes": {}, "reference_weight_grad_dtypes": {}, "output_layout": {}}
    for name, actual in values.items():
        expected = reference[name]
        raw_hash, expected_hash = _digest(actual), _digest(expected)
        check["output_sha256"][name] = raw_hash
        check["reference_sha256"][name] = expected_hash
        actual_layout, expected_layout = (
            dict(shape=list(t.shape), dtype=str(t.dtype), nbytes=t.numel() * t.element_size())
            for t in (actual, expected)
        )
        check["output_layout"][name] = dict(actual=actual_layout, reference=expected_layout)
        if "dw" in name:
            check["weight_grad_dtypes"][name] = actual_layout["dtype"]
            check["reference_weight_grad_dtypes"][name] = expected_layout["dtype"]
        same_layout = actual_layout == expected_layout
        same = same_layout and raw_hash == expected_hash
        check["bitwise_equal"][name] = same
        if not same:
            mismatch = {}
            if not same_layout:
                mismatch.update(actual=str((actual.shape, actual.dtype)), expected=str((expected.shape, expected.dtype)))
            if actual.shape == expected.shape:
                mismatch.update(difference_metrics(actual, expected, compare_bytes=same_layout))
            check.setdefault("mismatch", {})[name] = mismatch
        if (legacy_shared_bf16 and name.startswith("shared_dw") and actual.shape == expected.shape
                and actual.dtype == torch.float32 and expected.dtype == torch.bfloat16):
            check.setdefault("legacy_shared_bf16_bitwise_equal", {})[name] = (
                _digest(actual, dtype=expected.dtype) == expected_hash
            )
    return check


def validation_passed(check):
    legacy = check.get("legacy_shared_bf16_bitwise_equal", {})
    return all(legacy.get(name, same) for name, same in check["bitwise_equal"].items())


def compare_home_gradients(actual, fixed_reference, start, split_experts, grad_dtype, *, transposed=False):
    """Compare with unsplit references one expert and one reference dtype at a time."""
    names = ("dw1", "dw2")
    by_dtype = {dtype: {name: [] for name in names} for dtype in (grad_dtype, torch.float32)}
    for index in range(actual["dw1"].size(0)):
        expert = start + index
        metadata = dict(expert=expert, split=expert in split_experts)
        observed = {name: actual[name][index].detach().cpu() for name in names}
        for dtype, metrics in by_dtype.items():
            fixed = fixed_reference(index, dtype)
            for name in names:
                expected = fixed[name][0]
                if transposed:
                    expected = expected.T
                metrics[name].append({**metadata, **difference_metrics(observed[name], expected)})
            del fixed, expected
    return by_dtype[grad_dtype], by_dtype[torch.float32]
