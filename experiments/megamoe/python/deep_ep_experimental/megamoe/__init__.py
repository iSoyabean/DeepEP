# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

from .api import SymmBuffer, bf16_mega_moe, fp8_fp4_mega_moe, mega_moe, transform_weights_for_mega_moe
from deep_ep._store import StoreGroup


def __getattr__(name):
    # Keep NumPy planning optional for ordinary BF16/quantized imports.
    from importlib import import_module

    if name in ("BalancedBF16Buffer", "balanced_bf16_mega_moe", "allocate_vmm_weight", "vmm_granularity"):
        module = ".balancing"
    elif name in ("FixedOwnerPlan", "identity_plan", "plan_expert_balance", "plan_from_quota"):
        module = ".balancing_plan"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "SymmBuffer",
    "BalancedBF16Buffer",
    "balanced_bf16_mega_moe",
    "allocate_vmm_weight",
    "vmm_granularity",
    "FixedOwnerPlan",
    "identity_plan",
    "plan_expert_balance",
    "plan_from_quota",
    "bf16_mega_moe",
    "StoreGroup",
    "mega_moe",
    "fp8_fp4_mega_moe",
    "transform_weights_for_mega_moe",
]
