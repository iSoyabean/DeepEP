# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

from .api import (
    SymmBuffer, bf16_mega_moe, fp8_fp4_mega_moe, mega_moe,
    prepare_shared_w8a8_weights, prepare_w8a8_weights, transform_weights_for_mega_moe,
)
from deep_ep._store import StoreGroup

__all__ = [
    "SymmBuffer",
    "bf16_mega_moe",
    "StoreGroup",
    "mega_moe",
    "fp8_fp4_mega_moe",
    "prepare_w8a8_weights",
    "prepare_shared_w8a8_weights",
    "transform_weights_for_mega_moe",
]
