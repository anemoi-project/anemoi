"""Original Anemoi FP16 Mainloop with an explicit Hopper shared-memory layout."""
from __future__ import annotations

import os

import torch

from anemoi.layers.attention.mpa.build_identity import import_native_extension


def sm90_q64_fp16_attention(query, key, value, ids, counts, valid, *, scale, prefix_blocks):
    if torch.cuda.get_device_capability(query.device) != (9, 0):
        raise RuntimeError("SM90 native port requires real SM90; no fallback")
    mode = os.environ.get("ANEMOI_SM90_LAYOUT", "alias")
    if mode not in ("alias", "split_kv"):
        raise ValueError("ANEMOI_SM90_LAYOUT must be alias or split_kv")
    import_native_extension("sm90_fp16")
    return torch.ops.anemoi_sm90.fp16_forward(
        query, key, value, ids, counts, valid, scale, prefix_blocks, mode == "split_kv")
