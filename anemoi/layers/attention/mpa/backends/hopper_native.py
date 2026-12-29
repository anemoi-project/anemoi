"""Strict BF16 native Hopper operator loader; experiment-only until integrated gates pass."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import torch


@lru_cache(maxsize=4)
def load_hopper_native(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest["architecture"] != "sm_90a":
        raise RuntimeError("Hopper WGMMA/TMA requires a verified SM90a build")
    binary = Path(manifest["library"]).resolve(strict=True)
    if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest["library_sha256"]:
        raise RuntimeError("Hopper binary changed after its build receipt")
    torch.ops.load_library(str(binary))
    return torch.ops.draftattn_hopper_native.forward


def hopper_native_attention(query, key, value, ids, counts, valid, *, scale, prefix_blocks, stages=2, order=0, producer_warps=4, overlap=False, inline_cta_target=3, index_prefetch=False, overlap_variant=0):
    if torch.cuda.get_device_capability(query.device) != (9, 0):
        raise RuntimeError("Hopper WGMMA/TMA requires SM90; no fallback")
    if any(t.dtype != torch.bfloat16 for t in (query, key, value)):
        raise ValueError("Hopper native BF16 requires explicit BF16 operands; no implicit cast")
    manifest = os.environ.get("ANEMOI_HOPPER_NATIVE_MANIFEST")
    if not manifest:
        raise RuntimeError("ANEMOI_HOPPER_NATIVE_MANIFEST must identify the isolated native build")
    operation = load_hopper_native(manifest)
    return operation(query, key, value, ids, counts, valid, scale, prefix_blocks, stages, order, producer_warps, overlap, inline_cta_target, index_prefetch, overlap_variant)
