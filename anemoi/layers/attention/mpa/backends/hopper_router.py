"""Explicit, hashed SM90 Router experiment; no alternate routing algorithm."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import torch
from ..hopper_runtime import artifact_path, runtime_option


@lru_cache(maxsize=2)
def load_hopper_router(manifest_path):
    receipt = json.loads(Path(manifest_path).read_text())
    binary = Path(receipt["library"]).resolve(strict=True)
    if (receipt["architecture"] != "sm_90a" or
            hashlib.sha256(binary.read_bytes()).hexdigest() != receipt["library_sha256"]):
        raise RuntimeError("unverified Hopper Router binary")
    torch.ops.load_library(str(binary))
    return torch.ops.draftattn_hopper_router


def retained_scatter_route(probability, n16, n8, anchors, anchor_ids, anchor_count):
    if torch.cuda.get_device_capability(probability.device) != (9, 0):
        raise RuntimeError("Hopper retained scatter requires SM90")
    manifest = artifact_path("router")
    warp_pack = runtime_option("ANEMOI_HOPPER_ROUTER") == "retained_scatter_warp_pack"
    return load_hopper_router(manifest).route(
        probability, n16, n8, 0, anchors, anchor_ids, anchor_count, warp_pack)
