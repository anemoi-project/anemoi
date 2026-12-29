"""Verified isolated BF16 storage specialization, preserving original router pools."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import torch


@lru_cache(maxsize=2)
def load_hopper_peripherals(manifest_path):
    receipt=json.loads(Path(manifest_path).read_text())
    binary=Path(receipt["library"]).resolve(strict=True)
    if receipt["architecture"]!="sm_90a" or hashlib.sha256(binary.read_bytes()).hexdigest()!=receipt["library_sha256"]:
        raise RuntimeError("unverified Hopper peripheral binary")
    torch.ops.load_library(str(binary))
    return torch.ops.draftattn_hopper_peripherals


def hopper_peripherals():
    manifest=os.environ.get("ANEMOI_HOPPER_PERIPHERAL_MANIFEST")
    if not manifest:raise RuntimeError("ANEMOI_HOPPER_PERIPHERAL_MANIFEST required; no fallback")
    if torch.cuda.get_device_capability()!=(9,0):raise RuntimeError("Hopper peripherals require SM90")
    return load_hopper_peripherals(manifest)
