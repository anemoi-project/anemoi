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


def prepare_hopper_bf16_operands(query,key,value,indices,slot_valid,counts,*,
                               prefix_tokens,query_block_size,smooth_k=False,has_maxpool=False,quantize_operands=False):
    if quantize_operands or query_block_size!=64:
        raise ValueError("native BF16 packing requires Q64 and no low-bit preparation")
    # E1's pure-float traversal already ignores SmoothK (a quantization-only
    # transform). Pooling still uses the original narrowed FP16 values/order.
    mode=os.environ.get("ANEMOI_HOPPER_PREPARATION","original")
    if mode not in ("original","vector_fused"):
        raise ValueError(f"unknown Hopper preparation {mode!r}; no fallback")
    operations=hopper_peripherals()
    operation=operations.prepare_vector if mode=="vector_fused" else operations.prepare
    return operation(query,key,value,indices,slot_valid,counts,prefix_tokens,has_maxpool)


def assemble_hopper_bf16_output(prefix,video,inverse,*,output_dtype,route_counts,query_block_size):
    if output_dtype!=torch.bfloat16:raise ValueError("native Hopper integration requires BF16 output")
    return hopper_peripherals().assemble(prefix,video,inverse,*route_counts,query_block_size)
