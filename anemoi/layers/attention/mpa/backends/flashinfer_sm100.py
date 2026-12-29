from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib
import os
from pathlib import Path
import subprocess

import torch

from .native_sparse import ExplicitBlockMetadata, _validate_native_sparse_inputs


FLASHINFER_COMMIT = "fc1894356579d013dbf47c0cb1bf8dee100014a9"
PINNED_FILES = {
    "bsa_attn_sm100_blk64.py": "03ee480f3a35c3fddc960d8083a7b4a25447aec9641b00b55aa0ed209313c957",
    "sm100_blk64/bsa_fwd_sm100.py": "eed7ab434fdc2f00c54df43b6262c2cd85b3e90e1bbe19b9c784e75418211254",
    "sm100_blk64/dispatch_helpers.py": "d04247202f50ba64b4ee6f4ec9d3df00419d385af8e78539429049b4b60264ba",
}


@lru_cache(maxsize=1)
def _flashinfer_sm100_operator():
    source = os.environ.get("ANEMOI_FLASHINFER_SOURCE_ROOT")
    if not source:
        raise RuntimeError("ANEMOI_FLASHINFER_SOURCE_ROOT must name the pinned experimental checkout")
    root = Path(source).resolve(strict=True)
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != FLASHINFER_COMMIT:
        raise RuntimeError("FlashInfer must match the audited source commit")
    subprocess.run(["git", "-C", str(root), "diff", "--exit-code", "HEAD", "--", "flashinfer"], check=True)
    package = root / "flashinfer/cute_dsl/sparse"
    for filename, expected in PINNED_FILES.items():
        if hashlib.sha256((package / filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"FlashInfer pinned source differs: {filename}")
    module = importlib.import_module("flashinfer.cute_dsl.sparse.bsa_attn_sm100_blk64")
    if Path(module.__file__).resolve() != package / "bsa_attn_sm100_blk64.py":
        raise RuntimeError("FlashInfer imports do not resolve to the verified editable checkout")
    return module.bsa_attn_sm100_blk64_fwd


def flashinfer_sm100_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: ExplicitBlockMetadata,
    valid_key_counts: torch.Tensor,
    *,
    softmax_scale: float,
    allow_empty: bool = False,
    return_lse: bool = True,
    kv_splits: int = 1,
    use_clc: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if torch.cuda.get_device_capability(query.device) not in ((10, 0), (10, 3)):
        raise RuntimeError("experimental FlashInfer blk64 requires SM100/103, never SM120 or Hopper")
    if query.dtype != torch.bfloat16 or query.size(-1) != 128:
        raise ValueError("FlashInfer blk64 requires an independent BF16 D128 arm")
    if type(kv_splits) is not int or not 1 <= kv_splits <= 256:
        raise ValueError("kv_splits must be an explicit integer in [1,256]; auto fallback is forbidden")
    if type(return_lse) is not bool or type(use_clc) is not bool or type(allow_empty) is not bool:
        raise TypeError("return_lse, use_clc and allow_empty must be explicit booleans")
    _validate_native_sparse_inputs(
        query, key, value, metadata, valid_key_counts, softmax_scale=softmax_scale,
    )
    operation = _flashinfer_sm100_operator()
    output, lse = operation(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
        metadata.indices, block_sparse_num=1,
        block_sizes=valid_key_counts, q2k_block_nums=metadata.counts,
        softmax_scale=softmax_scale, return_lse=return_lse,
        kv_splits=kv_splits, use_clc=use_clc,
        q_scale=None, k_scale=None, v_scale=None, backend="cute",
    )
    return output.transpose(1, 2).contiguous(), lse
